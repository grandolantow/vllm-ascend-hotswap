"""Exclusive graph capture, pool ownership and restoration of borrowed stock graphs."""

import copy
import gc
import os
import sys
import weakref
from contextlib import contextmanager, nullcontext
from time import monotonic_ns

from ..core.graph_bank import descriptor_key, reset_graph
from ..core.types import RecoveryRequired
from .attach import adopt_base, check_owners, managers
from .compiler import _MISSING, _restore_attributes
from .compiler_bank import CompilerSnapshotBank
from .compiler_lifecycle import CompilerLifecycle
from .hooks import HookStack, facade_hook
from .markers import ROUTES, CaptureDescriptors, validate_storage
from .patching import slot_digest


def retire_external_events(graph, *, events, event_type):
    """Extract events while the synchronized last owner's task records still exist."""
    if not isinstance(event_type, type):
        return
    seen = {id(event) for event in events}
    pending = [getattr(owner, "tasks", None) for owner in (graph, getattr(graph, "graph", None))]
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, event_type):
            events.append(item)
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, (tuple, list, set)):
            pending.extend(item)
        else:
            for name in ("event", "events", "external_event", "external_events"):
                if name in getattr(item, "__dict__", {}) or hasattr(type(item), name):
                    pending.append(getattr(item, name, None))


def _reuse_external_events(stack, device, events):
    if not events:
        return
    original = device.ExternalEvent

    def create(*args, **kwargs):
        if not args and not kwargs and events:
            return events.pop()
        return original(*args, **kwargs)

    stack.patch(device, "ExternalEvent", create)


@contextmanager
def _capture_task_queue(sync):
    extension = getattr(sys.modules.get("torch_npu"), "_C", sys.modules.get("torch_npu._C"))
    get = getattr(extension, "_npu_get_task_queue_enable", None)
    set_queue = getattr(extension, "_npu_set_task_queue_enable", None)
    previous = get() if callable(get) and callable(set_queue) else None
    if previous != 1:
        yield
        sync()
        return
    sync()
    try:
        set_queue(0)
        yield
    finally:
        try:
            sync()
        finally:
            set_queue(previous)


def _pool_attributes(platform, backend):
    yield type(platform), "_global_graph_pool"
    extra = [
        getattr(getattr(sys.modules.get(path), name, None), "_all_instances", ())
        for path, name in (
            ("vllm.compilation.cuda_graph", "CUDAGraphWrapper"),
            ("vllm.compilation.breakable_cudagraph", "BreakableCUDAGraphWrapper"),
        )
    ]
    mod = sys.modules.get("vllm_ascend.compilation.breakable_aclgraph")
    cls = getattr(mod, "BreakableACLGraphWrapper", None)
    seen = set()
    for group in (
        *extra,
        getattr(cls, "_all_instances", ()),
        getattr(backend, "_acl_graph_wrappers", ()),
    ):
        for wrapper in list(group.values() if isinstance(group, dict) else group or ()):
            if isinstance(wrapper, weakref.ReferenceType):
                wrapper = wrapper()
            if wrapper is None or id(wrapper) in seen:
                continue
            seen.add(id(wrapper))
            for attr in ("graph_pool", "pool"):
                if hasattr(wrapper, attr):
                    yield wrapper, attr


@contextmanager
def _capture_pool(platform, backend, pool):
    with HookStack() as stack:
        for owner, attr in _pool_attributes(platform, backend):
            stack.patch(owner, attr, pool)
        yield


@contextmanager
def _coalesced_capture_gc(enabled: bool, device, *, min_free_mb: int = 1024):
    if not enabled:
        yield
        return
    was_enabled = gc.isenabled()
    try:
        gc.collect(0)
        gc.disable()
        start = monotonic_ns()
        if device.mem_get_info()[0] < min_free_mb * (1 << 20):
            device.empty_cache()
        yield (monotonic_ns() - start) / 1e6
    finally:
        (gc.enable if was_enabled else gc.disable)()


_BOOT_HEAP_FROZEN_PID: int | None = None


def _freeze_boot_heap_once():
    # A forked worker can inherit both a nonempty permanent generation and
    # its parent's guard. Neither proves this worker has frozen its model.
    # The facade normally reads this module's PID via __getattr__. An explicit
    # override (including patch(..., None)) owns its own temporary guard.
    state = sys.modules[__name__]
    facade = sys.modules.get(__package__ + ".vllm_ascend")
    if facade is not None and "_BOOT_HEAP_FROZEN_PID" in vars(facade):
        state = facade
    pid = os.getpid()
    if state._BOOT_HEAP_FROZEN_PID != pid:
        gc.collect()
        gc.freeze()
        state._BOOT_HEAP_FROZEN_PID = pid


@contextmanager
def preserve_boot_freeze_gc(
    npu_mod, *, coalesce_gc: bool = False, suppress_post_empty_cache: bool = False
):
    """Preserve the worker's permanent generation across vLLM capture windows."""
    was_enabled = gc.isenabled()
    times = {}
    start = monotonic_ns()
    facade_hook("_freeze_boot_heap_once", _freeze_boot_heap_once)()
    if not coalesce_gc:
        gc.collect()
    gc.disable()
    try:
        times["gc_before_ms"] = (monotonic_ns() - start) / 1e6
        if coalesce_gc:
            start = monotonic_ns()
            if npu_mod.mem_get_info()[0] < 1024 * (1 << 20):
                npu_mod.empty_cache()
            times["empty_cache_before_ms"] = (monotonic_ns() - start) / 1e6
        with HookStack() as stack:
            # The runner imports the function by name. Also cover callers that
            # look it up on gc_utils at capture time.
            for path in ("vllm.v1.worker.gpu.model_runner", "vllm.utils.gc_utils"):
                module = sys.modules.get(path)
                if hasattr(module, "freeze_gc_for_cudagraph_capture"):
                    stack.patch(module, "freeze_gc_for_cudagraph_capture", nullcontext)
            assert not gc.isenabled(), "GC enabled before capture"
            yield times
            assert not gc.isenabled(), "GC enabled during capture"
    finally:
        start = monotonic_ns()
        (gc.enable if was_enabled else gc.disable)()
        if not coalesce_gc:
            gc.collect()
        times["gc_after_ms"] = (monotonic_ns() - start) / 1e6
    if not suppress_post_empty_cache:
        start = monotonic_ns()
        npu_mod.empty_cache()
        times["empty_cache_after_ms"] = (monotonic_ns() - start) / 1e6


def _capture_model(
    runner,
    torch,
    *,
    preserve_boot_freeze: bool = True,
    coalesce_capture_gc=False,
    suppress_post_capture_empty_cache=False,
    wake=False,
):
    """Profile the exclusive V2 worker, restoring every temporary hook on exit."""
    device = torch.npu
    if wake:
        # Wake already owns the boot GC window and runs stock capture, unprofiled.
        runner.capture_model()
        device.synchronize()
        return
    accelerator = getattr(torch, "accelerator", None)
    upstream = sys.modules.get("vllm.v1.worker.gpu.model_runner")
    # Coalescing always owns the GC window, even when stock GC is otherwise requested.
    managed_gc = preserve_boot_freeze or coalesce_capture_gc
    times = dict.fromkeys(
        (
            "gc_before_ms",
            "empty_cache_before_ms",
            "empty_cache_after_ms",
            "gc_after_ms",
            "gc_unfreeze_ms",
            "sync_ms",
        ),
        0.0,
    )
    graph_times = {}
    started = monotonic_ns()

    def timed(key, fn, *args, **kwargs):
        t = monotonic_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            times[key] += (monotonic_ns() - t) / 1e6

    @contextmanager
    def stock_window(*args, **kwargs):
        t = monotonic_ns()
        with stock_gc(*args, **kwargs):
            times["gc_before_ms"] += (monotonic_ns() - t) / 1e6
            try:
                yield
            finally:
                end = monotonic_ns()
        times["gc_after_ms"] += (monotonic_ns() - end) / 1e6 - times["gc_unfreeze_ms"]

    @contextmanager
    def measure_graph(graph, *args, **kwargs):
        assert not gc.isenabled(), "GC enabled at NPU graph entry"
        t = monotonic_ns()
        # Memory/API calls nested inside the graph context have their own timers.
        nested = sum(times.values())
        with original_graph(graph, *args, **kwargs) as value:
            assert not gc.isenabled(), "GC enabled during NPU graph capture"
            try:
                yield value
            finally:
                assert not gc.isenabled(), "GC enabled at NPU graph exit"
        graph_times[id(graph)] = (monotonic_ns() - t) / 1e6 - (sum(times.values()) - nested)

    def after_capture():
        return bool(graph_times or runner.cudagraph_manager.graphs)

    def flush(*args, **kwargs):
        after = after_capture()
        # Managed captures flush once after the post-capture collection.
        if (after and (managed_gc or suppress_post_capture_empty_cache)) or (
            not after and coalesce_capture_gc
        ):
            return
        key = "empty_cache_after_ms" if after else "empty_cache_before_ms"
        return timed(key, original_empty, *args, **kwargs)

    def memory_info(*args, **kwargs):
        key = "sync_ms" if after_capture() else "empty_cache_before_ms"
        return timed(key, original_info, *args, **kwargs)

    with HookStack() as stack:
        if managed_gc:
            gc_times = stack.enter_context(
                preserve_boot_freeze_gc(
                    device,
                    coalesce_gc=coalesce_capture_gc,
                    suppress_post_empty_cache=suppress_post_capture_empty_cache,
                )
            )
        else:
            stack.callback(gc.enable if gc.isenabled() else gc.disable)
            stock_gc = getattr(upstream, "freeze_gc_for_cudagraph_capture", None)
            if stock_gc is not None:
                stack.patch(upstream, "freeze_gc_for_cudagraph_capture", stock_window)
            unfreeze = gc.unfreeze
            stack.patch(gc, "unfreeze", lambda: timed("gc_unfreeze_ms", unfreeze))
            gc.disable()
        if accelerator is not None:
            original_empty = accelerator.empty_cache
            original_info = accelerator.get_memory_info
            stack.patch(accelerator, "empty_cache", flush)
            stack.patch(accelerator, "get_memory_info", memory_info)
        original_graph = getattr(device, "graph", None)
        if original_graph is not None:
            stack.patch(device, "graph", measure_graph)
        assert not gc.isenabled(), "GC enabled before capture_model"
        with _capture_task_queue(lambda: timed("sync_ms", device.synchronize)):
            runner.capture_model()
    if managed_gc:
        for key, duration in gc_times.items():
            times[key] += duration
    buckets = {}
    for desc, graph in runner.cudagraph_manager.graphs.items():
        duration = graph_times.get(id(graph), graph_times.get(id(getattr(graph, "graph", None))))
        if duration is not None:
            buckets[str(desc.num_tokens)] = duration
    times["acl_capture_ms"] = sum(graph_times.values())
    total = (monotonic_ns() - started) / 1e6
    times["other_ms"] = total - sum(times.values())
    times.update(
        total_capture_ms=total,
        per_bucket_ms=buckets,
        acl_capture_per_bucket_ms=buckets,
        sync_after_ms=times["sync_ms"],
    )
    return times


class GraphCaptureController:
    """A short-lived view. The worker owns all persistent graph and bank references."""

    def __init__(self, worker):
        self.worker = worker

    def attach_baseline_if_needed(self):
        worker = self.worker
        if worker.caps.enforce_eager or worker.attached:
            return
        from vllm.platforms import current_platform

        if worker.preserve_boot_freeze:
            facade_hook("_freeze_boot_heap_once", _freeze_boot_heap_once)()
        manager = worker.runner.cudagraph_manager
        pool = getattr(manager, "pool", None)
        if pool is None:
            pool = current_platform.get_global_graph_pool()
        worker.boot_fields = [
            (o, k, vars(o).get(k, _MISSING))
            for o, k in _pool_attributes(current_platform, worker.backend)
        ]
        worker.bank = adopt_base(worker, pool, slot_digest({}))
        worker.bank.aux = [row for row in managers(worker.runner) if row[2] is not manager]
        if worker.baseline_mode == "marked_on_first_attach":
            borrowed, stock = worker.banks, worker.bank
            from ..core.graph_bank import GraphBankPool

            worker.banks = GraphBankPool(
                "Base", borrowed.max_banks, borrowed.device, on_retire_graph=borrowed.on_retire_graph
            )
            worker.banks.begin("boot", "Base")
            try:
                worker._capture(
                    "boot", "Base", worker.caps.captured_buckets, {}, manager, worker.bank.params
                )
                worker.bank = worker.banks.staged_banks["boot"]
                worker.bank.captured_digest = slot_digest({})
                worker._select()
                worker.banks.commit("boot", "Base")
            except BaseException:
                failed, worker.banks, worker.bank = worker.banks, borrowed, stock
                worker._select()
                failed.abort("boot")
                borrowed.release_bank(borrowed.committed_banks.pop("Base"))
                worker.bank = None
                raise
            worker.boot_manager = worker.bank.manager
            worker.boot_map = worker.bank.graph_map
            worker.boot_pool = worker.boot_manager.pool
            worker.boot_fields = []
            # The complete replacement now owns all serving descriptors. Retire
            # the previous manager only after the pointer flip has succeeded.
            stock.borrowed = False
            borrowed.release_bank(borrowed.committed_banks.pop("Base"))
        worker.snapshots = CompilerSnapshotBank(worker.banks)
        worker.attached = True

    def _select(self):
        worker = self.worker
        from vllm.platforms import current_platform

        if worker.bank is None:
            return
        check_owners(worker.runner, worker.owners)
        if worker.bank.borrowed:
            for o, k, v in worker.boot_fields:
                _restore_attributes(o, {k: v})
        else:
            for owner, attr in _pool_attributes(current_platform, worker.backend):
                setattr(owner, attr, worker.bank.manager.pool)
        for obj, key, value in getattr(worker.bank, "aux", ()):
            setattr(obj, key, value)
        worker.runner.cudagraph_manager = worker.bank.manager
        worker.backend._graph_params = worker.bank.params
        if worker._uses_runtime_controller():
            worker.runtime.bind_manager(worker.bank.manager)

    def _capture(self, tx, version, sizes, slots, old, old_params):
        worker = self.worker
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        shadow = copy.copy(old)
        vars(shadow).pop("run_fullgraph", None)
        shadow.graphs = {}
        shadow._graphs_captured = False
        if worker._uses_runtime_controller():
            # Capture the complete inventory. Restrict dispatch only on activation.
            worker.runtime.bind_manager(shadow, boot=True)
        shadow._capture_descs = {
            mode: [d for d in group if d.num_tokens in sizes]
            for mode, group in shadow._capture_descs.items()
            if any(d.num_tokens in sizes for d in group)
        }
        shadow.pool = current_platform.graph_pool_handle()
        if shadow.pool == worker.boot_pool or shadow.pool in worker.banks.pools:
            raise RecoveryRequired("allocator reused live pool")
        shadow.aux_hidden_states = []
        targets = getattr(
            worker.plan, "executable_targets", worker.plan.affected_symbols if worker.plan else ()
        )
        worker.target_marker = bool(targets)
        draft_slots = worker._draft_slots(targets)
        native_tags = {
            m.ref.target_symbol: int(str(m.note["artifact_tag_u64"]), 0) for m in worker.native_meta
        }
        descriptors = {descriptor_key(d): d.num_tokens for d in old.graphs if d.num_tokens in sizes}
        matrix, tags = {}, {}
        if not worker.clean:
            symbols = [*targets, *draft_slots.values()]
            if not targets or any(key.startswith("attention@") for key in slots):
                symbols.append("attention")
            for symbol in symbols:
                width = 4 if symbol in native_tags else 1
                matrix[symbol] = {
                    key: torch.zeros(width, device="npu", dtype=torch.int64) for key in descriptors
                }
                if width == 4:
                    tags[symbol] = {k: native_tags[symbol] for k in descriptors}
            validate_storage(
                (matrix, tags),
                *(
                    (b.symbol_bucket_markers, b.symbol_bucket_tags)
                    for b in worker.banks.committed_banks.values()
                ),
            )
        worker.bucket_markers = (matrix.get("attention") or next(iter(matrix.values()))) if matrix else {}
        worker.capture_key = None

        def select(key):
            worker.capture_key = key
            ROUTES.clear()
            worker.native_verifier.buffers.clear()
            if key is None or not matrix:
                return
            for i, symbol in enumerate(targets):
                ROUTES[i] = matrix[symbol][key]
            for i, symbol in draft_slots.items():
                ROUTES[i] = matrix[symbol][key]
            for meta in worker.native_meta:
                worker.native_verifier.buffers[meta.ref.sha256] = matrix[meta.ref.target_symbol][key]

        if len(descriptors) == 1:
            select(next(iter(descriptors)))
        worker.capture_window, worker.capturing_slots = True, slots
        before = worker.stats.capture_call_counts.copy()
        aux = []
        try:
            with HookStack() as stack:
                _reuse_external_events(stack, torch.npu, worker._retired_external_events)
                if not CaptureDescriptors.bind(stack, shadow, select):
                    shadow._capture_descs = {
                        mode: CaptureDescriptors(group, select)
                        for mode, group in shadow._capture_descs.items()
                    }
                for root, key, prior in managers(worker.runner):
                    if prior is old:
                        continue
                    replica = copy.copy(prior)
                    replica.graphs = {}
                    replica._graphs_captured = False
                    replica.pool = shadow.pool
                    replica.aux_hidden_states = []
                    aux.append((root, key, replica))
                    stack.patch(root, key, replica)
                stack.patch(worker.runner, "cudagraph_manager", shadow)
                stack.patch(worker.backend, "_graph_params", None)
                if not (worker.target_marker and worker.plan.requires_compiler_invalidation):
                    owner = worker.attention()
                    stack.patch(owner, "forward", worker.wrap(owner.forward))
                if worker.target_marker and not worker.plan.requires_compiler_invalidation:
                    worker.patch_target(stack, sizes)
                with (
                    _capture_pool(current_platform, worker.backend, shadow.pool),
                    set_current_vllm_config(worker.cfg),
                ):
                    worker.backend.set_graph_params(shadow.capture_sizes)
                    worker.capture_profile_ms = facade_hook("_capture_model", _capture_model)(
                        worker.runner,
                        torch,
                        preserve_boot_freeze=worker.preserve_boot_freeze,
                        coalesce_capture_gc=worker.coalesce_capture_gc,
                        suppress_post_capture_empty_cache=worker.suppress_post_capture_empty_cache,
                    )
                params = worker.backend.get_graph_params()
            private = shadow.graphs.copy()
            if (
                set(private) != {d for d in old.graphs if d.num_tokens in sizes}
                or shadow.hidden_states is not old.hidden_states
            ):
                raise RecoveryRequired("unexpected graph descriptors or output storage")
            for d, g in old.graphs.items():
                if d not in private:
                    shadow.graphs[d] = g
                    for k in ("events", "handles", "workspaces", "attn_params"):
                        old_table = getattr(old_params, k, {})
                        if d.num_tokens in old_table:
                            getattr(params, k)[d.num_tokens] = old_table[d.num_tokens]
            shadow._capture_descs = old._capture_descs
            if any(not m.graphs for _, _, m in aux):
                raise RecoveryRequired("draft capture incomplete")
            worker.capture_hits = dict(worker.stats.capture_call_counts - before)
            worker.banks.validate(
                tx,
                private,
                shadow.pool,
                share_from=worker.banks.active if worker.banks.committed_banks else None,
                manager=shadow,
                params=params,
                artifact=None if worker.clean else worker.bucket_markers,
            )
            bank = worker.banks.staged_banks[tx]
            bank.aux = aux
            bank.symbol_bucket_markers, bank.symbol_bucket_tags = matrix, tags
            bank.native_tag = next(iter(native_tags.values()), None)
        except BaseException:
            torch.npu.synchronize()
            shared = {id(g) for _, _, m in managers(worker.runner) for g in m.graphs.values()}
            for m in [shadow, *(m for _, _, m in aux)]:
                for g in m.graphs.values():
                    if id(g) not in shared:
                        reset_graph(g)
                m.graphs = {}
                m.pool = m.hidden_states = m.intermediate_tensors = None
            raise
        finally:
            ROUTES.clear()
            worker.capture_window = False
            worker.bucket_markers = worker.capturing_slots = None
            worker.native_verifier.buffers.clear()

    def recapture_clean(self):
        worker = self.worker
        worker.strip()
        worker.drain()
        worker.bank = worker.old[2]
        worker._select()
        CompilerLifecycle(worker).undo_recompile()
        worker.banks.abort(worker._active_tx_id)
        worker.clean = True
        worker.materialize_graph()
        worker.bank = worker.banks.select(worker._active_tx_id, worker.target)
        worker.install()
        worker.flush()
