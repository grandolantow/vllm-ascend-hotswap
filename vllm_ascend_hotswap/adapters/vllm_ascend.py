"""vLLM V2 exclusive LLM.generate adapter. Only workers import device libraries."""

from contextlib import contextmanager, nullcontext
import gc
from dataclasses import is_dataclass, replace
from enum import Enum
import json
from types import MethodType, ModuleType, UnionType
from typing import get_args, get_origin
import weakref
import copy
import hashlib
import marshal
import os
from pathlib import Path
import sys
from time import monotonic_ns
from uuid import uuid4

from .numeric import numeric, speculation, spec_totals, with_spec
from .compiler_bank import CompilerSnapshotBank, configuration, executable, state
from .fingerprint import binding_digest, Semantic, comparable, callable_code
from .markers import ROUTES, CaptureDescriptors, KernelLaunch, compiled_touch, validate_storage
from .native import NativeArtifactVerifier, native_binding, resolve_symbol, native_locations
from .compiler import ScopedVllmBackendObserver, verify_slots
from .worker import SerialAdapter, Worker
from .runtime import SleepExtension, VllmRuntimeController, rss_anatomy, allow_nz2
from ..core.binding import build_slot, stage_modules
from ..core.graph_bank import descriptor_key, graph_identity_map, reset_graph, reclaim_memory
from ..core.types import (
    to_wire,
    AdapterCapabilities,
    CompiledOpBypassError,
    ConsistencyError,
    LogicalState,
    MemorySnapshot,
    PhysicalIncarnation,
    ProbeOutcome,
    RecoveryRequired,
    digest,
    RankWitness,
    RankReceipt,
    strict_rpc_ok,
    TxEnvelope,
    PlanResult,
)

from .attach import assigned_devices, adopt_base, rank_identity, check_owners, managers
from .hooks import HookStack, observe, assert_post_tx_clean, compiler_cleanliness, trial_cleanliness
from .runtime import TurboCaMemGenerationHook as TurboCaMemGenerationHook
from .compiler import (
    NativeCompilerCacheHook,
    validate_w8a8_fusions,
    CompilerInvalidationError,
    _compilation_mode,
    _restore_attributes,
    _MISSING,
    _patch_vllm_envs as _patch_vllm_envs,
)
from collections import Counter
from typing import Union, get_type_hints


def hsb_memory(devices=None, *, npu=None):
    visible = assigned_devices(devices)
    if npu is None:
        if visible != assigned_devices():
            raise ValueError("visibility mismatch")
        import torch

        npu = torch.npu
    index = npu.current_device()
    if not 0 <= index < len(visible):
        raise ValueError("unassigned local device")
    npu.synchronize()
    free, total = npu.mem_get_info()
    stats = npu.memory_stats()
    proc = Path("/proc/self")
    rss = maps = fds = 0
    if proc.is_dir():
        rss = int((proc / "status").read_text().split("VmRSS:")[1].split()[0])
        with (proc / "maps").open("rb") as stream:
            maps = sum(1 for _ in stream)
        fds = len(list((proc / "fd").iterdir()))
    snap = MemorySnapshot(
        (total - free) / 2**20,
        npu.memory_allocated() / 2**20,
        npu.memory_reserved() / 2**20,
        stats.get("segment.all.current", 0),
        stats.get("inactive_split_bytes.all.current", 0),
        stats.get("num_alloc_retries", 0),
        stats.get("num_ooms", 0),
        rss,
        maps,
        fds,
    )
    return dict(device=str(visible[index]), pid=os.getpid(), **to_wire(snap))


def slot_digest(slots):
    """Hash the installed code objects independently of the requested manifest and graph map."""
    return digest(
        {key: hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest() for key, fn in slots.items()}
    )


class _SilentMarker:
    def add_(self, value):
        return self


class _Policy:
    """Committed policy has no transaction counter and retains sampler attributes."""

    def __init__(self, fn, original):
        self.fn, self.original = fn, original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args, **kw):
        return self.fn(self.original, *args, **kw)


class _Sampler:
    def __init__(self, worker, original):
        self.worker, self.original = worker, original

    def __getattr__(self, key):
        return getattr(self.original, key)

    def __call__(self, *args, **kw):
        self.worker.stats.infer_call_counts["policy"] += 1
        return self.original(*args, **kw)


def _sample_tensor_bytes(raw, torch, limit=65536):
    """Sample up to `limit` raw storage bytes without triggering ACLNN format casts on NZ/C0_16."""
    dev = getattr(raw, "device", None)
    dev_type = getattr(dev, "type", None)
    if dev_type == "npu":
        try:
            import acl
            import ctypes
        except ImportError:
            acl = None
        if acl is not None:
            st = raw.untyped_storage()
            nbytes = int(st.nbytes())
            offset = min(int(raw.storage_offset()) * int(raw.element_size()), nbytes)
            n = min(nbytes - offset, limit)
            if n <= 0:
                if raw.numel() > 0:
                    raise RuntimeError("empty NPU storage for non-empty parameter")
                return b""
            ptr = int(st.data_ptr())
            if ptr == 0:
                raise RuntimeError("null NPU storage pointer for non-empty parameter")
            buf = (ctypes.c_ubyte * n)()
            ret = acl.rt.memcpy(ctypes.addressof(buf), n, ptr + offset, n, 2)
            if ret != 0:
                raise RuntimeError(f"acl.rt.memcpy D2H weight sample failed: rc={ret}")
            return bytes(buf)
    elif dev_type == "cpu":
        st = raw.untyped_storage()
        nbytes = int(st.nbytes())
        offset = min(int(raw.storage_offset()) * int(raw.element_size()), nbytes)
        n = min(nbytes - offset, limit)
        return bytes(st[offset : offset + n]) if n > 0 else b""
    # Keep rank >= 2 before .to("cpu") so CANN aclnnNpuFormatCast(NZ->ND) preserves Nz-dim == ND-dim + 2.
    sample = (
        raw.reshape(-1)[:limit].to("cpu").contiguous()
        if len(raw.shape) <= 1
        else raw.to("cpu").reshape(-1)[:limit].contiguous()
    )
    return sample.view(torch.uint8).numpy().tobytes()


def _sample_weights(model, torch):
    """Bound host transfers per tensor. Read raw physical bytes for NPU NZ/C0_16 & CPU tensors."""
    weights = hashlib.sha256()
    pointers = []
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is not None and callable(getattr(npu_mod, "synchronize", None)):
        try:
            if not callable(getattr(npu_mod, "is_available", None)) or npu_mod.is_available():
                npu_mod.synchronize()
        except Exception:
            pass
    torch_npu = sys.modules.get("torch_npu")
    for name, p in model.named_parameters():
        pointers.append(p.data_ptr())
        raw = p.detach()
        fmt = None
        if getattr(getattr(raw, "device", None), "type", None) == "npu" and torch_npu is not None:
            try:
                fmt = int(torch_npu.get_npu_format(raw))
            except Exception:
                fmt = None
        weights.update(json.dumps([name, list(p.shape), str(p.dtype), list(p.stride()), fmt]).encode())
        weights.update(_sample_tensor_bytes(raw, torch))
    return weights.hexdigest(), pointers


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


def _decode_only():
    try:
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
    except (ImportError, AssertionError, AttributeError, RuntimeError):
        return True  # Unknown mode cannot excuse an eager fallback.

    def decode(meta):
        if isinstance(meta, (tuple, list)):
            return all(map(decode, meta))
        if (
            isinstance(meta, dict)
            and not {"num_prefills", "num_prefill_tokens", "is_prefill", "decode_only"} & meta.keys()
        ):
            return all(map(decode, meta.values()))
        get = meta.get if isinstance(meta, dict) else lambda k: getattr(meta, k, None)
        if get("decode_only") is False:
            return False
        return not any(get(k) for k in ("num_prefills", "num_prefill_tokens", "is_prefill"))

    return decode(metadata)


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
    global _BOOT_HEAP_FROZEN_PID
    pid = os.getpid()
    if _BOOT_HEAP_FROZEN_PID != pid:
        gc.collect()
        gc.freeze()
        _BOOT_HEAP_FROZEN_PID = pid


@contextmanager
def preserve_boot_freeze_gc(
    npu_mod, *, coalesce_gc: bool = False, suppress_post_empty_cache: bool = False
):
    """Preserve the worker's permanent generation across vLLM capture windows."""
    was_enabled = gc.isenabled()
    times = {}
    start = monotonic_ns()
    _freeze_boot_heap_once()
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
):
    """Profile the exclusive V2 worker, restoring every temporary hook on exit."""
    device = torch.npu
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
        runner.capture_model()
        timed("sync_ms", device.synchronize)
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


def excluded_window(probe):
    target = probe["excluded_descriptor"]
    group = probe.get("excluded_probe", (target,))
    if not isinstance(group, (list, tuple, set, frozenset)) or target not in group:
        raise ConsistencyError("excluded probe group missing target")
    return tuple(group)


def edited_fused_norm(patches):
    import ast
    def calls(src):
        return [ast.dump(node) for node in ast.walk(ast.parse(src))
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                and node.func.attr=="npu_add_rms_norm"]
    return any(calls(m.original_source)!=calls(m.new_source) for m in patches)


def first_input_norm(group, layer=0):
    """Select the same text decoder site for live capture, shadow and diagnostics."""
    matches = [
        (path, module)
        for path, module in group
        if ("." + path).endswith(f".layers.{layer}.input_layernorm")
        and not any(part.startswith(("vision","visual","mtp","draft","speculat","multi_token"))
                    or part.endswith(("_mtp","_vision")) for part in path.lower().split("."))
    ]
    if len(matches) != 1:
        raise ConsistencyError(f"no unique text decoder layer-{layer} input norm")
    return matches[0]


class VllmWorker(Worker):
    """One process per rank. Selective capture shares only untouched descriptors and metadata."""

    fuse_witness = True

    def __init__(
        self,
        worker,
        *,
        compiler=None,
        incarnation_epoch=0,
        max_banks=2,
        evict_on_rollback: bool = True,
        baseline_mode="adopt_stock",
        native_verifier=None,
        engine_flush=False,
        preserve_boot_freeze: bool = True,
        coalesce_capture_gc: bool = False,
        suppress_post_capture_empty_cache: bool = False,
    ):
        self.preserve_boot_freeze = preserve_boot_freeze
        self.coalesce_capture_gc = coalesce_capture_gc
        self.suppress_post_capture_empty_cache = suppress_post_capture_empty_cache
        devices = assigned_devices()
        import torch
        from vllm_ascend.compilation import acl_graph

        self.runner, self.cfg = worker.model_runner, worker.vllm_config
        self.model, self.backend = self.runner.get_model(), acl_graph
        pc = self.cfg.parallel_config
        manager = getattr(self.runner, "cudagraph_manager", None)
        dp, tp, rank = rank_identity(pc, worker.rank, devices)
        graph_mode = getattr(
            manager, "cudagraph_mode", getattr(self.cfg.compilation_config, "cudagraph_mode", None)
        )
        mode_name = getattr(graph_mode, "name", str(graph_mode).split(".")[-1])
        eager = bool(getattr(self.cfg.model_config, "enforce_eager", False)) or mode_name == "NONE"
        sizes = () if eager else tuple(sorted({d.num_tokens for d in getattr(manager, "graphs", {})}))
        if not eager and (mode_name != "FULL_DECODE_ONLY" or not sizes):
            raise ValueError("FULL_DECODE_ONLY graphs required")
        if baseline_mode not in ("adopt_stock", "marked_on_first_attach"):
            raise ValueError("invalid baseline mode")
        self.baseline_mode = baseline_mode
        self.raw_worker = worker
        self.engine_flush = engine_flush
        self.prefix_cache = self.cfg.cache_config.enable_prefix_caching
        self.native_verifier = native_verifier or NativeArtifactVerifier()
        mc = self.cfg.model_config
        mode = _compilation_mode(self.cfg.compilation_config.mode)
        if not eager and compiler is None and mode != "0":
            compiler = NativeCompilerCacheHook(
                self.runner, ScopedVllmBackendObserver(self.runner), ("AscendRMSNorm", "AscendGemmaRMSNorm", "AscendSiluAndMul")
            )
        ops = tuple(compiler.ops) if compiler else ()
        caps = AdapterCapabilities(
            "vllm_ascend",
            "NONE" if eager else "FULL_DECODE_ONLY",
            mode,
            eager,
            sizes,
            not eager,
            supports_online_shadow_prepare=not eager
            and (
                (mode == "0" and os.getenv("VAHS_ENABLE_SHADOW") == "1")
                or (
                    mode == "3"
                    and bool(os.getenv("VAHS_SHADOW_FACTORY"))
                    and bool(os.getenv("VAHS_CANN_VERSION"))
                    and isinstance(compiler, NativeCompilerCacheHook)
                    and isinstance(compiler.observe, ScopedVllmBackendObserver)
                    and callable(
                        getattr(getattr(torch, "compiler", None), "load_compiled_function", None)
                    )
                )
            ),
            supports_compiler_invalidation=compiler is not None,
            compiled_lowered_ops=ops,
            max_banks=max_banks,
            evict_on_rollback=evict_on_rollback,
            draft_classes=tuple(sorted({
                type(m).__module__ + "." + type(m).__qualname__
                for m in getattr(getattr(getattr(self.runner, "speculator", None), "model", None), "modules", lambda: ())()
            })),
            prefix_cache=self.prefix_cache,
            descriptors={
                descriptor_key(d): [d.num_tokens, getattr(d, "num_reqs", None) or d.num_tokens]
                for d in manager.graphs
            }
            if not eager
            else {},
            opaque_ops=tuple(getattr(compiler, "opaque_ops", ())),
        )
        weights, ptrs = _sample_weights(self.model, torch)
        proc = Path("/proc/self")
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        physical = devices[torch.npu.current_device()]
        ident = PhysicalIncarnation(
            rank,
            rank,
            tp,
            dp,
            0,
            rank if pc.enable_expert_parallel else 0,
            node,
            os.readlink(proc / "ns/pid"),
            os.getpid(),
            (proc / "stat").read_text().rsplit(")", 1)[1].split()[19],
            uuid4().hex,
            f"{node}:{physical}",
            digest(ptrs),
            incarnation_epoch,
        )
        logical = LogicalState(
            "Base",
            "Base",
            str(mc.model),
            hashlib.sha256(
                json.dumps(mc.hf_config.to_dict(), sort_keys=True, default=str).encode()
            ).hexdigest(),
            str(mc.dtype),
            pc.tensor_parallel_size,
            pc.data_parallel_size,
            1,
            pc.enable_expert_parallel,
            len(ptrs),
            weights,
        )
        super().__init__(
            caps, ident, logical, range(pc.data_parallel_size * pc.tensor_parallel_size), torch.npu
        )
        self.hook = compiler
        self.supports_compiled_snapshots = isinstance(compiler, NativeCompilerCacheHook) and isinstance(
            compiler.observe, ScopedVllmBackendObserver
        )
        self.runtime = getattr(worker, "hybridrsi_runtime", None)
        self.stats.capturing = torch.npu.is_current_stream_capturing
        self.slots = {}
        self.capture_window = False
        self.native_sampler = self.runner.sampler
        self.attached = self.clean = False
        self.verify_stack = None
        self.bucket_replays = Counter()
        self.excluded_probe_calls = Counter()
        self.capture_hits = {}
        self.native_meta = ()
        self.native_tag = None
        self._deferred = None
        self.boot_map = {} if eager else graph_identity_map(manager.graphs.items())

    def attention(self):
        return next(
            m
            for path, m in self.model.named_modules()
            if path.endswith(".self_attn")
            and not set(path.split(".")) & {"vision", "visual", "vision_model"}
        )

    def reclaim(self):
        import torch

        reclaim_memory(torch.npu)
        return True

    def drain(self):
        self.banks.device.synchronize()
        for _, _, manager in managers(self.runner):
            stream = getattr(manager, "update_stream", None)
            if stream is not None:
                stream.synchronize()

    def attach_baseline_if_needed(self):
        if self.caps.enforce_eager or self.attached:
            return
        from vllm.platforms import current_platform

        if self.preserve_boot_freeze:
            _freeze_boot_heap_once()
        manager = self.runner.cudagraph_manager
        pool = getattr(manager, "pool", None)
        if pool is None:
            pool = current_platform.get_global_graph_pool()
        self.boot_fields = [
            (o, k, vars(o).get(k, _MISSING)) for o, k in _pool_attributes(current_platform, self.backend)
        ]
        self.bank = adopt_base(self, pool, slot_digest({}))
        self.bank.aux = [row for row in managers(self.runner) if row[2] is not manager]
        if self.baseline_mode == "marked_on_first_attach":
            borrowed, stock = self.banks, self.bank
            from ..core.graph_bank import GraphBankPool

            self.banks = GraphBankPool("Base", borrowed.max_banks, borrowed.device)
            self.banks.begin("boot", "Base")
            try:
                self._capture("boot", "Base", self.caps.captured_buckets, {}, manager, self.bank.params)
                self.bank = self.banks.staged_banks["boot"]
                self.bank.captured_digest = slot_digest({})
                self._select()
                self.banks.commit("boot", "Base")
            except BaseException:
                failed, self.banks, self.bank = self.banks, borrowed, stock
                self._select()
                failed.abort("boot")
                borrowed.release_bank(borrowed.committed_banks.pop("Base"))
                self.bank = None
                raise
            self.boot_manager = self.bank.manager
            self.boot_map = self.bank.graph_map
            self.boot_pool = self.boot_manager.pool
            self.boot_fields = []
            # The complete replacement now owns all serving descriptors. Retire
            # the previous manager only after the pointer flip has succeeded.
            stock.borrowed = False
            borrowed.release_bank(borrowed.committed_banks.pop("Base"))
        self.snapshots = CompilerSnapshotBank(self.banks)
        self.attached = True

    def _hook_state(self):
        # Store identities only: diagnostics must not pin methods or retired managers.
        def field(obj, key):
            return id(vars(obj).get(key, _MISSING)) if obj is not None else None

        manager = getattr(self.runner, "cudagraph_manager", None)
        try:
            attn = self.attention()
        except (StopIteration, AttributeError):
            attn = None
        envs = sys.modules.get("vllm.envs")
        return {
            "run_fullgraph_native": field(manager, "run_fullgraph"),
            "self_attn_native": field(attn, "forward"),
            "gc_utils_restored": tuple(
                field(sys.modules.get(path), "freeze_gc_for_cudagraph_capture")
                for path in ("vllm.utils.gc_utils", "vllm.v1.worker.gpu.model_runner")
            ),
            "vllm_envs_restored": tuple(
                (os.getenv(key), field(envs, key))
                for key in (
                    "VLLM_CACHE_ROOT",
                    "VLLM_USE_AOT_COMPILE",
                    "VLLM_DISABLE_COMPILE_CACHE",
                    "VLLM_USE_MEGA_AOT_ARTIFACT",
                    "ASCEND_CACHE_PATH",
                    "TORCHINDUCTOR_CACHE_DIR",
                )
            ),
        }

    def assert_post_tx_clean(self):
        assert_post_tx_clean(worker=self)

    def strip(self):
        if self.verify_stack:
            self.verify_stack.close()
            self.verify_stack = None
        self.decode_events = []
        self.excluded_probe = self.decode_descriptor = None
        self.stats.freeze_stats()
        self.native_verifier.buffers.clear()

    def set_excluded_probe(self, tx_id, key):
        if (
            tx_id != self._active_tx_id or not self.activated or not self.verify_stack
            or (key is None) == (self.excluded_probe is None)
        ):
            raise ConsistencyError("invalid excluded probe window")
        if key is not None:
            if isinstance(key, str):
                key = (key,)
            if not isinstance(key, (tuple, list, set, frozenset)) or not key or not all(
                isinstance(k, str) for k in key
            ):
                raise ConsistencyError("invalid excluded probe group")
            key = frozenset(key)
            descriptors = self.plan.descriptors
            if (not key.issubset(self.plan.excluded_descriptors)
                    or not key.issubset(descriptors)
                    or len({descriptors[k][1] for k in key}) != 1):
                raise ConsistencyError("invalid excluded probe descriptors")
        self.excluded_probe = key
        self.decode_descriptor = None
        return True

    def wrap(self, original):
        def forward(*args, **kw):
            out = original(*args, **kw)
            n = out.shape[0]
            if n not in self.caps.captured_buckets:
                return out
            if not self.capture_window:
                if _decode_only():
                    key = getattr(self, "decode_descriptor", None)
                    if (
                        key is not None and self.excluded_probe and key in self.excluded_probe
                        and self.activated and key in self.plan.excluded_descriptors
                        and self.plan.descriptors[key][0] == n
                    ):
                        self.excluded_probe_calls[key] += 1
                    else:
                        self.python_calls += 1
                return out
            if self.stats.capturing():
                self.stats.capture_call_counts[f"attention@{n}"] += 1
            fn = self.capturing_slots.get(f"attention@{n}")
            if fn:
                return fn(out, _SilentMarker() if self.clean else self.bucket_markers[self.capture_key])
            if not self.clean and not self.target_marker:
                self.bucket_markers[self.capture_key].add_(1)
            return out

        return forward

    def _check_serving_graphs(self):
        if self.bank is None:
            return
        manager = self.runner.cudagraph_manager
        if (
            manager is not self.bank.manager
            or manager.graphs.keys() != self.bank.descriptors.keys()
            or any(manager.graphs[k] is not lease.graph for k, lease in self.bank.descriptors.items())
        ):
            raise RecoveryRequired("serving graph differs from graph bank")

    def receipt(self, env, op, **kw):
        if op in ("commit", "inspect", "abort"):
            self._check_serving_graphs()
        return super().receipt(env, op, **kw)

    def snapshot(self, *, include_memory=False):
        self._check_serving_graphs()
        row = super().snapshot(include_memory=include_memory)
        if getattr(self, "decode_events", None):
            self.decode_events[-1][1].synchronize()
            row = replace(row, step_ms=tuple(float(a.elapsed_time(b)) for a, b in self.decode_events))
        if not self.bank:
            row = replace(
                row,
                graph_map=self.boot_map,
                descriptor_graphs={
                    descriptor_key(d): graph_identity_map([(d, g)])[str(d.num_tokens)]
                    for d, g in self.runner.cudagraph_manager.graphs.items()
                }
                if self.boot_map
                else {},
                bank_states={"Base": "active"} if self.boot_map else {},
                active_bank_count=int(bool(self.boot_map)),
            )
        row = replace(
            row,
            base_graph_map=self.boot_map,
            markerless=not self.bank or self.bank.artifact is None,
            code_fingerprint=self.fingerprint() if self._active_tx_id and self.activated else "",
            bucket_replays=dict(self.bucket_replays),
            excluded_probe_calls=dict(self.excluded_probe_calls),
            decode_shapes=tuple(sorted(getattr(self,"decode_shapes",()))),
            prefill_calls=getattr(self, "prefill_calls", 0),
            capture_hits=dict(self.capture_hits),
        )
        if self.bank:
            counts, tags = {}, self.bank.symbol_bucket_tags
            for symbol, cells in self.bank.symbol_bucket_markers.items():
                counts[symbol] = {}
                for key, buf in cells.items():
                    count = int(buf[0].item())
                    counts[symbol][key] = count
                    tag = tags.get(symbol, {}).get(key)
                    if tag is not None and count and int(buf[1].item()) % (1 << 64) != tag:
                        raise ConsistencyError("wrong device artifact")
            totals = {
                symbol: sum(values.values()) for symbol, values in counts.items() if symbol != "attention"
            }
            buckets = {}
            for cells in counts.values():
                for key, value in cells.items():
                    n = key.partition(":")[0]
                    buckets[n] = buckets.get(n, 0) + value
            row = replace(
                row,
                bucket_markers=buckets,
                symbol_bucket_markers=counts,
                symbol_bucket_tags=tags,
                descriptor_graphs=self.bank.descriptor_graphs,
                device_markers={**row.device_markers, **totals},
            )
        if self._active_tx_id and self.activated:
            if self._paired_graph():
                if self.trial_hooks is None:
                    if self.recompiled:
                        self.hook.assert_no_aot_bypass()
                    if self.snapshot_restore and self.hook._counts() != self.restore_counts:
                        raise CompiledOpBypassError("Dynamo activity during snapshot restore")
                    if self.snapshot_restore and self.hook._loaded() != self.restore_loads:
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                elif self.recompiled or self.snapshot_restore:
                    # Open trials have no resident loader hooks. Still check real counters
                    # where available, and always validate the pinned callable below.
                    self.hook.check_trial_loads(self.restore_loads if self.snapshot_restore else self.hook.aot_loaded_before)
                snap, modules = self.snapshots.validate(
                    self, self.bank, self._bank_code(self.bank, self.slots)
                )
                if executable(state(modules)) != snap.artifact_sha256:
                    raise ConsistencyError("post-probe compiler drift")
            if self.plan.deleted_members:
                absent = []
                for patch in self.intent.modules:
                    for name in self.plan.deleted_members:
                        if name.startswith(patch.module_name + "."):
                            *parents, key = name[len(patch.module_name) + 1 :].split(".")
                            owner = sys.modules[patch.module_name]
                            for part in parents:
                                owner = vars(owner)[part]
                            if key not in vars(owner):
                                absent.append(name)
                row = replace(row, removed_symbols=tuple(sorted(absent)))
            if self.intent.launch_updates:
                observed = self._runtime_values(self.runtime.snapshot())
                if observed == self.runtime_expected:
                    # Compare the actual dispatch table in requests first. The witness
                    # uses the caller's units, including unambiguous token subsets.
                    sizes = self.intent.launch_updates.get("cuda_graph_bs")
                    if not self.plan.rollback and sizes and sizes != observed["cuda_graph_bs"]:
                        tokens = dict(zip(self.runtime_expected["cuda_graph_bs"], sizes))
                        observed["cuda_graph_bs"] = [tokens[n] for n in observed["cuda_graph_bs"]]
                    row = replace(row, runtime_readback=observed)
        return row

    def memory(self):
        row = hsb_memory()
        row.pop("device")
        row.pop("pid")
        return MemorySnapshot(**row)

    def markers(self):
        banks = [*self.banks.committed_banks.values(), *self.banks.staged_banks.values()]
        return {
            b.version: sum(
                int(marker[0].item()) for marker in {id(m): m for m in b.artifact.values()}.values()
            )
            for b in banks
            if b.artifact is not None
        }

    def evidence_snapshot(self, *, include_memory=False):
        if (
            hasattr(self, "runner")
            and self.bank
            and self.runner.cudagraph_manager is not self.bank.manager
        ):
            raise ConsistencyError("runner graph bank changed")
        artifacts = dict(
            installed=slot_digest(self.slots),
            captured=self.bank.captured_digest if self.bank else slot_digest({}),
            version=self.bank.version if self.bank else "Base",
        )
        if hasattr(self, "capture_profile_ms"):
            artifacts["capture_profile_ms"] = self.capture_profile_ms
        proof = getattr(self.hook, "last_invalidation", None)
        if proof is not None:
            artifacts["compiler_invalidation"] = proof.copy()
        return self.snapshot(include_memory=include_memory), list(self.dispatch), artifacts

    def _select(self):
        from vllm.platforms import current_platform

        if self.bank is None:
            return
        check_owners(self.runner, self.owners)
        if self.bank.borrowed:
            for o, k, v in self.boot_fields:
                _restore_attributes(o, {k: v})
        else:
            for owner, attr in _pool_attributes(current_platform, self.backend):
                setattr(owner, attr, self.bank.manager.pool)
        for obj, key, value in getattr(self.bank, "aux", ()):
            setattr(obj, key, value)
        self.runner.cudagraph_manager = self.bank.manager
        self.backend._graph_params = self.bank.params
        if isinstance(self.runtime, VllmRuntimeController):
            self.runtime.bind_manager(self.bank.manager)

    def _capture(self, tx, version, sizes, slots, old, old_params):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        shadow = copy.copy(old)
        vars(shadow).pop("run_fullgraph", None)
        shadow.graphs = {}
        shadow._graphs_captured = False
        if isinstance(self.runtime, VllmRuntimeController):
            # Capture the complete inventory. Restrict dispatch only on activation.
            self.runtime.bind_manager(shadow, boot=True)
        shadow._capture_descs = {
            mode: [d for d in group if d.num_tokens in sizes]
            for mode, group in shadow._capture_descs.items()
            if any(d.num_tokens in sizes for d in group)
        }
        shadow.pool = current_platform.graph_pool_handle()
        if shadow.pool == self.boot_pool or shadow.pool in self.banks.pools:
            raise RecoveryRequired("allocator reused live pool")
        shadow.aux_hidden_states = []
        targets = getattr(
            self.plan, "executable_targets", self.plan.affected_symbols if self.plan else ()
        )
        self.target_marker = bool(targets)
        draft_slots = self._draft_slots(targets)
        native_tags = {
            m.ref.target_symbol: int(str(m.note["artifact_tag_u64"]), 0) for m in self.native_meta
        }
        descriptors = {descriptor_key(d): d.num_tokens for d in old.graphs if d.num_tokens in sizes}
        matrix, tags = {}, {}
        if not self.clean:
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
                    for b in self.banks.committed_banks.values()
                ),
            )
        self.bucket_markers = (matrix.get("attention") or next(iter(matrix.values()))) if matrix else {}
        self.capture_key = None

        def select(key):
            self.capture_key = key
            ROUTES.clear()
            self.native_verifier.buffers.clear()
            if key is None or not matrix:
                return
            for i, symbol in enumerate(targets):
                ROUTES[i] = matrix[symbol][key]
            for i, symbol in draft_slots.items():
                ROUTES[i] = matrix[symbol][key]
            for meta in self.native_meta:
                self.native_verifier.buffers[meta.ref.sha256] = matrix[meta.ref.target_symbol][key]

        if len(descriptors) == 1:
            select(next(iter(descriptors)))
        self.capture_window, self.capturing_slots = True, slots
        before = self.stats.capture_call_counts.copy()
        aux = []
        try:
            with HookStack() as stack:
                if not CaptureDescriptors.bind(stack, shadow, select):
                    shadow._capture_descs = {
                        mode: CaptureDescriptors(group, select) for mode, group in shadow._capture_descs.items()
                    }
                for root, key, prior in managers(self.runner):
                    if prior is old:
                        continue
                    replica = copy.copy(prior)
                    replica.graphs = {}
                    replica._graphs_captured = False
                    replica.pool = shadow.pool
                    replica.aux_hidden_states = []
                    aux.append((root, key, replica))
                    stack.patch(root, key, replica)
                stack.patch(self.runner, "cudagraph_manager", shadow)
                stack.patch(self.backend, "_graph_params", None)
                if not (self.target_marker and self.plan.requires_compiler_invalidation):
                    owner = self.attention()
                    stack.patch(owner, "forward", self.wrap(owner.forward))
                if self.target_marker and not self.plan.requires_compiler_invalidation:
                    self.patch_target(stack, sizes)
                with (
                    _capture_pool(current_platform, self.backend, shadow.pool),
                    set_current_vllm_config(self.cfg),
                ):
                    self.backend.set_graph_params(shadow.capture_sizes)
                    self.capture_profile_ms = _capture_model(
                        self.runner,
                        torch,
                        preserve_boot_freeze=self.preserve_boot_freeze,
                        coalesce_capture_gc=self.coalesce_capture_gc,
                        suppress_post_capture_empty_cache=self.suppress_post_capture_empty_cache,
                    )
                params = self.backend.get_graph_params()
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
            self.capture_hits = dict(self.stats.capture_call_counts - before)
            self.banks.validate(
                tx,
                private,
                shadow.pool,
                share_from=self.banks.active if self.banks.committed_banks else None,
                manager=shadow,
                params=params,
                artifact=None if self.clean else self.bucket_markers,
            )
            bank = self.banks.staged_banks[tx]
            bank.aux = aux
            bank.symbol_bucket_markers, bank.symbol_bucket_tags = matrix, tags
            bank.native_tag = next(iter(native_tags.values()), None)
        except BaseException:
            torch.npu.synchronize()
            shared = {id(g) for _, _, m in managers(self.runner) for g in m.graphs.values()}
            for m in [shadow, *(m for _, _, m in aux)]:
                for g in m.graphs.values():
                    if id(g) not in shared:
                        reset_graph(g)
                m.graphs = {}
                m.pool = m.hidden_states = m.intermediate_tensors = None
            raise
        finally:
            ROUTES.clear()
            self.capture_window = False
            self.bucket_markers = self.capturing_slots = None
            self.native_verifier.buffers.clear()

    def patch_target(self, stack, sizes):
        targets = getattr(self.plan, "executable_targets", self.plan.affected_symbols)
        native = {m.ref.target_symbol for m in self.native_meta}
        for slot, symbol in enumerate(targets):
            if symbol not in native:
                self._patch_one(stack, symbol, slot)

    def _operator_groups(self, owner):
        draft = getattr(getattr(self.runner, "speculator", None), "model", None)
        groups = []
        for model in (self.model, draft):
            if model is None:
                continue
            named = getattr(model, "named_modules", None)
            rows = named() if callable(named) else (("", m) for m in model.modules())
            instances = [(p, m) for p, m in rows if isinstance(m, owner)]
            if instances:
                groups.append(instances)
        return groups

    def _draft_slots(self, targets):
        # The low 16 slots identify targets. The second lane proves that a
        # shared class also ran in the draft, independently of the main model.
        if not targets or getattr(getattr(self.runner, "speculator", None), "model", None) is None:
            return {}
        native = {m.ref.target_symbol for m in self.native_meta}
        slots = {}
        for i, symbol in enumerate(targets):
            if symbol in native:
                continue
            owner, key = resolve_symbol(symbol)
            if (
                isinstance(owner, type)
                and not isinstance(vars(owner)[key], (staticmethod, classmethod))
                and len(self._operator_groups(owner)) == 2
            ):
                slots[16 + i] = "draft:" + symbol
        return slots

    def _patch_one(self, stack, symbol, slot):
        owner, key = resolve_symbol(symbol)
        raw = vars(owner)[key]
        descriptor = type(raw) if isinstance(raw, (staticmethod, classmethod)) else None
        fn = raw.__func__ if descriptor else raw
        groups = []
        if isinstance(owner, type) and not descriptor:
            groups = self._operator_groups(owner)
            if not groups:
                raise ConsistencyError("missing live operator")
        instances = [row for group in groups for row in group]
        if not callable(fn) and not hasattr(fn, "__getitem__"):
            raise ConsistencyError("non-callable target")

        input_norm = key == "forward_oot" and getattr(owner, "__name__", "") in (
            "AscendRMSNorm", "AscendGemmaRMSNorm"
        )

        if input_norm:
            import inspect
            sig=inspect.signature(fn)
            params=list(sig.parameters)
            residual_arg=sig.parameters.get("residual")
            if not params or params[0]!="self" or any(p.kind in (p.VAR_KEYWORD,p.VAR_POSITIONAL)
                                                     for p in sig.parameters.values()):
                raise ConsistencyError("ambiguous norm signature")
            fused=edited_fused_norm(getattr(getattr(self,"intent",None),"modules",()))
            if fused and residual_arg is None:
                raise ConsistencyError("missing fused norm residual")
            position=params.index("residual") if residual_arg else -1
            default=residual_arg.default if residual_arg else None
            compiling=getattr(getattr(sys.modules.get("torch"),"compiler",None),"is_compiling",lambda:False)

        def representative(group):
            if input_norm:
                return first_input_norm(group,int(fused))[1]
            return next(
                (m for p, m in group if p == "model.norm" or p.endswith(".model.norm")),
                group[0][1],
            )

        selected = representative(groups[0]) if groups else None
        draft = representative(groups[1]) if len(groups) == 2 else None
        if draft is not None and draft is selected:
            raise ConsistencyError("ambiguous shared draft operator")
        compiled = self.plan.requires_compiler_invalidation
        if compiled and self.clean:
            return
        mark_op = compiled_touch() if compiled else None

        def mark(index=slot):
            if mark_op is not None:
                mark_op(index)
            else:
                if not self.clean and index in ROUTES:
                    ROUTES[index].add_(1)
                if self.stats.capturing():
                    self.stats.capture_call_counts[symbol if index == slot else "draft:" + symbol] += 1

        def marked(*args, **kwargs):
            if input_norm:
                # Dynamo needs the marker before the norm. Eager failures must
                # never accrue execution credit, including binding failures.
                tracing=compiling()
                if tracing:
                    instance=args[0] if args else kwargs["self"]
                    residual=args[position] if 0<=position<len(args) else kwargs.get("residual",default)
                else:
                    bound=sig.bind(*args,**kwargs)
                    bound.apply_defaults()
                    instance=bound.arguments["self"]
                    residual=bound.arguments.get("residual")
                    out=fn(*args,**kwargs)
                if (residual is not None)==fused:
                    if instance is selected:
                        mark()
                    elif draft is not None and instance is draft:
                        mark(16+slot)
                return fn(*args,**kwargs) if tracing else out
            out = fn(*args, **kwargs)
            if selected is None or args[0] is selected:
                mark()
            elif draft is not None and args[0] is draft:
                mark(16 + slot)
            return out

        wrapper = marked
        if type(fn).__name__ in ("JITFunction", "Autotuner", "Heuristics"):
            wrapper = KernelLaunch(fn, mark, compiled)
        stack.patch(owner, key, descriptor(wrapper) if descriptor else wrapper)
        for mod, alias, _ in (getattr(self.binder, "previous", None) or ([],))[0]:
            if isinstance(mod, ModuleType) and vars(mod).get(alias) is fn:
                stack.patch(mod, alias, wrapper)
        for _, inst in instances:
            if getattr(getattr(inst, "_forward_method", None), "__func__", None) is fn:
                stack.patch(inst, "_forward_method", MethodType(wrapper, inst))

    def _binding_code(self, symbols, slots):
        codes = []
        for symbol in symbols:
            owner, key = resolve_symbol(symbol)
            fn = vars(owner).get(key)
            code = callable_code(fn)
            codes.append((symbol, Semantic()(code if code else fn)))
        return digest([slot_digest(slots), codes])

    def fingerprint(self):
        return digest([self._binding_code(self.plan.affected_symbols, self.slots), [m.ref.sha256 for m in self.native_meta]])

    def _bank_code(self, bank, slots):
        return digest([bank.candidate_key, self._binding_code(bank.binding_symbols, slots)])

    def _runtime_values(self, snapshot):
        keys = self.runtime_expected
        if isinstance(snapshot, dict):
            return {k: snapshot[k] for k in keys if k in snapshot}
        if len(keys) == 1 and snapshot is not None:
            return {next(iter(keys)): snapshot}
        return {}

    def binding_instances(self):
        spec = getattr(self.runner, "speculator", None)
        draft = getattr(spec, "model", None)
        return (
            *self.model.modules(),
            *getattr(draft, "modules", lambda: ())(),
            self.raw_worker,
            self.runner,
            getattr(self.runner, "cudagraph_manager", None),
            spec,
        )

    def _paired_graph(self):
        return self.plan.recapture_decode_graph and (
            self.supports_compiled_snapshots
            or (
                self.plan.requires_compiler_invalidation
                and isinstance(self.hook, NativeCompilerCacheHook)
            )
        )

    def stage(self):
        self._hook_baseline = self._hook_state()
        self._saved_epoch = getattr(self.hook, "epoch", 0)
        self.base_times = (0., 0.)
        self.clean = False
        self._deferred = None
        self.binding_digest = ""
        self.saved_sampler = self.runner.sampler
        self.saved_slots = self.slots
        self.recompiled = False
        self.runtime_before = None
        self.snapshot_restore = False
        if self._paired_graph():
            self.snapshots.reserve(self.target)
            if self.plan.rollback and self.target == self.banks.baseline and self.strategy != "reuse":
                raise CompilerInvalidationError("resident Base missing")
            if self.strategy == "reuse" and not self.banks.committed_banks[self.target].compiler_snapshot:
                raise CompilerInvalidationError("missing committed compiler snapshot")
        if self.intent.launch_updates or self.intent.env_updates:
            if self.runtime is None:
                self.runtime = VllmRuntimeController(self.raw_worker, defer_dispatch=True)
            runtime = self.runtime
            if not runtime or self.intent.env_updates or self.plan.effective_tier not in (1, 3):
                raise ConsistencyError("unsupported live runtime change")
            self.runtime_before = copy.deepcopy(runtime.snapshot())
            self.runtime_expected = (
                self.runtime_history.get(self.logical.version)
                if self.plan.rollback
                else self.intent.launch_updates
            )
            if self.runtime_expected is None:
                raise ConsistencyError("missing committed runtime snapshot")
            if isinstance(runtime, VllmRuntimeController) and not self.plan.rollback:
                self.runtime_expected = runtime.effective_updates(self.runtime_expected)
            prior = self._runtime_values(self.runtime_before)
            if (
                prior.keys() != self.runtime_expected.keys()
                or not self.intent.launch_updates.keys() <= prior.keys()
            ):
                raise ConsistencyError("incomplete runtime snapshot")
            if not strict_rpc_ok(runtime.validate(self.runtime_expected, self.manifest["kind"])):
                raise ConsistencyError("runtime exceeds boot envelope")
        if any(
            k not in {"policy", *(f"attention@{n}" for n in self.caps.captured_buckets)}
            for k in self.intent.slots
        ):
            raise ConsistencyError("unregistered slot")
        if self.prefix_cache and not (
            self.engine_flush
            or callable(getattr(self.raw_worker, "flush_cache", None))
            or (
                not isinstance(self.runtime, VllmRuntimeController)
                and callable(getattr(self.runtime, "flush_cache", None))
            )
        ):
            raise ConsistencyError(
                "prefix cache requires confirmed EngineCore flush", server_untouched=True
            )
        if self.plan.recapture_clean_graph and self.baseline_mode != "adopt_stock":
            raise ConsistencyError("clean graphs cannot be externally marked", server_untouched=True)
        checks = [] if self.plan.requires_compiler_invalidation else None

        def prepare_bindings(staged):
            if checks:
                # Saving old methods in the undo journal would itself perturb getrefcount.
                self._deferred = (checks, staged)
            else:
                self.binder.prepare(self._active_tx_id, staged)

        if self.native_meta and not self.plan.rollback:
            for meta in self.native_meta:
                native_locations(self, meta, deferred_checks=checks)
        self.next_slots = self.slots.copy()
        if self.manifest["kind"] == "rollback":
            self.next_slots = self._parent_slots()
        else:
            self.next_slots.update({k: build_slot(source) for k, source in self.intent.slots.items()})
        if (
            self.plan.rollback
            and (self.intent.modules or self.intent.parent_native_artifacts)
            and self.intent.base_version not in self.binder.journals
        ):
            raise ConsistencyError(
                "missing binding journal", needs_cold_restart=True, server_untouched=True
            )
        if self.plan.rollback and self.intent.base_version in self.binder.journals:
            staged = [
                self.binder.inverse(
                    self.intent.base_version,
                    None if self.plan.recapture_decode_graph else self.stats,
                    deferred_checks=checks,
                )
            ]
            prepare_bindings(staged)
            return
        staged = stage_modules(self.intent.modules, instances=self.binding_instances(),
            deferred_checks=checks, rebind_module_aliases=True,
            deletions=self.plan.deleted_members if self.plan.rollback else (),
            counters=None if self.plan.recapture_decode_graph else self.stats)
        if isinstance(self.hook, NativeCompilerCacheHook) and self.plan.requires_compiler_invalidation:
            self.binding_digest = binding_digest(staged)
        prepare_bindings(staged)

    def _parent_slots(self):
        return {k: build_slot(v) for k, v in self.manifest["restore"].get("slots", {}).items()}

    def _activate_bindings(self):
        if getattr(self, "_deferred", None) is not None:
            checks, staged = self._deferred
            for recheck in checks:
                if self.strategy == "reuse":
                    # Resident snapshots and Dynamo retain the previous function.
                    # Verify the complete alias and bound-method inventory without reset.
                    recheck(inventory_only=True)
                else:
                    recheck()
            self.binder.prepare(self._active_tx_id, staged)
            self._deferred = None
        if getattr(self, "native_meta", ()) and not self.plan.rollback:
            items = [native_binding(self, m) for m in self.native_meta]
            occupied = {(id(o), k) for o, k, _ in self.binder.previous[0]}
            for item in items:
                for o, k, _ in item.changes:
                    if (id(o), k) in occupied:
                        raise ConsistencyError("conflicting native binding")
                    occupied.add((id(o), k))
            self.binder.staged.extend(items)
            for item in items:
                self.binder.previous[0].extend((o, k, vars(o)[k]) for o, k, _ in item.changes)
                self.binder.previous[1].extend(item.instances)
                self.binder.previous[2].extend((inst, inst._forward_method) for inst, _ in item.instances)
        self.binder.activate(self._active_tx_id)

    def _compiler_identity(self):
        modules = [
            Semantic()(compile(m.new_source, "<candidate>", "exec", dont_inherit=True))
            for m in self.intent.modules
        ]
        slots = {
            k: Semantic()(compile(v, "<slot>", "exec", dont_inherit=True))
            for k, v in self.manifest["slots"].items()
        }
        return digest(
            [
                modules,
                self.binding_digest,
                slots,
                [m.ref.sha256 for m in self.native_meta],
                self.plan.executable_targets,
            ]
        )

    def _compiler_base(self):
        hook = self.hook
        hook.capacity = self.banks.max_banks
        hook.cache_context = [configuration(self), self.plan.executable_targets]
        hook.rank_key = (self.identity.rank, self.identity.tp_rank, self.identity.dp_rank)
        current = self.bank.compiler_snapshot
        if current is not None:
            _, modules = self.snapshots.validate(self, self.bank, self._bank_code(self.bank, self.slots))
            if executable(state(modules)) != current.artifact_sha256:
                raise ConsistencyError("serving compiler state drift")
        if current is None or (
            self.plan.requires_compiler_invalidation and not comparable(current.regions, current.regions)
        ):
            before = hook.fingerprint_regions()
            if (
                self.plan.requires_compiler_invalidation
                and isinstance(hook.observe, ScopedVllmBackendObserver)
                and not comparable(before, before)
            ):
                if self.sealed:
                    raise ConsistencyError("shadow requires prior Base FX calibration")
                # Sample only under the transaction fence, with the original bindings.
                hook.invalidate_regions([digest(before)], (), clean=True)
                try:
                    before = hook.fingerprint_regions()
                    matches = hook.observe.matches.copy()
                    self.base_times = (hook.invalidate_ms, hook.recompile_ms)
                    if not comparable(before, before):
                        raise CompiledOpBypassError("missing Base FX reference")
                finally:
                    hook.restore()
                hook.observe.restore(before.copy(), matches)
            if current is None:
                self.bank.binding_symbols = self.plan.affected_symbols
            self.snapshots.save(
                self,
                self.bank,
                self._bank_code(self.bank, self.slots),
                current.parent_version if current else "",
                before,
            )

    def build(self):
        if isinstance(self, VllmWorker) and self._paired_graph():
            self._compiler_base()
            if self.strategy == "reuse":
                bank = self.banks.committed_banks[self.target]
                if not self.plan.rollback and bank.candidate_key != self._compiler_identity():
                    raise ConsistencyError("compiler binding mismatch")
                if self.plan.requires_compiler_invalidation:
                    self._activate_bindings()
                code = self._bank_code(bank, self.next_slots)
                snap, _ = self.snapshots.validate(self, bank, code)
                if not self.plan.requires_compiler_invalidation:
                    # Opaque/L3 edits share the already active executable.
                    if snap.artifact_sha256 != self.bank.compiler_snapshot.artifact_sha256:
                        raise ConsistencyError("graph-only reuse changed compiler state")
                else:
                    self.snapshot_restore = True
                    self.compiler = self.snapshots.restore(self, bank, code)
                    if self.runtime_before is not None and not strict_rpc_ok(
                        self.runtime.reconfigure(self.runtime_expected, self.manifest["kind"])
                    ):
                        raise ConsistencyError("runtime update failed")
                    return
        if getattr(self, "_deferred", None) is None:
            VllmWorker._activate_bindings(self)
        if self.runtime_before is not None:
            if not strict_rpc_ok(self.runtime.reconfigure(self.runtime_expected, self.manifest["kind"])):
                raise ConsistencyError("runtime update failed")
        VllmWorker.materialize_graph(self)

    def materialize_graph(self):
        with HookStack() as stack:

            def after_reset():
                if getattr(self, "_deferred", None) is not None:
                    self._activate_bindings()
                if (
                    isinstance(self, VllmWorker)
                    and self.buckets
                    and self.plan.affected_symbols
                    and not self.clean
                ):
                    if self._paired_graph():
                        self._capture_code = self._binding_code(self.plan.affected_symbols, self.next_slots)
                    self.patch_target(stack, self.buckets)

            if isinstance(self, VllmWorker) and self._paired_graph() and not self.clean:
                # Compute after binding and before capture-only marker wrappers.
                self._capture_code = None
            if self.plan.requires_compiler_invalidation:
                before = (
                    self.hook.fingerprint_regions()
                    if not getattr(self, "clean", False)
                    else self.before_regions
                )
                self.before_regions = before
                self.recompiled = True
                self.hook.invalidate_regions(
                    [self._compiler_identity()]
                    if isinstance(self, VllmWorker) and isinstance(self.hook, NativeCompilerCacheHook)
                    else [self.target, *[m.new_source for m in self.intent.modules]],
                    self.plan.affected_symbols,
                    **(
                        {
                            "clean": getattr(self, "clean", False),
                            "after_reset": after_reset,
                            "sealed": self.sealed[int(self.clean)]
                            if getattr(self, "sealed", ())
                            else None,
                        }
                        if isinstance(self.hook, NativeCompilerCacheHook)
                        else ({"after_reset": after_reset} if isinstance(self, VllmWorker) else {})
                    ),
                )
                if isinstance(self, VllmWorker) and not self.clean and isinstance(self.hook, NativeCompilerCacheHook):
                    self.hook.invalidate_ms += self.base_times[0]
                    self.hook.recompile_ms += self.base_times[1]
                if getattr(self, "_deferred", None) is not None:
                    raise ConsistencyError("compiler skipped post-reset reference checks")
            if self.buckets:
                self.capture_profile_ms = {}
                self.banks.begin(self._active_tx_id, self.target, replace_prewarm=getattr(self,"replace_prewarm",False))
                self._capture(
                    self._active_tx_id,
                    self.target,
                    self.buckets,
                    self.next_slots,
                    self.bank.manager,
                    self.bank.params,
                )
            if self.plan.requires_compiler_invalidation:
                if hasattr(self.hook, "assert_no_aot_bypass"):
                    self.hook.assert_no_aot_bypass()
                ok, self.compiler = self.hook.verify_recompiled(before)
                from ..core.witness import valid_aot

                if (
                    not valid_aot(self.compiler)
                    if hasattr(self.compiler, "compiler_source")
                    else self.compiler.aot_artifacts_loaded_delta != 0
                ):
                    raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                if not ok:
                    raise CompiledOpBypassError("invalid recompile")
                if (
                    any("AscendRMSNorm" in name for name in self.plan.affected_symbols)
                    and "w8a8" in str(self.cfg.model_config.model).lower()
                ):
                    validate_w8a8_fusions(self.compiler.fx_fusion_pass_matches)

            if self.buckets:
                bank = self.banks.staged_banks[self._active_tx_id]
                bank.captured_digest = slot_digest(self.next_slots)
                if isinstance(self, VllmWorker) and self._paired_graph():
                    bank.binding_symbols = self.plan.affected_symbols
                    bank.candidate_key = self._compiler_identity()
                    code = digest([bank.candidate_key, self._capture_code]) if self._capture_code else self._bank_code(bank, self.next_slots)
                    if not self.plan.requires_compiler_invalidation:
                        self.snapshots.save(
                            self, bank, code, self.intent.base_version
                        )
                        if (
                            bank.compiler_snapshot.artifact_sha256
                            != self.bank.compiler_snapshot.artifact_sha256
                        ):
                            raise ConsistencyError("graph-only capture changed compiler state")
                        return
                    if isinstance(self.hook.observe, ScopedVllmBackendObserver):
                        required = (
                            set()
                            if self.clean
                            else {
                                i
                                for i, t in enumerate(self.plan.executable_targets)
                                if t not in {m.ref.target_symbol for m in self.native_meta}
                            }
                        )
                        if not self.clean:
                            required.update(self._draft_slots(self.plan.executable_targets))
                        verify_slots(self.compiler.marker_slots, required)
                    self.snapshots.save(self, bank, code, self.intent.base_version)
                    self.compiler = replace(
                        self.compiler, executable_sha256=bank.compiler_snapshot.artifact_sha256
                    )

    def recapture_clean(self):
        self.strip()
        self.drain()
        self.bank = self.old[2]
        self._select()
        if self.recompiled:
            self.hook.restore()
        self.banks.abort(self._active_tx_id)
        self.clean = True
        self.materialize_graph()
        self.bank = self.banks.select(self._active_tx_id, self.target)
        self.install()
        self.flush()

    def observe_policy(self):
        self.verify_stack.patch(self.runner, "sampler", _Sampler(self, self.runner.sampler))

    def install(self):
        self.slots = self.next_slots
        if "policy" in self.plan.affected_slots:
            self.runner.sampler = (
                _Policy(self.slots["policy"], self.native_sampler)
                if "policy" in self.slots
                else self.native_sampler
            )
        if self.plan.recapture_decode_graph:
            self._select()
            self.verify_stack = observe(self)
        if "policy" in self.plan.affected_slots:
            if self.verify_stack is None:
                self.verify_stack = HookStack()
            self.observe_policy()
        if self.plan.recapture_decode_graph and self.bank.captured_digest != slot_digest(self.slots):
            raise ConsistencyError("graph/code digest mismatch")

    def restore(self):
        if self.runtime_before is not None and not strict_rpc_ok(
            self.runtime.restore(self.runtime_before)
        ):
            raise RecoveryRequired("runtime restoration failed")
        self.slots = self.saved_slots
        if self.snapshot_restore:
            self.snapshots.restore(self, self.bank, self._bank_code(self.bank, self.slots))
        if self.recompiled:
            self.hook.restore()
        if isinstance(self.hook, NativeCompilerCacheHook):
            self.hook.epoch = self._saved_epoch
        self.runner.sampler = self.saved_sampler
        if self.plan.recapture_decode_graph:
            self._select()

    def flush(self):
        # EngineCore owns cache invalidation for the HTTP transport.
        self.banks.device.synchronize()
        if (
            getattr(self, "runtime", None) is not None
            and not (self.engine_flush and isinstance(self.runtime, VllmRuntimeController))
            and not strict_rpc_ok(self.runtime.flush_cache())
        ):
            raise ConsistencyError("prefix/recurrent/draft cache flush failed")

    def finish(self, commit):
        if getattr(self, "_deferred", None) is not None:
            self.binder.rollback_of = None
        self._deferred = None
        self.saved_slots = self.next_slots = None
        if commit and isinstance(self.hook, NativeCompilerCacheHook):
            if self.recompiled:
                self.hook.commit(self.target, self.intent.base_version if self.plan.rollback else None)
            if self.target == "Base":
                self.hook._versions.clear()
                self.hook.restore_boot_policy()
            elif isinstance(self, VllmWorker) and (self.recompiled or self.snapshot_restore):
                self.hook._versions = [k for k, b in self.banks.committed_banks.items()
                    if k != self.banks.baseline and b.compiler_snapshot and b.state.value != "prewarmed"]
                if self.snapshot_restore:
                    self.hook._disabled_aot.update(self.hook._boot_aot_allow)
        if commit and self.runtime_before is not None:
            if self.plan.rollback:
                self.runtime_history.pop(self.intent.base_version)
            else:
                self.runtime_history[self.target] = self._runtime_values(self.runtime_before)
        self.saved_sampler = None
        self.snapshot_restore = False
        if isinstance(self.hook, NativeCompilerCacheHook) and isinstance(
            self.hook.observe, ScopedVllmBackendObserver
        ):
            self.hook.observe.nodes = {}
        if getattr(self, "compiler", None) and getattr(self.compiler, "region_nodes", None):
            self.compiler = replace(self.compiler, region_nodes={})


def from_wire(data, cls):
    """Use local schema types only, never a remote type tag."""
    origin = get_origin(cls)
    if data is None:
        if is_dataclass(cls):
            raise TypeError(f"missing {cls.__name__} payload")
        return None
    if origin in (UnionType, Union):
        return from_wire(data, get_args(cls)[0])
    if origin in (tuple, frozenset):
        return origin(from_wire(v, get_args(cls)[0]) for v in data)
    if is_dataclass(cls) and not isinstance(data, cls):
        if not isinstance(data, dict):
            raise TypeError(f"invalid {cls.__name__} payload")
        schema = get_type_hints(cls)
        return cls(**{k: from_wire(v, schema[k]) for k, v in data.items()})
    if isinstance(cls, type) and issubclass(cls, Enum):
        return cls(data)
    return data


def _unpack_row(data, cls):
    return from_wire(data, cls)


def _unpack_plan(data):
    return from_wire(data, PlanResult)


class HybridRsiVllmExtension(SleepExtension):
    """vLLM worker_extension_cls mixin. No CUDA/NPU initialization on import."""

    def check_cleanliness(self):
        worker = getattr(self, "_hybridrsi", None)
        flags = dict.fromkeys(
            (
                "run_fullgraph_native",
                "self_attn_native",
                "gc_utils_restored",
                "vllm_envs_restored",
            ),
            True,
        )
        trial = getattr(getattr(worker, "fence", None), "trial", None)
        flags.update(trial_cleanliness(worker) if trial else compiler_cleanliness(worker))
        if worker:
            if not trial and all(flags.values()):
                worker.assert_post_tx_clean()
            worker._check_serving_graphs()
            baseline = getattr(worker, "_hook_baseline", None)
            if baseline:
                flags.update({key: value == baseline[key] for key, value in worker._hook_state().items()})
        clean = all(flags.values())
        return {
            "ok": clean,
            "clean": clean,
            "all_restored": clean,
            **flags,
            "installed": worker is not None,
            "rank": getattr(self, "rank", None),
        }

    def rss_anatomy(self):
        return dict(rss_anatomy(), rank=getattr(self, "rank", None))

    def hybridrsi_control(self, op, *args, **kwargs):
        if op in ("check_cleanliness", "rss_anatomy"):
            return getattr(self, op)()
        assigned_devices()
        import torch

        with torch.inference_mode():
            if op == "install":
                if hasattr(self, "_hybridrsi"):
                    raise ConsistencyError("already installed")
                self._hybridrsi = VllmWorker(
                    self, compiler=getattr(self, "hybridrsi_compiler", None), **kwargs
                )
                return True
            worker = self._hybridrsi
            if op == "excluded_probe":
                return worker.set_excluded_probe(*args)
            if op == "reclaim":
                return worker.reclaim()
            if op == "observe_open":
                worker.drain()
                worker.attach_baseline_if_needed()
                if worker.verify_stack:
                    raise ConsistencyError("overlapping observation")
                worker.verify_stack = observe(worker)
                return True
            if op == "observe_close":
                worker.strip()
                return True
            if op == "background":
                from .shadow_compiler import background

                return background(worker, *args)
            if op == "strip_trial":
                if worker._active_tx_id == args[0]:
                    worker.strip()
                return True
            if op == "discard_shadow":
                if worker.shadow and worker.shadow[0].tx_id == args[0]:
                    worker.shadow = None
                return True
            if op == "snapshot":
                row, dispatch, artifacts = worker.evidence_snapshot(**kwargs)
                return to_wire((row, dispatch, artifacts))
            if op == "inject_once":
                if os.getenv(
                    "VAHS_ALLOW_FAULT_INJECT", os.getenv("HYBRIDRSI_ALLOW_FAULT_INJECT")
                ) != "1" or args[0] not in (
                    "prepare",
                    "activate",
                ):
                    raise ValueError("fault injection disabled")
                if args[1] == worker.identity.rank:
                    worker.fault = args[0]
                return True
            if op == "freeze_stats":
                worker.stats.freeze_stats()
                return True
            env, *params = args
            if isinstance(env, dict):
                env = from_wire(env, TxEnvelope)
            if op in ("prepare", "materialize", "shadow_prepare"):
                params[-1] = _unpack_plan(params[-1])
            result = worker.command(env, op, *params, **kwargs)
            return to_wire(result)

    hotswap_control = orsi_control = rsi_graph = hybridrsi_control

    def hsb_memory(self):
        return hsb_memory()


VllmAscendWorkerExtension = V2HotSwapWorkerExtension = HybridRsiVllmExtension


class VllmAscendHotSwapAdapter(SerialAdapter):
    fuse_witness = True

    def __init__(
        self,
        llm,
        ranks,
        *,
        generate,
        probes=(),
        route="hybridrsi_control",
        max_banks=2,
        preserve_boot_freeze: bool = True,
    ):
        if type(max_banks) is not int or max_banks not in (2, 3):
            raise ValueError("max_banks must be 2 or 3")
        self.max_banks = max_banks
        self.preserve_boot_freeze = preserve_boot_freeze
        self.llm, self._ranks, self.generate, self.route = llm, frozenset(ranks), generate, route
        self.probes = probes
        self.last = {}
        self.paused = False
        import threading

        self.admission = threading.Lock()

    def _collect(self, method, *args, **kwargs):
        try:
            timeout = (
                180 if method == self.route and args and args[0] in ("install", "materialize") else 60
            )
            rows = self.llm.collective_rpc(
                method, args=tuple(to_wire(args)), kwargs=to_wire(kwargs), timeout=timeout
            )
        except Exception as exc:
            raise RecoveryRequired("uncertain collective delivery") from exc
        if not isinstance(rows, (list, tuple)) or len(rows) != len(self.ranks):
            raise RecoveryRequired("incomplete collective")
        return rows

    def hotswap_control(self, op, *args, **kwargs):
        return self._collect(self.route, op, *args, **kwargs)

    hybridrsi_control = hotswap_control

    def check_cleanliness(self):
        return self.hotswap_control("check_cleanliness")

    def rss_anatomy(self):
        return self.hotswap_control("rss_anatomy")

    def utility(self, method, *args, **kwargs):
        self._acks(self._collect(method, *args, **kwargs))

    def flush_cache(self):
        self.utility("orsi_flush_cache")

    def _sleep_transition(self, op, expected, **kw):
        native = getattr(self.llm, op, None)
        rows = [native(**kw)] if callable(native) else self._collect(op, **kw)
        if any(r is not None and not strict_rpc_ok(r) for r in rows):
            raise RecoveryRequired("sleep/wake failed")
        engine = getattr(self.llm, "llm_engine", None)
        readback = next(
            (
                fn
                for owner in (self.llm, engine, getattr(engine, "engine_core", None))
                if callable(fn := getattr(owner, "is_sleeping", None))
            ),
            None,
        )
        states = [readback()] if readback is not None else self._collect("is_sleeping")
        if any(state is not expected for state in states):
            raise RecoveryRequired("sleep state mismatch")

    def sleep(self, **kw):
        with self.admission:
            self.utility("vahs_sleep_preflight", kw.get("level", 1))
            self.paused = True
            self.utility("vahs_suspend")
            self._sleep_transition("sleep", True, **kw)

    def wake_up(self, **kw):
        with self.admission:
            bypass = allow_nz2()
            try:
                if bypass:
                    self.utility("vahs_wake_begin")
                self._sleep_transition("wake_up", False, **kw)
            finally:
                if bypass:
                    self.utility("vahs_wake_end")
            self.utility("vahs_wake_verify")
            self.paused = False

    def freeze_stats(self):
        self.utility(self.route, "freeze_stats")

    def install(self, **kw):
        if len(assigned_devices()) != len(self.ranks):
            raise ValueError("one assigned card per rank required")
        kw.setdefault("max_banks", self.max_banks)
        kw.setdefault("preserve_boot_freeze", self.preserve_boot_freeze)
        self.utility(self.route, "install", **kw)

    def inject_once(self, op, rank):
        if (
            os.getenv("VAHS_ALLOW_FAULT_INJECT", os.getenv("HYBRIDRSI_ALLOW_FAULT_INJECT")) != "1"
            or op not in ("prepare", "activate")
            or rank not in self.ranks
        ):
            raise ValueError("invalid or disabled injection")
        self.utility(self.route, "inject_once", op, rank)

    def rpc(self, envelope, op, *args, **kwargs):
        if op == "pause":
            with self.admission:
                self.paused = True
        if op == "active":
            kwargs["flush_after"] = True
        rows = self._collect(self.route, op, envelope, *args, **kwargs)
        if op not in ("pause", "resume"):
            cls = (
                RankWitness
                if op in ("arm", "post_apply", "active", "restored", "restart")
                else RankReceipt
            )
            try:
                rows = [_unpack_row(r, cls) for r in rows]
            except (TypeError, KeyError, ValueError) as exc:
                raise RecoveryRequired("malformed worker reply") from exc
        if op in ("pause", "resume"):
            self._acks(rows)
            self.paused = op == "pause"
        if op in ("trial_open", "trial_start", "trial_stop"):
            self.paused = False
        self.last[op] = rows
        return rows

    async def discard_shadow(self, tx_id):
        self.utility(self.route, "discard_shadow", tx_id)

    def snapshots(self, *, include_memory=False):
        return [
            (_unpack_row(r, RankWitness), dispatch, version)
            for r, dispatch, version in self._collect(
                self.route, "snapshot", include_memory=include_memory
            )
        ]

    def memory(self):
        return self._collect("hsb_memory")

    def infer(self, request):
        with self.admission:
            if self.paused:
                raise RecoveryRequired("admission fenced")
            return self.generate(request)

    def probe(self, stage, probes, *, record_dispatch=False):
        self.last["dispatch_" + stage] = []
        probes = tuple(probes or self.probes)
        record_dispatch = stage == "active" and (
            record_dispatch or any(p.get("record_dispatch") for p in probes)
        )
        if record_dispatch:
            before = {r.rank: r.post_apply_witness for r in self.last["activate"]}
            if any(row is None for row in before.values()):
                before = {row.rank: row for row, _, _ in self.snapshots()}
        samples = []
        initial = spec_totals(speculation(self.llm, probes))
        for p in probes:
            start = monotonic_ns()
            outputs = ()
            excluded = stage == "active" and p.get("excluded_descriptor")
            if excluded:
                tx_id = self.last["activate"][0].tx_id
                self.utility(self.route, "excluded_probe", tx_id, excluded_window(p))
            try:
                if "expected_top20" in p:
                    outputs = self.generate(dict(p["request"], logprobs=20))
                    tokens = [list(o.token_ids) for o in outputs]
                else:
                    tokens = self.generate(p["request"])
            finally:
                if excluded:
                    self.utility(self.route, "excluded_probe", tx_id, None)
            if record_dispatch:
                dispatch = {}
                for r, buckets, _ in self.snapshots():
                    count = r.graph_replays - before[r.rank].graph_replays
                    if 0 < count <= len(buckets):
                        dispatch[r.rank] = buckets[-count:]
                    before[r.rank] = r
                self.last["dispatch_" + stage].append((p["request"].get("batch", 1), dispatch))
            expected = p.get("expected_digest") or digest(p["expected"])
            if "first_token" in p:
                valid = len(tokens) == len(p["expected"]) and all(
                    len(t) == p["request"]["max_tokens"] and t[0] == p["first_token"] for t in tokens
                )
                expected = None if valid else expected
            else:
                valid = digest(tokens) == expected
            row = ProbeOutcome(
                p.get("id", "canary"),
                len(tokens),
                tuple(map(tuple, tokens)),
                digest(tokens),
                expected,
                valid,
                (monotonic_ns() - start) / 1e6,
                excluded_descriptor=p.get("excluded_descriptor", ""),
            )
            samples.append(numeric(row, p, outputs, strict=stage == "restored" or getattr(self, "strict_probe", False) or p.get("strict", False)))
        yield from with_spec(samples, initial, spec_totals(speculation(self.llm, probes)))


VllmAscendAdapter = VllmAscendHotSwapAdapter
