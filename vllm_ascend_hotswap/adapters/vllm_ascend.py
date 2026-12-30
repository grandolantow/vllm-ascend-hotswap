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

from .native import NativeArtifactVerifier, native_binding, resolve_symbol, native_locations
from .compiler import ScopedVllmBackendObserver
from .worker import SerialAdapter, Worker
from .runtime import SleepExtension, VllmRuntimeController, rss_anatomy, allow_nz2
from ..core.binding import build_slot, stage_module_patch
from ..core.graph_bank import graph_identity_map, reset_graph, reclaim_memory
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
from .hooks import HookStack, observe, assert_post_tx_clean, compiler_cleanliness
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


# One assigned device per worker. The compiled graph owns the tensor lifetime.
_TOUCH_BUFFERS = weakref.WeakValueDictionary()
_COMPILED_MARK_STATE = None


def _compiled_norm_witness(self, *args, **kwargs):
    fn, touch, _ = _COMPILED_MARK_STATE
    out = fn(self, *args, **kwargs)
    if isinstance(out, tuple):
        return (touch(out[0]), *out[1:])
    return touch(out)


def _compiled_owner_witness(*args, **kwargs):
    fn, touch, selected_id = _COMPILED_MARK_STATE
    out = fn(*args, **kwargs)
    if id(args[0]) != selected_id:
        return out
    if isinstance(out, tuple):
        return (touch(out[0]), *out[1:])
    return touch(out)


def _compiled_fn_witness(*args, **kwargs):
    fn, touch, _ = _COMPILED_MARK_STATE
    out = fn(*args, **kwargs)
    if isinstance(out, tuple):
        return (touch(out[0]), *out[1:])
    return touch(out)


def compiled_touch():
    import torch

    if not hasattr(torch.ops.vahs_witness, "touch"):

        @torch.library.custom_op("vahs_witness::touch", mutates_args=())
        def touch(x: torch.Tensor) -> torch.Tensor:
            _TOUCH_BUFFERS[("touch", x.device)].add_(1)
            return x.clone()

        @touch.register_fake
        def fake(x):
            return torch.empty_like(x)

        compiled_touch.op = touch
    return torch.ops.vahs_witness.touch.default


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
                self.runner, ScopedVllmBackendObserver(self.runner), ("AscendRMSNorm", "AscendSiluAndMul")
            )
        ops = tuple(compiler.ops) if compiler else ()
        caps = AdapterCapabilities(
            "vllm_ascend",
            "NONE" if eager else "FULL_DECODE_ONLY",
            mode,
            eager,
            sizes,
            not eager,
            supports_compiler_invalidation=compiler is not None,
            compiled_lowered_ops=ops,
            max_banks=max_banks,
            evict_on_rollback=evict_on_rollback,
            prefix_cache=self.prefix_cache,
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
        self.runtime = getattr(worker, "hybridrsi_runtime", None)
        self.stats.capturing = torch.npu.is_current_stream_capturing
        self.slots = {}
        self.capture_window = False
        self.native_sampler = self.runner.sampler
        self.attached = self.clean = False
        self.verify_stack = None
        self.bucket_replays = Counter()
        self.capture_hits = {}
        self.native_tag = None
        self.compiled_marker = None
        self._compiled_buffer = self._prior_buffer = self._deferred = None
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
        self.stats.freeze_stats()
        self.native_verifier.buffers.clear()

    def wrap(self, original):
        def forward(*args, **kw):
            out = original(*args, **kw)
            n = out.shape[0]
            if n not in self.caps.captured_buckets:
                return out
            if not self.capture_window:
                if _decode_only():
                    self.python_calls += 1
                return out
            if self.stats.capturing():
                self.stats.capture_call_counts[f"attention@{n}"] += 1
            fn = self.capturing_slots.get(f"attention@{n}")
            if fn:
                return fn(out, _SilentMarker() if self.clean else self.bucket_markers[n])
            if not self.clean and not self.target_marker:
                self.bucket_markers[n].add_(1)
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
        if not self.bank:
            row = replace(
                row,
                graph_map=self.boot_map,
                bank_states={"Base": "active"} if self.boot_map else {},
                active_bank_count=int(bool(self.boot_map)),
            )
        row = replace(
            row,
            base_graph_map=self.boot_map,
            markerless=not self.bank or self.bank.artifact is None,
            code_fingerprint=self.fingerprint() if self._active_tx_id and self.activated else "",
            bucket_replays=dict(self.bucket_replays),
            capture_hits=dict(self.capture_hits),
        )
        if self.bank:
            counts = {}
            for desc, lease in self.bank.descriptors.items():
                n = getattr(desc, "num_tokens", desc)
                if lease.artifact is not None:
                    buf = lease.artifact[n]
                    counts[str(n)] = int(buf[0].item())
                    tag = getattr(self.bank, "native_tag", None)
                    if tag is not None and counts[str(n)] and int(buf[1].item()) % (1 << 64) != tag:
                        raise ConsistencyError("wrong device artifact")
            row = replace(row, bucket_markers=counts)
        if self._active_tx_id and self.activated:
            if self.plan.affected_symbols and self.plan.recapture_decode_graph and not row.markerless:
                hits = {
                    s: row.device_markers.get(self.bank.version, 0) for s in self.plan.affected_symbols
                }
                row = replace(row, device_markers={**row.device_markers, **hits})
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
        native = bool(getattr(self, "native_meta", ()))
        self.target_marker = bool(getattr(self, "plan", None) and self.plan.affected_symbols)
        width = 4 if native else 1
        self.bucket_markers = (
            {}
            if self.clean
            else dict.fromkeys(sizes, self.compiled_marker)
            if self.compiled_marker is not None
            else dict.fromkeys(sizes, torch.zeros(width, device="npu", dtype=torch.int64))
            if self.target_marker
            else {n: torch.zeros(width, device="npu", dtype=torch.int64) for n in sizes}
        )
        self.capture_window, self.capturing_slots = True, slots
        before = self.stats.capture_call_counts.copy()
        aux = []
        try:
            with HookStack() as stack:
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
                if native:
                    # One buffer is shared across the target's capture buckets.
                    if not self.clean:
                        buf = next(iter(self.bucket_markers.values()))
                        self.native_verifier.buffers[self.native_meta[0].ref.sha256] = buf
                        self.bucket_markers = dict.fromkeys(sizes, buf)
                elif self.target_marker and not self.plan.requires_compiler_invalidation:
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
            bank.native_tag = (
                int(str(self.native_meta[0].note["artifact_tag_u64"]), 0) if native else None
            )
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
            self.capture_window = False
            self.bucket_markers = self.capturing_slots = None
            self.native_verifier.buffers.clear()

    def _detach_buffer(self):
        if self._compiled_buffer is not None:
            key, marker = self._compiled_buffer
            if _TOUCH_BUFFERS.get(key) is not marker:
                raise RecoveryRequired("compiled witness buffer changed")
            del _TOUCH_BUFFERS[key]
            self._compiled_buffer = None

    def _restore_buffer(self):
        self._detach_buffer()
        if self._prior_buffer is not None:
            key, marker = self._prior_buffer
            _TOUCH_BUFFERS[key] = marker
            self._compiled_buffer = self._prior_buffer

    def patch_target(self, stack, sizes):
        # No interpolation between norm and quant. Only one selected invocation
        # emits a side effect on an independent scalar.
        (symbol,) = self.plan.affected_symbols
        owner, key = resolve_symbol(symbol)
        fn = vars(owner)[key]
        if not self.clean:
            marker = next(iter(self.bucket_markers.values()))
            self.bucket_markers = dict.fromkeys(sizes, marker)
        instances = [
            (path, m)
            for path, m in self.model.named_modules()
            if isinstance(owner, type) and isinstance(m, owner)
        ]
        compiled = self.plan.requires_compiler_invalidation
        selected = next(
            (m for path, m in instances if path == "model.norm" or path.endswith(".model.norm")),
            instances[0][1] if instances else None,
        )
        if isinstance(owner, type) and selected is None:
            raise ConsistencyError("missing live operator")

        if compiled:
            if isinstance(owner, ModuleType) and not callable(fn):
                raise ConsistencyError("non-callable compiled target")
            if self.clean:
                return
            touch = compiled_touch()
            registry_key = ("touch", marker.device)
            if registry_key in _TOUCH_BUFFERS:
                raise ConsistencyError("occupied compiled witness device")
            _TOUCH_BUFFERS[registry_key] = marker
            self._compiled_buffer = (registry_key, marker)
            global _COMPILED_MARK_STATE
            prev_state = _COMPILED_MARK_STATE
            _COMPILED_MARK_STATE = (fn, touch, id(selected))
            stack.callback(lambda s=prev_state: globals().__setitem__("_COMPILED_MARK_STATE", s))
            if isinstance(owner, ModuleType):
                stack.patch(owner, key, _compiled_fn_witness)
                # activate() clears staged. previous retains the exact rebound locations.
                for mod, alias, _ in self.binder.previous[0]:
                    if isinstance(mod, ModuleType) and vars(mod).get(alias) is fn:
                        stack.patch(mod, alias, _compiled_fn_witness)
            elif getattr(getattr(selected, "_forward_method", None), "__func__", None) is fn:
                stack.patch(selected, "_forward_method", MethodType(_compiled_norm_witness, selected))
            else:
                stack.patch(owner, key, _compiled_owner_witness)
            return
        else:

            def marked(*args, **kwargs):
                if selected is None or args[0] is selected:
                    if not self.clean:
                        marker.add_(1)
                    if self.stats.capturing():
                        self.stats.capture_call_counts[symbol] += 1
                return fn(*args, **kwargs)

        stack.patch(owner, key, marked)
        for _, inst in instances:
            if getattr(getattr(inst, "_forward_method", None), "__func__", None) is fn:
                stack.patch(inst, "_forward_method", getattr(inst, key))

    def fingerprint(self):
        codes = []
        for symbol in self.plan.affected_symbols:
            owner, key = resolve_symbol(symbol)
            fn = vars(owner).get(key)
            code = getattr(getattr(fn, "__wrapped__", fn), "__code__", None)
            codes.append(hashlib.sha256(marshal.dumps(code)).hexdigest() if code else symbol)
        return digest([slot_digest(self.slots), codes, [m.ref.sha256 for m in self.native_meta]])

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

    def stage(self):
        self._hook_baseline = self._hook_state()
        self.clean = False
        self._prior_buffer = self._compiled_buffer
        self._deferred = None
        self.saved_sampler = self.runner.sampler
        self.saved_slots = self.slots
        self.recompiled = False
        self.runtime_before = None
        if (
            self.plan.rollback
            and self.plan.requires_compiler_invalidation
            and isinstance(self.hook, NativeCompilerCacheHook)
            and not self.hook.has_snapshot(self.intent.base_version)
        ):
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
        if self.plan.recapture_decode_graph and len(self.plan.affected_symbols) > 1:
            raise ConsistencyError(
                "one graph target per proof required", server_untouched=True, needs_cold_restart=True
            )
        checks = [] if self.plan.requires_compiler_invalidation else None

        def prepare_bindings(staged):
            if checks:
                # Saving old methods in the undo journal would itself perturb getrefcount.
                self._deferred = (checks, staged)
            else:
                self.binder.prepare(self._active_tx_id, staged)

        if self.native_meta and not self.plan.rollback:
            native_locations(self, self.native_meta[0], deferred_checks=checks)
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
        staged = [
            stage_module_patch(
                sys.modules[m.module_name],
                m,
                instances=self.binding_instances(),
                deferred_checks=checks,
                rebind_module_aliases=True,
                allowed_deletions=tuple(
                    k.removeprefix(m.module_name + ".")
                    for k in self.plan.deleted_members
                    if self.plan.rollback and k.startswith(m.module_name + ".")
                ),
                counters=None if self.plan.recapture_decode_graph else self.stats,
            )
            for m in self.intent.modules
        ]
        prepare_bindings(staged)

    def _parent_slots(self):
        return {k: build_slot(v) for k, v in self.manifest["restore"].get("slots", {}).items()}

    def _activate_bindings(self):
        if getattr(self, "_deferred", None) is not None:
            checks, staged = self._deferred
            for recheck in checks:
                recheck()
            self.binder.prepare(self._active_tx_id, staged)
            self._deferred = None
        if getattr(self, "native_meta", ()) and not self.plan.rollback:
            self.binder.staged = [native_binding(self, self.native_meta[0])]
            item = self.binder.staged[0]
            self.binder.previous = (
                [(o, k, vars(o)[k]) for o, k, _ in item.changes],
                item.instances,
                [(inst, inst._forward_method) for inst, _ in item.instances],
            )
        self.binder.activate(self._active_tx_id)

    def build(self):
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
                    and not self.native_meta
                    and not self.clean
                ):
                    import torch

                    self.compiled_marker = torch.zeros(1, device="npu", dtype=torch.int64)
                    stack.callback(setattr, self, "compiled_marker", None)
                    stack.callback(setattr, self, "bucket_markers", None)
                    self.bucket_markers = dict.fromkeys(self.buckets, self.compiled_marker)
                    self.patch_target(stack, self.buckets)

            if self.plan.requires_compiler_invalidation:
                before = (
                    self.hook.fingerprint_regions()
                    if not getattr(self, "clean", False)
                    else self.before_regions
                )
                self.before_regions = before
                if isinstance(self, VllmWorker):
                    self._detach_buffer()
                self.recompiled = True
                self.hook.invalidate_regions(
                    [self.target, *[m.new_source for m in self.intent.modules]],
                    self.plan.affected_symbols,
                    **(
                        {"clean": getattr(self, "clean", False), "after_reset": after_reset}
                        if isinstance(self.hook, NativeCompilerCacheHook)
                        else ({"after_reset": after_reset} if isinstance(self, VllmWorker) else {})
                    ),
                )
                if getattr(self, "_deferred", None) is not None:
                    raise ConsistencyError("compiler skipped post-reset reference checks")
            if self.buckets:
                self.capture_profile_ms = {}
                self.banks.begin(self._active_tx_id, self.target)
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
                if self.compiler.aot_artifacts_loaded_delta:
                    raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                if not ok:
                    raise ConsistencyError("invalid recompile")
                if (
                    any("AscendRMSNorm" in name for name in self.plan.affected_symbols)
                    and "w8a8" in str(self.cfg.model_config.model).lower()
                ):
                    validate_w8a8_fusions(self.compiler.fx_fusion_pass_matches)

            if self.buckets:
                self.banks.staged_banks[self._active_tx_id].captured_digest = slot_digest(self.next_slots)

    def recapture_clean(self):
        self.strip()
        self.drain()
        self.bank = self.old[2]
        self._select()
        if self.recompiled:
            self.hook.restore()
        self._detach_buffer()
        self.banks.abort(self._active_tx_id)
        self.clean = True
        self.materialize_graph()
        self.bank = self.banks.select(self._active_tx_id, self.target)
        self.install()
        self.flush()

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
            self.verify_stack.patch(self.runner, "sampler", _Sampler(self, self.runner.sampler))
        if self.plan.recapture_decode_graph and self.bank.captured_digest != slot_digest(self.slots):
            raise ConsistencyError("graph/code digest mismatch")

    def restore(self):
        if self.runtime_before is not None and not strict_rpc_ok(
            self.runtime.restore(self.runtime_before)
        ):
            raise RecoveryRequired("runtime restoration failed")
        if self.recompiled:
            self.hook.restore()
            self._restore_buffer()
        self.slots = self.saved_slots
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
        self._deferred = self._prior_buffer = None
        self.saved_slots = self.next_slots = None
        if commit and self.recompiled and isinstance(self.hook, NativeCompilerCacheHook):
            self.hook.commit(self.target, self.intent.base_version if self.plan.rollback else None)
        elif commit and self.target == "Base" and isinstance(self.hook, NativeCompilerCacheHook):
            # The final parent can be a non-compiled policy-only transaction.
            self.hook.restore_boot_policy()
        if commit and self.runtime_before is not None:
            if self.plan.rollback:
                self.runtime_history.pop(self.intent.base_version)
            else:
                self.runtime_history[self.target] = self._runtime_values(self.runtime_before)
        self.saved_sampler = None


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
        flags.update(compiler_cleanliness(worker))
        if worker:
            if all(flags.values()):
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
        if type(max_banks) is not int or max_banks < 2:
            raise ValueError("max_banks must be >= 2")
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
        for p in probes:
            start = monotonic_ns()
            tokens = self.generate(p["request"])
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
            yield ProbeOutcome(
                p.get("id", "canary"),
                len(tokens),
                tuple(map(tuple, tokens)),
                digest(tokens),
                expected,
                valid,
                (monotonic_ns() - start) / 1e6,
            )


VllmAscendAdapter = VllmAscendHotSwapAdapter
