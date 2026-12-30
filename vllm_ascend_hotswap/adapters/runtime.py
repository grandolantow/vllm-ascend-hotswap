from ..core.protocol import WeightTensorDescriptor
from ..core.types import ConsistencyError, RecoveryRequired
from copy import deepcopy
import ctypes
import hashlib
import os
from ..core.graph_bank import graph_identity_map


class TurboCaMemGenerationHook:
    """Stage a shadow generation only when every post-packed operator input matches."""

    def __init__(self, backend):
        self.backend = backend

    def stage_generation(self, manifest, weights):
        wanted = self.backend.describe_weights(manifest)
        indexed = {w.name: w for w in weights}
        alias = (
            bool(wanted)
            and (
                getattr(self.backend, "transport", None) != "ipc"
                or can_share_cross_process_ipc(weights)[0]
            )
            and len(indexed) == len(weights) == len(wanted)
            and set(indexed) == {w.name for w in wanted}
            and all(indexed[w.name].compatible(w) for w in wanted)
        )
        return self.backend.stage(
            manifest, shared_weights=indexed if alias else None, isolated_state=True
        )

    def activate_generation(self, generation):
        return self.backend.activate(generation)

    def retire_generation(self, generation):
        self.backend.synchronize()
        self.backend.retire(generation)


def allow_nz2():
    return os.getenv("VAHS_TURBO_ALLOW_NZ2", os.getenv("OPEN_RSI_TURBO_ALLOW_NZ2", "0")) == "1"


def preflight_l3_sleep_check(
    weight_nz_mode, formats=(), *, level=1, tags=None, enable_sleep_mode=True, rl_config_enabled=False
):
    if not enable_sleep_mode or type(level) is not int or level not in (1, 2):
        raise ConsistencyError("L3 sleep disabled or invalid level", server_untouched=True)
    if level == 1 and tags is not None and "weights" not in tags:
        return True
    formats = set(formats)
    if formats <= {2} and (weight_nz_mode == 0 or (level == 1 and rl_config_enabled is True)):
        return True
    if weight_nz_mode == 2 and not rl_config_enabled and allow_nz2() and formats <= {2, 29}:
        return True
    raise ConsistencyError("L3_SLEEP_REQUIRES_WEIGHT_NZ_MODE_0", server_untouched=True)


def can_share_cross_process_ipc(weights):
    if any(w.nz_format != 2 for w in weights):
        return False, "CANN_ERR00002_FRACTAL_NZ_IPC_UNSUPPORTED"
    return True, "ok"


def capture_weight_descriptors(model, weight_epoch=0):
    import torch
    import torch_npu
    from .quirks import sample_tensor_bytes as _sample_tensor_bytes

    if hasattr(torch, "npu") and callable(getattr(torch.npu, "synchronize", None)):
        try:
            if not callable(getattr(torch.npu, "is_available", None)) or torch.npu.is_available():
                torch.npu.synchronize()
        except Exception:
            pass
    for name, p in model.named_parameters():
        raw = p.detach()
        sample = hashlib.sha256(_sample_tensor_bytes(raw, torch)).hexdigest()
        yield WeightTensorDescriptor(
            name,
            tuple(p.shape),
            str(p.dtype),
            int(torch_npu.get_npu_format(raw)),
            p.storage_offset(),
            p.data_ptr(),
            p.untyped_storage().nbytes(),
            weight_epoch,
            tuple(p.stride()),
            sample,
            getattr(p, "quant_group", None),
            getattr(p, "scale_layout", None),
        )


def sleep_preflight(worker, level):
    from vllm_ascend.ascend_config import get_ascend_config
    import torch_npu

    model = worker.model_runner.get_model()
    cfg = get_ascend_config()
    mc = getattr(getattr(worker, "vllm_config", None), "model_config", None) or getattr(
        worker, "model_config", None
    )
    rl = getattr(getattr(cfg, "rl_config", None), "enabled", False)
    preflight_l3_sleep_check(
        cfg.weight_nz_mode,
        (torch_npu.get_npu_format(p) for p in model.parameters()),
        level=level,
        enable_sleep_mode=getattr(mc, "enable_sleep_mode", False),
        rl_config_enabled=rl,
    )
    worker._vahs_nz2 = cfg.weight_nz_mode == 2 and not rl and allow_nz2()
    worker._vahs_weights = tuple(capture_weight_descriptors(model))
    return True


def verify_wakeup(worker):
    if tuple(capture_weight_descriptors(worker.model_runner.get_model())) != worker._vahs_weights:
        raise RecoveryRequired("POST_WAKE_WEIGHT_CORRUPTION")
    del worker._vahs_weights
    return True


class SleepExtension:
    def vahs_sleep_preflight(self, level):
        if getattr(self, "_hybridrsi", None) and self._hybridrsi.logical.version != "Base":
            return {"ok": False, "error": "rollback to Base before sleep", "server_untouched": True}
        try:
            return sleep_preflight(self, level)
        except Exception as e:
            return {"ok": False, "error": str(e), "server_untouched": True}

    def vahs_suspend(self):
        worker = getattr(self, "_hybridrsi", None)
        if worker:
            worker.drain()
            if os.getenv("VAHS_TURBO_SLEEP_SHADOW", os.getenv("OPEN_RSI_TURBO_SLEEP_SHADOW")) == "1":
                import turbo_camem

                turbo_camem.sync_weight_epoch(worker.logical.weight_content_digest)
                turbo_camem.install_turbo_camem_shadow()
            worker.banks.suspend_all_for_sleep()
            worker.attached = False
            worker.bank = None
        return True

    def vahs_wake_begin(self):
        if getattr(self, "_vahs_nz2", False):
            from turbo_camem import scoped_nz2_wakeup_bypass

            if getattr(self, "_vahs_scope", None):
                raise RecoveryRequired("wake already in progress")
            scope = scoped_nz2_wakeup_bypass()
            scope.__enter__()
            self._vahs_scope = scope
        return True

    def vahs_wake_end(self):
        scope = getattr(self, "_vahs_scope", None)
        if scope:
            self._vahs_scope = None
            scope.__exit__(None, None, None)
        return True

    def vahs_wake_verify(self):
        verify_wakeup(self)
        worker = getattr(self, "_hybridrsi", None)
        runner = self.model_runner
        manager = getattr(runner, "cudagraph_manager", None)
        cfg = self.vllm_config
        if (
            manager is not None
            and not manager.graphs
            and not getattr(cfg.model_config, "enforce_eager", False)
            and getattr(getattr(manager, "cudagraph_mode", None), "name", None) != "NONE"
        ):
            from vllm.config import set_current_vllm_config
            from vllm.platforms import current_platform
            from vllm_ascend.compilation import acl_graph
            from .capture import _capture_pool, preserve_boot_freeze_gc, _pool_attributes, _capture_model
            import torch

            pool = current_platform.graph_pool_handle()
            manager.pool = pool
            manager._graphs_captured = False
            with (
                set_current_vllm_config(cfg),
                _capture_pool(current_platform, acl_graph, pool),
                preserve_boot_freeze_gc(torch.npu),
            ):
                acl_graph._graph_params = None
                acl_graph.set_graph_params(manager.capture_sizes)
                _capture_model(runner, torch, wake=True)
            if not manager.graphs or (
                worker and set(worker.caps.captured_buckets) != {d.num_tokens for d in manager.graphs}
            ):
                raise RecoveryRequired("incomplete wake capture")
            for owner, attr in _pool_attributes(current_platform, acl_graph):
                setattr(owner, attr, pool)
        if worker:
            worker.boot_map = graph_identity_map(manager.graphs.items()) if manager else {}
            worker.banks.resume_from_sleep()
        return True


class MallInfo(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_size_t)
        for n in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()
    ]


try:
    _mallinfo2 = ctypes.CDLL(None).mallinfo2
    _mallinfo2.restype = MallInfo
except (AttributeError, OSError):
    _mallinfo2 = None


def rss_anatomy():
    """Take a process-local Linux snapshot only on an explicit diagnostic RPC."""
    import gc
    from pathlib import Path

    proc = Path("/proc/self")

    def lines(name):
        try:
            return (proc / name).read_text().splitlines()
        except OSError:
            return []

    smaps = {}
    for line in (*lines("smaps_rollup"), *lines("status")):
        key, sep, rest = line.partition(":")
        if sep and rest.endswith(" kB") and rest.strip().split()[0].isdigit():
            smaps[key] = int(rest.split()[0])

    info = {}
    if _mallinfo2 is not None:
        data = _mallinfo2()
        info = {k: getattr(data, k) for k, _ in MallInfo._fields_}
    try:
        fds = len(list((proc / "fd").iterdir()))
    except OSError:
        fds = None
    return dict(
        ok=True,
        pid=os.getpid(),
        smaps_rollup=smaps,
        mallinfo2=info,
        maps_count=len(lines("maps")),
        fd_count=fds,
        gc_objects_count=len(gc.get_objects()),
    )


SCHEDULER_KEYS = ("max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens")


def _dispatch_size(desc):
    reqs = getattr(desc, "num_reqs", None)
    return desc.num_tokens if reqs is None else reqs


def _bucket_size(desc):
    # Legacy graph keys use zero for an unspecified request count.
    return _dispatch_size(desc) or desc.num_tokens


def _live_sizes(manager):
    for attr in ("_decode_descs", "_candidates", "_capture_descs"):
        groups = getattr(manager, attr, None)
        if groups:
            size = _dispatch_size if attr == "_decode_descs" else _bucket_size
            return sorted({size(d) for group in groups.values() for d in group})
    return list(getattr(manager, "capture_sizes", ()))


class VllmRuntimeController:
    """Worker-local dispatch and capacity bounds. EngineCore mirrors scheduler keys."""

    def __init__(self, worker, *, defer_dispatch=False):
        self.defer_dispatch = defer_dispatch
        self.worker = worker
        self.runner = worker.model_runner
        cfg = worker.vllm_config
        self.sc = getattr(cfg, "scheduler_config", getattr(worker, "scheduler_config", None))
        self.boot_limits = {k: getattr(self.sc, k, None) for k in SCHEDULER_KEYS}
        manager = getattr(self.runner, "cudagraph_manager", None)
        self.boot_sizes = _live_sizes(manager) or sorted(
            {d.num_tokens for d in getattr(manager, "graphs", {})}
        )
        self.active = list(self.boot_sizes)
        self.candidates = deepcopy(getattr(manager, "_candidates", None) or None)
        self.capture_descs = deepcopy(getattr(manager, "_capture_descs", None))
        self.token_to_reqs = {}
        for group in (self.capture_descs or {}).values():
            for d in group:
                self.token_to_reqs.setdefault(d.num_tokens, set()).add(_bucket_size(d))
        self.decode_descs = {}
        for key, table in (getattr(manager, "_decode_descs", None) or {}).items():
            unique = {_dispatch_size(d): d for d in table}
            self.decode_descs[key] = deepcopy([unique[n] for n in sorted(unique)])
        self.scheduler = getattr(worker, "scheduler", None)

    def snapshot(self):
        values = {k: getattr(self.sc, k) for k in SCHEDULER_KEYS if hasattr(self.sc, k)}
        values["cuda_graph_bs"] = _live_sizes(getattr(self.runner, "cudagraph_manager", None))
        return values

    def effective_updates(self, updates):
        updates = dict(updates)
        batched = updates.get("max_num_batched_tokens")
        scheduled = getattr(self.sc, "max_num_scheduled_tokens", None)
        if (
            "max_num_scheduled_tokens" not in updates
            and type(batched) is int
            and type(scheduled) is int
            and scheduled > batched
        ):
            updates["max_num_scheduled_tokens"] = batched
        sizes = updates.get("cuda_graph_bs")
        if (
            isinstance(sizes, (list, tuple))
            and all(type(n) is int for n in sizes)
            and not set(sizes).issubset(self.boot_sizes)
            and set(sizes) < self.token_to_reqs.keys()
            and all(len(self.token_to_reqs[n]) == 1 for n in sizes)
        ):
            requests = [next(iter(self.token_to_reqs[n])) for n in sizes]
            if set(requests).issubset(self.boot_sizes):
                updates["cuda_graph_bs"] = requests
        return updates

    def validate(self, updates, kind="apply"):
        if not updates or not updates.keys() <= {*SCHEDULER_KEYS, "cuda_graph_bs"}:
            return False
        updates = self.effective_updates(updates)
        for key, value in updates.items():
            if key == "cuda_graph_bs":
                if (
                    not isinstance(value, (list, tuple))
                    or not value
                    or any(type(b) is not int or b not in self.boot_sizes for b in value)
                    or len(set(value)) != len(value)
                ):
                    return False
            else:
                if (
                    kind == "rollback"
                    and key == "max_num_scheduled_tokens"
                    and value is None
                    and self.boot_limits[key] is None
                ):
                    continue
                ceiling = self.boot_limits[key]
                if key == "max_num_scheduled_tokens" and ceiling is None:
                    ceiling = self.boot_limits["max_num_batched_tokens"]
                if type(value) is not int or type(ceiling) is not int or not 0 < value <= ceiling:
                    return False
        values = self.snapshot() | updates
        limit = values.get("max_num_scheduled_tokens")
        return limit is None or limit <= values["max_num_batched_tokens"]

    def bind_manager(self, manager, *, boot=False):
        if not self.boot_sizes or manager is None:
            return
        active = self.boot_sizes if boot else self.active
        allowed = set(active)
        if self.decode_descs:
            manager._decode_descs = {}
            for key, descs in self.decode_descs.items():
                table = manager._decode_descs[key] = []
                for desc in descs:
                    size = _dispatch_size(desc)
                    if size in allowed:
                        table.extend([desc] * (size + 1 - len(table)))
        for attr, groups in (("_candidates", self.candidates), ("_capture_descs", self.capture_descs)):
            if groups:
                setattr(
                    manager,
                    attr,
                    {
                        key: selected
                        for key, group in groups.items()
                        if (selected := [d for d in group if boot or _bucket_size(d) in allowed])
                    },
                )
        if self.capture_descs:
            manager.capture_sizes = sorted(
                {d.num_tokens for group in manager._capture_descs.values() for d in group}
            )
        elif hasattr(manager, "capture_sizes"):
            manager.capture_sizes = list(active)

    def _write(self, updates):
        for key, value in updates.items():
            if key == "cuda_graph_bs":
                self.active = list(value)
                if not self.defer_dispatch:
                    self.bind_manager(getattr(self.runner, "cudagraph_manager", None))
                continue
            setattr(self.sc, key, value)
            cached = {
                "max_num_seqs": "max_num_running_reqs",
                "max_num_scheduled_tokens": "max_num_scheduled_tokens",
            }.get(key)
            if cached and hasattr(self.scheduler, cached):
                setattr(
                    self.scheduler, cached, value if value is not None else self.sc.max_num_batched_tokens
                )
            if (
                key == "max_num_seqs"
                and hasattr(self.scheduler, "max_num_active_reqs")
                and getattr(self.sc, "max_num_active_seqs", None) is None
            ):
                self.scheduler.max_num_active_reqs = value
            if (
                key == "max_num_batched_tokens"
                and getattr(self.sc, "max_num_scheduled_tokens", None) is None
                and hasattr(self.scheduler, "max_num_scheduled_tokens")
            ):
                self.scheduler.max_num_scheduled_tokens = value
        return True

    def reconfigure(self, updates, kind="apply"):
        if not self.validate(updates, kind):
            return False
        return self._write(self.effective_updates(updates))

    def restore(self, snapshot):
        return self._write(snapshot)

    def flush_cache(self):
        fn = getattr(self.worker, "flush_cache", None)
        if callable(fn):
            return fn()
        return not self.worker.vllm_config.cache_config.enable_prefix_caching
