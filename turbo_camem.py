"""Hardened Turbo CaMemAllocator Immutable-Weight Shadow Registry for RedRSI-Serve Tier-3S Standby Switching.

Opt-in ONLY when `OPEN_RSI_TURBO_SLEEP_SHADOW=1` (static weights only, NZ2 requires explicit opt-in).
Hardened invariants (closing all P0 audit findings):
  1. Checks `acl.rt.memcpy` return code on BOTH D2H and H2D (raises RuntimeError on non-zero rc; never
     registers or retains corrupted shadows).
  2. Uses exact CANN byte capacity `dest_max = int(size_in_bytes)` (not address-derived `ptr + size*2`).
  3. State transition safety: flips `data.is_asleep = True` ONLY after `unmap_and_release` succeeds;
     flips `data.is_asleep = False` and clears `cpu_backup_tensor` ONLY after BOTH `create_and_map` and
     H2D `memcpy` succeed (rolls back mapping on H2D failure so half-restored weights are never exposed).
  4. Preserves upstream `sleep(None)` -> `(default_tag,)` and repeated-sleep `has_policy_conflict` semantics.
  5. Allocation-lifetime invalidation: wraps `_python_free_callback` to evict shadows whenever a pointer is
     freed, and keys shadows by `(id(allocator), alloc_lifetime_id, ptr, size_in_bytes, tag, weight_epoch)`.
  6. Enforces configurable pinned-memory budget (`OPEN_RSI_TURBO_MAX_SHADOW_GB`, default 192 GiB/process).
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

_SHADOW_REGISTRY: Dict[Tuple[int, int, int, int, str, int], Any] = {}
_ALLOC_LIFETIME_IDS: Dict[Tuple[int, int], int] = {}
_NEXT_LIFETIME_ID = 1
_WEIGHT_EPOCH = 1
_STATS: Dict[str, Any] = {
    "shadow_hits": 0,
    "shadow_misses": 0,
    "shadow_evictions_on_free": 0,
    "shadow_budget_skips": 0,
    "d2h_skipped_bytes": 0,
    "d2h_copied_bytes": 0,
    "retained_weight_bytes": 0,
    "last_sleep_sync_ms": 0.0,
    "last_sleep_gc_ms": 0.0,
    "last_sleep_empty_cache_ms": 0.0,
    "last_sleep_total_ms": 0.0,
    "last_wake_gc_ms": 0.0,
    "last_wake_empty_cache_ms": 0.0,
    "last_wake_h2d_enqueue_ms": 0.0,
    "last_wake_h2d_sync_ms": 0.0,
    "last_wake_total_ms": 0.0,
    "last_weight_allocs": 0,
    "last_nonweight_allocs": 0,
    "resident_weight_bytes": 0,
    "resident_weight_allocs": 0,
    "nz2_bypass_active": False,
    "last_sleep_d2h_ms": 0.0,
    "last_sleep_unmap_ms": 0.0,
    "last_wake_map_ms": 0.0,
    "last_wake_h2d_ms": 0.0,
}


def _setting(name,default):
    return os.getenv("VAHS_TURBO_"+name,os.getenv("OPEN_RSI_TURBO_"+name,default))


def _enabled(name):
    return _setting(name,"0")=="1"


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 4)


def _cleanup(phase, device):
    for name in ("gc", "empty_cache"):
        key = f"last_{phase}_{name}_ms"
        _STATS[key] = 0.0
        if not _enabled("SKIP_" + name.upper()):
            start = time.perf_counter()
            if name == "gc":
                gc.collect()
            else:
                device.empty_cache()
            _STATS[key] = _ms(start)


def install_nz2_wakeup_bypass():
    """Preserve native downstream callbacks without changing process-global config."""
    from functools import wraps
    from types import FunctionType, SimpleNamespace

    try:
        from vllm_ascend.worker import worker
        cls = worker.NPUWorker
    except (ImportError, AttributeError):
        return False  # worker.py may still be importing camem. Retry at sleep.
    original = cls.wake_up
    if getattr(original, "_orsi_nz2", False):
        return True
    get_config = original.__globals__.get("get_ascend_config")
    if get_config is None:
        return False

    @wraps(original)
    def wake_up(self, tags=None):
        cfg = get_config()
        enabled = getattr(getattr(cfg, "rl_config", None), "enabled", False)
        active = _enabled("ALLOW_NZ2") and cfg.weight_nz_mode == 2 and enabled is False
        _STATS["nz2_bypass_active"] = active
        if not active:
            return original(self, tags=tags)
        # Only this invocation's first getter (the NZ guard) sees a private
        # view. Subsequent calls, allocator callbacks and other threads see NZ2.
        namespace = dict(original.__globals__)

        def guard_config():
            namespace["get_ascend_config"] = get_config
            return SimpleNamespace(weight_nz_mode=0)

        namespace["get_ascend_config"] = guard_config
        native = FunctionType(original.__code__, namespace, original.__name__,
                              original.__defaults__, original.__closure__)
        native.__kwdefaults__ = original.__kwdefaults__
        return native(self, tags=tags)

    wake_up._orsi_nz2 = True
    cls.wake_up = wake_up
    return True


def _max_shadow_bytes() -> int:
    raw = _setting("MAX_SHADOW_GB","192").strip()
    try:
        gb = float(raw)
    except ValueError:
        gb = 192.0
    return int(gb * (1024 ** 3)) if gb > 0 else 0


def _get_or_assign_lifetime_id(alloc_id: int, ptr: int, data: Any) -> int:
    global _NEXT_LIFETIME_ID
    lid = getattr(data, "_orsi_alloc_lifetime_id", None)
    if isinstance(lid, int) and lid > 0:
        _ALLOC_LIFETIME_IDS[(alloc_id, ptr)] = lid
        return lid
    lid = _NEXT_LIFETIME_ID
    _NEXT_LIFETIME_ID += 1
    try:
        setattr(data, "_orsi_alloc_lifetime_id", lid)
    except Exception:
        pass
    _ALLOC_LIFETIME_IDS[(alloc_id, ptr)] = lid
    return lid


def _evict_ptr_shadows(alloc_id: int, ptr: int) -> int:
    _ALLOC_LIFETIME_IDS.pop((alloc_id, ptr), None)
    dead_keys = [k for k in _SHADOW_REGISTRY if k[0] == alloc_id and k[2] == ptr]
    for k in dead_keys:
        _SHADOW_REGISTRY.pop(k, None)
    if dead_keys:
        _STATS["shadow_evictions_on_free"] += len(dead_keys)
        _STATS["retained_weight_bytes"] = sum(k[3] for k in _SHADOW_REGISTRY)
    return len(dead_keys)


def _check_acl_memcpy_rc(rc: Any, direction: str, ptr: int, size_in_bytes: int) -> None:
    if rc is not None and int(rc) != 0:
        raise RuntimeError(
            f"acl.rt.memcpy ({direction}) failed with rc={rc} for ptr=0x{ptr:x} size={size_in_bytes}"
        )


def invalidate_weight_shadows() -> int:
    global _WEIGHT_EPOCH
    n = len(_SHADOW_REGISTRY)
    _SHADOW_REGISTRY.clear()
    _WEIGHT_EPOCH += 1
    _STATS["retained_weight_bytes"] = 0
    return n


def get_turbo_sleep_stats() -> Dict[str, Any]:
    out = dict(_STATS)
    out["shadow_entries"] = len(_SHADOW_REGISTRY)
    out["weight_epoch"] = _WEIGHT_EPOCH
    out["max_shadow_bytes"] = _max_shadow_bytes()
    return out


def install_turbo_camem_shadow(camem_mod: Any = None) -> bool:
    """Wrap CaMemAllocator.sleep / wake_up / discard / _python_free_callback with hardened shadow retention."""
    if camem_mod is None:
        from vllm_ascend.device_allocator import camem as camem_mod

    cls = getattr(camem_mod, "CaMemAllocator", None)
    if cls is None:
        raise RuntimeError("CaMemAllocator class not found on camem module")
    if getattr(cls, "_orsi_turbo_shadow_installed", False):
        return True

    orig_free_cb = getattr(cls, "_python_free_callback", None)
    if not callable(orig_free_cb):
        raise RuntimeError("Turbo CaMem needs _python_free_callback for shadow eviction")
    orig_discard = cls.discard
    default_tag = getattr(cls, "default_tag", "default")

    def turbo_free_callback(self, ptr: int):
        _evict_ptr_shadows(id(self), int(ptr))
        return orig_free_cb(self, ptr)

    def turbo_sleep(self, offload_tags=None, discardable=None) -> None:
        import torch
        from acl.rt import memcpy

        started = time.perf_counter()
        if offload_tags is None:
            offload_tags = (getattr(type(self), "default_tag", default_tag),)
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags,)
        else:
            offload_tags = tuple(offload_tags)

        if getattr(self, "_orsi_mapping_error", False):
            if not getattr(self, "_orsi_atomic_release_rolled_back", False):
                raise RuntimeError("CaMem mapping state unknown, restart required")
            self._orsi_mapping_error = self._orsi_atomic_release_rolled_back = False
        discarded = set(discardable or ())
        if discarded and hasattr(camem_mod, "discardable_allocations"):
            discarded = camem_mod.discardable_allocations(self.allocator_and_pools, discarded)
        sync_start = time.perf_counter()
        torch.npu.synchronize()
        _STATS["last_sleep_sync_ms"] = _ms(sync_start)
        budget = float(_setting("RESIDENT_GB","0"))
        if budget < 0 and budget != -1:
            raise ValueError("OPEN_RSI_TURBO_RESIDENT_GB must be -1 or nonnegative")
        remaining = float("inf") if budget == -1 else int(budget * 2**30)
        _STATS.update(last_weight_allocs=0, last_nonweight_allocs=0,
                      resident_weight_bytes=0, resident_weight_allocs=0)
        # Level-2 sleep (empty offload_tags) or non-weights sleep invalidates retained weight shadows.
        if not offload_tags or "weights" not in offload_tags:
            invalidate_weight_shadows()

        t_d2h_total = 0.0
        t_unmap_total = 0.0
        alloc_id = id(self)
        max_bytes = _max_shadow_bytes()
        has_policy_conflict = False

        pending = []
        unmapped = []
        atomic_release = False
        try:
            for ptr, data in self.pointer_to_data.items():
                _STATS["last_weight_allocs" if data.tag == "weights" else "last_nonweight_allocs"] += 1
                offload = data.tag in offload_tags and ptr not in discarded
                if data.is_asleep:
                    if not offload_tags and budget and data.tag == "weights":
                        # A level-2 escalation also drops prior partial offloads.
                        data.cpu_backup_tensor = None
                    requests_offload = offload
                    was_offloaded = data.cpu_backup_tensor is not None
                    if requests_offload != was_offloaded:
                        has_policy_conflict = True
                    continue
                handle = data.handle
                size_in_bytes = int(handle[1])
                if offload and data.tag == "weights" and remaining > 0:
                    if size_in_bytes <= remaining:
                        remaining -= size_in_bytes
                        _STATS["resident_weight_bytes"] += size_in_bytes
                        _STATS["resident_weight_allocs"] += 1
                        continue
                    remaining = 0  # Keep a prefix of whole allocations only.
                lid = _get_or_assign_lifetime_id(alloc_id, int(ptr), data)
                pending.append((ptr, data, data.cpu_backup_tensor))
                if not offload:
                    data.cpu_backup_tensor = None
                if offload:
                    key = (alloc_id, lid, int(ptr), size_in_bytes, str(data.tag), _WEIGHT_EPOCH)
                    if data.tag == "weights" and key in _SHADOW_REGISTRY:
                        data.cpu_backup_tensor = _SHADOW_REGISTRY[key]
                        _STATS["shadow_hits"] += 1
                        _STATS["d2h_skipped_bytes"] += size_in_bytes
                    else:
                        t0 = time.perf_counter()
                        cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                        cpu_ptr = int(cpu_backup_tensor.data_ptr())
                        ACL_MEMCPY_DEVICE_TO_HOST = 2
                        rc = memcpy(cpu_ptr, size_in_bytes, int(ptr), size_in_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                        _check_acl_memcpy_rc(rc, "D2H", int(ptr), size_in_bytes)
                        t_d2h_total += (time.perf_counter() - t0) * 1000.0
                        data.cpu_backup_tensor = cpu_backup_tensor
                        _STATS["shadow_misses"] += 1
                        _STATS["d2h_copied_bytes"] += size_in_bytes
                        if data.tag == "weights":
                            cur_bytes = sum(k[3] for k in _SHADOW_REGISTRY)
                            if max_bytes == 0 or (cur_bytes + size_in_bytes) <= max_bytes:
                                _SHADOW_REGISTRY[key] = cpu_backup_tensor
                                _STATS["retained_weight_bytes"] = cur_bytes + size_in_bytes
                            else:
                                _STATS["shadow_budget_skips"] += 1
                                logger.warning(
                                    "Turbo CaMem shadow budget exceeded (%d + %d > %d bytes); falling back to transient backup.",
                                    cur_bytes, size_in_bytes, max_bytes,
                                )
            for ptr, data, _ in pending:
                tu0 = time.perf_counter()
                try:
                    camem_mod.unmap_and_release(data.handle)
                except Exception:
                    # Native (device, size, VA, physical-handle*) release is
                    # two-stage. A size-only backend owns no physical handle.
                    self._orsi_mapping_error = True
                    atomic_release = len(data.handle) == 2
                    raise
                unmapped.append((ptr, data))
                data.is_asleep = True
                t_unmap_total += (time.perf_counter() - tu0) * 1000.0
        except Exception:
            rollback_ok = True
            for ptr, data in reversed(unmapped):
                try:
                    camem_mod.create_and_map(data.handle)
                    if data.cpu_backup_tensor is not None:
                        size = int(data.handle[1])
                        rc = memcpy(int(ptr), size, int(data.cpu_backup_tensor.data_ptr()), size, 1)
                        _check_acl_memcpy_rc(rc, "rollback H2D", int(ptr), size)
                        data.is_asleep = False
                    else:
                        # Discarded contents cannot be reconstructed by mapping fresh pages.
                        rollback_ok = False
                        self._orsi_mapping_error = True
                except Exception:
                    rollback_ok = False
                    self._orsi_mapping_error = True
                    logger.exception("CaMem sleep rollback failed, restart required")
            if rollback_ok and (atomic_release or not getattr(self, "_orsi_mapping_error", False)):
                self._orsi_atomic_release_rolled_back = atomic_release
                for _, data, previous in pending:
                    data.cpu_backup_tensor = previous
            raise

        if has_policy_conflict:
            logger.warning(
                "CaMemAllocator: sleep cannot change the policy of already-asleep allocations; existing policy kept."
            )

        _STATS["last_sleep_d2h_ms"] = round(t_d2h_total, 2)
        _STATS["last_sleep_unmap_ms"] = round(t_unmap_total, 2)
        _cleanup("sleep", torch.npu)
        _STATS["last_sleep_total_ms"] = _ms(started)

    def turbo_wake_up(self, tags=None) -> None:
        import torch
        from acl.rt import memcpy

        if getattr(self, "_orsi_mapping_error", False):
            raise RuntimeError("CaMem mapping state unknown, restart required")
        if isinstance(tags, str):
            tags = (tags,)
        started = time.perf_counter()
        _cleanup("wake", torch.npu)
        stream = None
        async_h2d = _enabled("ASYNC_H2D")
        if async_h2d:
            from acl.rt import memcpy_async
        sync_ms = 0.0
        t_map_total = 0.0
        t_h2d_total = 0.0
        woken_items: list[Tuple[Any, Any]] = []
        try:
            for ptr, data in self.pointer_to_data.items():
                if not data.is_asleep:
                    continue
                if tags is None or data.tag in tags:
                    handle = data.handle
                    tm0 = time.perf_counter()
                    camem_mod.create_and_map(handle)
                    t_map_total += (time.perf_counter() - tm0) * 1000.0
                    woken_items.append((handle, data))
                    if data.cpu_backup_tensor is not None:
                        th0 = time.perf_counter()
                        cpu_backup_tensor = data.cpu_backup_tensor
                        size_in_bytes = int(cpu_backup_tensor.numel() * cpu_backup_tensor.element_size())
                        cpu_ptr = int(cpu_backup_tensor.data_ptr())
                        if async_h2d:
                            device = int(handle[0])
                            if stream is None:
                                stream_device = device
                                if not hasattr(self, "_orsi_streams"):
                                    self._orsi_streams = {}
                                if device not in self._orsi_streams:
                                    self._orsi_streams[device] = torch.npu.Stream(device=device)
                                stream = self._orsi_streams[device]
                            if device != stream_device:
                                raise RuntimeError("Mixed-device CaMem wake requires separate allocators")
                            rc = memcpy_async(int(ptr), size_in_bytes, cpu_ptr, size_in_bytes, 1, stream.npu_stream)
                        else:
                            rc = memcpy(int(ptr), size_in_bytes, cpu_ptr, size_in_bytes, 1)
                        _check_acl_memcpy_rc(rc, "H2D", int(ptr), size_in_bytes)
                        t_h2d_total += (time.perf_counter() - th0) * 1000.0
            if stream is not None:
                sync_start = time.perf_counter()
                stream.synchronize()
                sync_ms = _ms(sync_start)
        except Exception:
            if stream is not None:
                try:
                    stream.synchronize()
                except Exception:
                    # DMA may still own both addresses. Retain them until exit.
                    self._orsi_mapping_error = True
                    raise
            # Multi-chunk atomic rollback: unmap ALL chunks mapped in this wake_up call and keep
            # all allocations asleep with cpu_backup_tensor preserved so partial wake is never exposed!
            for rb_handle, rb_data in reversed(woken_items):
                try:
                    camem_mod.unmap_and_release(rb_handle)
                except Exception:
                    if not async_h2d:
                        rb_data.is_asleep = False  # Preserve V1 mapped-state reporting.
                    self._orsi_mapping_error = True
                    logger.exception("Turbo CaMem multi-chunk rollback unmap failed, restart required")
                    continue
                rb_data.is_asleep = True
            raise
        # Commit awake state & clear transient backup refs ONLY after ALL chunks succeed!
        for _h, data in woken_items:
            if data.cpu_backup_tensor is not None:
                data.cpu_backup_tensor = None
            data.is_asleep = False
        _STATS["last_wake_map_ms"] = round(t_map_total, 2)
        _STATS["last_wake_h2d_enqueue_ms"] = round(t_h2d_total, 4) if async_h2d else 0.0
        _STATS["last_wake_h2d_sync_ms"] = sync_ms if async_h2d else round(t_h2d_total, 4)
        _STATS["last_wake_h2d_ms"] = round(t_h2d_total + sync_ms, 2)
        _STATS["last_wake_total_ms"] = _ms(started)

    def turbo_discard(self, tags) -> None:
        tag_tuple = (tags,) if isinstance(tags, str) else tuple(tags)
        if "weights" in tag_tuple:
            invalidate_weight_shadows()
        if getattr(self, "_orsi_mapping_error", False):
            raise RuntimeError("CaMem mapping state unknown, restart required")
        try:
            return orig_discard(self, tags)
        except Exception:
            self._orsi_mapping_error = True
            raise

    cls._vahs_orig_methods={k:vars(cls).get(k) for k in ("sleep","wake_up","discard","_python_free_callback")}
    if callable(orig_free_cb):
        cls._python_free_callback = turbo_free_callback
    cls.sleep = turbo_sleep
    cls.wake_up = turbo_wake_up
    cls.discard = turbo_discard
    cls._orsi_turbo_shadow_installed = True
    return True

def uninstall_turbo_camem_shadow(camem_mod=None):
    global _weight_digest
    if camem_mod is None:
        from vllm_ascend.device_allocator import camem as camem_mod
    cls=camem_mod.CaMemAllocator
    if "_vahs_orig_methods" in vars(cls):
        for k, v in cls._vahs_orig_methods.items():
            if v is None:
                delattr(cls, k)
            else:
                setattr(cls, k, v)
        del cls._vahs_orig_methods, cls._orsi_turbo_shadow_installed
    invalidate_weight_shadows()
    _weight_digest=None
    _ALLOC_LIFETIME_IDS.clear()

_weight_digest=None
def sync_weight_epoch(weight_content_digest):
    global _weight_digest
    if weight_content_digest!=_weight_digest:
        invalidate_weight_shadows()
        _weight_digest=weight_content_digest

release_weight_shadows=invalidate_weight_shadows

from contextlib import contextmanager  # noqa: E402


@contextmanager
def scoped_nz2_wakeup_bypass():
    from vllm_ascend.worker.worker import NPUWorker

    old = vars(NPUWorker).get("wake_up")
    try:
        if not install_nz2_wakeup_bypass():
            raise RuntimeError("NZ2 bypass unavailable")
        yield
    finally:
        if old is not None:
            NPUWorker.wake_up = old
        elif "wake_up" in vars(NPUWorker):
            del NPUWorker.wake_up
        _STATS["nz2_bypass_active"] = False
