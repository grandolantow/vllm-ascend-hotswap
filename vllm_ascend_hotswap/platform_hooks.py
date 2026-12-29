"""Hardened opt-in sitecustomize hook for RedRSI-Serve Tier-1A live EngineCore scheduler refresh.

Active ONLY when `OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1`.
Improvements over baseline spike hook:
  1. Records boot-allocated capacity ceilings (`_orsi_boot_limits`) on first access and rejects
     any live raise above boot-allocated worker buffer capacity (signaling cold restart required).
  2. Atomic all-or-nothing validation: validates every requested key BEFORE mutating any field.
  3. Supports transactional rollback via `orsi_revert_sched` (or restoring `before` snapshot).
"""

import importlib.abc
from vllm_ascend_hotswap.adapters.attach import setting
import os
import sys
import time
from typing import Any, Dict, Tuple


def _patch_engine_core_module(mod: Any) -> None:
    cls = getattr(mod, "EngineCore", None)
    if cls is None or getattr(cls, "_orsi_sched_hooked", False):
        return

    def _ensure_boot_limits(self) -> Dict[str, int]:
        limits = getattr(self, "_orsi_boot_limits", None)
        if isinstance(limits, dict) and limits:
            return limits
        sched = getattr(self, "scheduler", None)
        sc = getattr(sched, "scheduler_config", None) if sched is not None else None
        limits = {}
        if sc is not None:
            for attr in ("max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens"):
                val = getattr(sc, attr, None)
                if isinstance(val, int) and val > 0:
                    limits[attr] = val
        if sched is not None:
            for s_attr, k_name in (
                ("max_num_running_reqs", "max_num_seqs"),
                ("max_num_scheduled_tokens", "max_num_scheduled_tokens"),
                ("num_spec_tokens", "num_speculative_tokens"),
            ):
                val = getattr(sched, s_attr, None)
                if isinstance(val, int) and val >= 0 and k_name not in limits:
                    limits[k_name] = val
        setattr(self, "_orsi_boot_limits", limits)
        return limits

    def orsi_get_sched(self) -> Dict[str, Any]:
        sched = getattr(self, "scheduler", None)
        if sched is None:
            return {"ok": False, "error": "EngineCore has no scheduler"}
        sc = getattr(sched, "scheduler_config", None)
        limits = _ensure_boot_limits(self)
        dyn_lut = getattr(sched, "dynamic_sd_lookup", None)
        return {
            "ok": True,
            "pid": os.getpid(),
            "sitecustomize_file": os.path.abspath(__file__),
            "fix_dynamic_sd_candidates_env": setting("FIX_DYNAMIC_SD_CANDIDATES", "0"),
            "max_num_seqs": getattr(sc, "max_num_seqs", None),
            "max_num_batched_tokens": getattr(sc, "max_num_batched_tokens", None),
            "max_num_running_reqs": getattr(sched, "max_num_running_reqs", None),
            "max_num_active_reqs": getattr(sched, "max_num_active_reqs", None),
            "max_num_scheduled_tokens": getattr(sched, "max_num_scheduled_tokens", None),
            "num_spec_tokens_boot": getattr(sched, "num_spec_tokens", 0),
            "dynamic_sd_lookup": list(dyn_lut) if isinstance(dyn_lut, list) else None,
            "boot_limits": dict(limits),
            "hsb_c8_fault_limit": getattr(self, "_hsb_limit", None),
            **getattr(self, "_hsb_stats", dict(c4_ok=0, c8_err=0, peak_running=0)),
        }

    def orsi_hot_sched(self, updates: Dict[str, Any], restore_defaults=False) -> Dict[str, Any]:
        t0 = time.monotonic()
        sched = getattr(self, "scheduler", None)
        if sched is None:
            return {"ok": False, "error": "EngineCore has no scheduler"}
        sc = getattr(sched, "scheduler_config", None)
        if sc is None:
            return {"ok": False, "error": "Scheduler has no scheduler_config"}

        limits = _ensure_boot_limits(self)
        before = orsi_get_sched(self)
        parsed: Dict[str, Any] = {}
        rejected: Dict[str, str] = {}

        # Reject simultaneous num_speculative_tokens and dynamic_sd_lookup updates (ambiguous)
        upd_dict = dict(updates or {})
        if "hsb_c8_fault_limit" in upd_dict:
            if (
                setting("ALLOW_FAULT_INJECT") != "1"
                or upd_dict != {"hsb_c8_fault_limit": 4}
                or sched.running
                or sched.waiting
                or getattr(self, "_hsb_limit", None)
                or not callable(getattr(sched, "_update_request_with_output", None))
            ):
                return {"ok": False, "error": "concurrency injection unavailable"}
            schedule, update = sched.schedule, sched._update_request_with_output
            stats = self._hsb_stats = getattr(self, "_hsb_stats", dict(c4_ok=0, c8_err=0, peak_running=0))
            stats["peak_running"] = 0
            excess = set()

            def limited(*args, **kwargs):
                out = schedule(*args, **kwargs)
                queued = len(sched.running) + len(sched.waiting)
                stats["peak_running"] = max(stats["peak_running"], queued)
                excess.update(r.request_id for r in (list(sched.running) + list(sched.waiting))[4:])
                return out

            def finish(request, new_token_ids, *args, **kwargs):
                tokens, stopped = update(request, new_token_ids, *args, **kwargs)
                if request.request_id in excess:
                    excess.remove(request.request_id)
                    request.status = type(request.status).FINISHED_ABORTED
                    stats["c8_err"] += 1
                    return tokens, True  # normal scheduler finish path frees KV and notifies client
                if stopped and stats["peak_running"] <= 4:
                    stats["c4_ok"] += 1
                return tokens, stopped

            self._hsb_limit = 4
            self._hsb_original = schedule, update
            sched.schedule, sched._update_request_with_output = limited, finish
            return {"ok": True, "before": before, "after": orsi_get_sched(self)}
        if getattr(self, "_hsb_limit", None):
            return {"ok": False, "error": "revert concurrency injection first"}
        if "num_speculative_tokens" in upd_dict and "dynamic_sd_lookup" in upd_dict:
            return {
                "ok": False,
                "pid": os.getpid(),
                "applied": {},
                "rejected": {
                    "num_speculative_tokens": "cannot combine with dynamic_sd_lookup in the same call"
                },
                "error": "cannot combine num_speculative_tokens and dynamic_sd_lookup in the same call",
                "before": before,
                "after": before,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }

        # Phase 1: Validate ALL keys atomically before mutating any state.
        for key, val in upd_dict.items():
            if key == "max_num_scheduled_tokens" and val is None and restore_defaults:
                parsed[key] = None
                continue
            if key == "dynamic_sd_lookup":
                boot_k = int(limits.get("num_speculative_tokens", 0) or 0)
                if boot_k <= 0:
                    rejected[key] = (
                        "engine was booted without speculative decoding (K_max=0); cold restart required"
                    )
                    continue
                if val is None:
                    parsed[key] = None
                    continue
                if not isinstance(val, list) or len(val) < 2:
                    rejected[key] = (
                        "dynamic_sd_lookup must be a list[int] of length >= 2 (1-indexed by batch size)"
                    )
                    continue
                if any(isinstance(x, bool) or not isinstance(x, int) for x in val):
                    rejected[key] = "dynamic_sd_lookup entries must be strict integers (not bool/float)"
                    continue
                lut = list(val)
                if any(x < 0 or x > boot_k for x in lut):
                    rejected[key] = f"entries must be in [0, {boot_k}] (above boot-allocated capacity)"
                    continue
                max_bs = int(limits.get("max_num_seqs", getattr(sc, "max_num_seqs", 16)) or 16)
                if len(lut) < max_bs + 1:
                    lut = lut + [lut[-1]] * (max_bs + 1 - len(lut))
                parsed[key] = lut
                continue
            if key == "num_speculative_tokens":
                boot_k = int(limits.get("num_speculative_tokens", 0) or 0)
                if boot_k <= 0:
                    rejected[key] = (
                        "engine was booted without speculative decoding (K_max=0); cold restart required"
                    )
                    continue
                if isinstance(val, bool) or not isinstance(val, int):
                    rejected[key] = f"must be a strict integer (got {type(val).__name__}: {val!r})"
                    continue
                iv = val
                if iv < 0 or iv > boot_k:
                    rejected[key] = (
                        f"value {iv} outside [0, {boot_k}] (above boot-allocated capacity); "
                        "cold restart required to re-allocate speculator buffers"
                    )
                    continue
                parsed[key] = iv
                continue
            if key not in ("max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens"):
                rejected[key] = "unsupported live scheduler key"
                continue
            if isinstance(val, bool) or not isinstance(val, int):
                rejected[key] = f"must be a strict integer (got {type(val).__name__}: {val!r})"
                continue
            iv = val
            min_v = 1 if key == "max_num_seqs" else 16
            if iv < min_v:
                rejected[key] = f"must be >= {min_v}"
                continue
            ceil_v = limits.get(key)
            if ceil_v is not None and iv > ceil_v:
                rejected[key] = (
                    f"value {iv} exceeds above boot-allocated capacity ({ceil_v}); "
                    "cold restart required to re-allocate worker buffers"
                )
                continue
            parsed[key] = iv

        if rejected or not parsed:
            return {
                "ok": False,
                "pid": os.getpid(),
                "applied": {},
                "rejected": rejected,
                "error": "; ".join(f"{k}: {v}" for k, v in rejected.items())
                or "no scheduler updates provided",
                "before": before,
                "after": before,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }

        # Cross-validate final effective token budgets (Astra High #1 Bug A):
        # never allow max_num_scheduled_tokens > max_num_batched_tokens.
        eff_batched = parsed.get("max_num_batched_tokens", getattr(sc, "max_num_batched_tokens", None))
        if "max_num_scheduled_tokens" in parsed:
            eff_sched = parsed["max_num_scheduled_tokens"]
        elif getattr(sc, "max_num_scheduled_tokens", None) is not None:
            eff_sched = getattr(sc, "max_num_scheduled_tokens")
        else:
            eff_sched = eff_batched
        if isinstance(eff_batched, int) and isinstance(eff_sched, int) and eff_sched > eff_batched:
            msg = (
                f"inconsistent token budgets: max_num_scheduled_tokens ({eff_sched}) "
                f"> max_num_batched_tokens ({eff_batched})"
            )
            return {
                "ok": False,
                "pid": os.getpid(),
                "applied": {},
                "rejected": {"max_num_scheduled_tokens": msg},
                "error": msg,
                "before": before,
                "after": before,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }

        def _spec_drain_error(target_lut: Any) -> Any:
            if setting("ALLOW_UNSAFE_MIDFLIGHT_MTP") == "1":
                return None
            cur_lut = getattr(sched, "dynamic_sd_lookup", None)
            if cur_lut == target_lut:
                return None
            running_n = len(getattr(sched, "running", ()) or ())
            waiting_n = len(getattr(sched, "waiting", ()) or ())
            unfinished_fn = getattr(sched, "get_num_unfinished_requests", None)
            unfinished_n = int(unfinished_fn()) if callable(unfinished_fn) else (running_n + waiting_n)
            bq = getattr(self, "batch_queue", None)
            bq_n = len(bq) if bq is not None and hasattr(bq, "__len__") else 0
            if running_n > 0 or waiting_n > 0 or unfinished_n > 0 or bq_n > 0:
                return (
                    f"SPEC_POLICY_CHANGE_REQUIRES_DRAIN: cannot mutate speculative policy while "
                    f"running={running_n}, waiting={waiting_n}, unfinished={unfinished_n}, batch_queue={bq_n}"
                )
            return None

        # Phase 1.5: Quiescence guard for live speculative policy changes (Astra P0 invariant).
        changes_spec = ("num_speculative_tokens" in parsed) or ("dynamic_sd_lookup" in parsed)
        if changes_spec:
            max_bs_chk = int(limits.get("max_num_seqs", getattr(sc, "max_num_seqs", 16)) or 16)
            target_lut = (
                [0] + [parsed["num_speculative_tokens"]] * max_bs_chk
                if "num_speculative_tokens" in parsed
                else parsed.get("dynamic_sd_lookup")
            )
            drain_msg = _spec_drain_error(target_lut)
            if drain_msg is not None:
                spec_key = (
                    "num_speculative_tokens"
                    if "num_speculative_tokens" in parsed
                    else "dynamic_sd_lookup"
                )
                return {
                    "ok": False,
                    "pid": os.getpid(),
                    "applied": {},
                    "rejected": {spec_key: drain_msg},
                    "error": drain_msg,
                    "before": before,
                    "after": before,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
                }

        # Phase 2: Apply all validated updates together.
        prev_stack = getattr(self, "_orsi_sched_history", None)
        if not isinstance(prev_stack, list):
            prev_stack = []
            setattr(self, "_orsi_sched_history", prev_stack)
        # Snapshot raw sc & sched attributes (preserving None vs explicit values!)
        raw_snap = {
            "sc": {
                "max_num_seqs": getattr(sc, "max_num_seqs", None),
                "max_num_batched_tokens": getattr(sc, "max_num_batched_tokens", None),
                "max_num_scheduled_tokens": getattr(sc, "max_num_scheduled_tokens", None)
                if hasattr(sc, "max_num_scheduled_tokens")
                else "__ABSENT__",
            },
            "sched": {
                "max_num_running_reqs": getattr(sched, "max_num_running_reqs", "__ABSENT__"),
                "max_num_active_reqs": getattr(sched, "max_num_active_reqs", "__ABSENT__"),
                "max_num_scheduled_tokens": getattr(sched, "max_num_scheduled_tokens", "__ABSENT__"),
                "dynamic_sd_lookup": list(sched.dynamic_sd_lookup)
                if isinstance(getattr(sched, "dynamic_sd_lookup", None), list)
                else getattr(sched, "dynamic_sd_lookup", "__ABSENT__"),
            },
        }
        prev_stack.append(raw_snap)

        applied: Dict[str, Any] = {}
        for key, iv in parsed.items():
            if key == "max_num_seqs":
                sc.max_num_seqs = iv
                if hasattr(sched, "max_num_running_reqs"):
                    sched.max_num_running_reqs = iv
                if (
                    hasattr(sched, "max_num_active_reqs")
                    and getattr(sc, "max_num_active_seqs", None) is None
                ):
                    sched.max_num_active_reqs = iv
                applied[key] = iv
            elif key == "max_num_batched_tokens":
                sc.max_num_batched_tokens = iv
                if (
                    hasattr(sched, "max_num_scheduled_tokens")
                    and getattr(sc, "max_num_scheduled_tokens", None) is None
                ):
                    sched.max_num_scheduled_tokens = iv
                applied[key] = iv
            elif key == "max_num_scheduled_tokens":
                if hasattr(sc, "max_num_scheduled_tokens"):
                    sc.max_num_scheduled_tokens = iv
                if hasattr(sched, "max_num_scheduled_tokens"):
                    sched.max_num_scheduled_tokens = iv if iv is not None else eff_batched
                applied[key] = iv
            elif key == "num_speculative_tokens":
                max_bs = int(limits.get("max_num_seqs", getattr(sc, "max_num_seqs", 16)) or 16)
                # Always assign explicit dense LUT (even for K_max) to keep dynamic-SD dispatch uniform
                sched.dynamic_sd_lookup = [0] + [iv] * max_bs
                applied[key] = iv
            elif key == "dynamic_sd_lookup":
                sched.dynamic_sd_lookup = iv
                applied[key] = iv

        after = orsi_get_sched(self)
        return {
            "ok": True,
            "pid": os.getpid(),
            "applied": applied,
            "rejected": {},
            "before": before,
            "after": after,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        }

    def orsi_revert_sched(self) -> Dict[str, Any]:
        sched = getattr(self, "scheduler", None)
        sc = getattr(sched, "scheduler_config", None) if sched is not None else None
        prev_stack = getattr(self, "_orsi_sched_history", None)
        if sched is None or sc is None:
            return {"ok": False, "pid": os.getpid(), "error": "EngineCore has no scheduler"}
        if getattr(self, "_hsb_limit", None):
            sched.schedule, sched._update_request_with_output = self._hsb_original
            self._hsb_limit = None
            del self._hsb_original
            return {"ok": True, "after": orsi_get_sched(self)}
        if not isinstance(prev_stack, list) or not prev_stack:
            return {"ok": True, "pid": os.getpid(), "reverted": {}}
        snap = prev_stack[-1]
        if not isinstance(snap, dict) or "sc" not in snap:
            prev_stack.pop()
            return {"ok": True, "pid": os.getpid(), "reverted": {}}
        # Enforce the SAME quiescence drain guard on revert_sched when restoring dynamic_sd_lookup!
        if setting("ALLOW_UNSAFE_MIDFLIGHT_MTP") != "1":
            snap_lut = (snap.get("sched") or {}).get("dynamic_sd_lookup", "__ABSENT__")
            if getattr(sched, "dynamic_sd_lookup", "__ABSENT__") != snap_lut:
                running_n = len(getattr(sched, "running", ()) or ())
                waiting_n = len(getattr(sched, "waiting", ()) or ())
                unfinished_fn = getattr(sched, "get_num_unfinished_requests", None)
                unfinished_n = (
                    int(unfinished_fn()) if callable(unfinished_fn) else (running_n + waiting_n)
                )
                bq = getattr(self, "batch_queue", None)
                bq_n = len(bq) if bq is not None and hasattr(bq, "__len__") else 0
                if running_n > 0 or waiting_n > 0 or unfinished_n > 0 or bq_n > 0:
                    msg = (
                        f"SPEC_POLICY_CHANGE_REQUIRES_DRAIN: cannot revert speculative policy while "
                        f"running={running_n}, waiting={waiting_n}, unfinished={unfinished_n}, batch_queue={bq_n}"
                    )
                    return {"ok": False, "pid": os.getpid(), "error": msg, "after": orsi_get_sched(self)}
        prev_stack.pop()
        for attr, val in snap["sc"].items():
            if val != "__ABSENT__":
                setattr(sc, attr, val)
        for attr, val in snap["sched"].items():
            if val != "__ABSENT__":
                setattr(sched, attr, list(val) if isinstance(val, list) else val)
            elif hasattr(sched, attr):
                delattr(sched, attr)
        return {"ok": True, "pid": os.getpid(), "reverted": snap, "after": orsi_get_sched(self)}

    def orsi_commit_sched(self, latest_only=False) -> Dict[str, Any]:
        prev_stack = getattr(self, "_orsi_sched_history", None)
        if latest_only:
            if not prev_stack:
                return {"ok": False, "error": "scheduler transaction missing"}
            prev_stack.pop()
            return {"ok": True, "committed_snapshots": 1}
        cleared = len(prev_stack) if isinstance(prev_stack, list) else 0
        setattr(self, "_orsi_sched_history", [])
        return {"ok": True, "pid": os.getpid(), "committed_snapshots": cleared}

    def identified(fn):
        def reply(self, *args, **kwargs):
            result = fn(self, *args, **kwargs)
            parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
            result.update(pid=os.getpid(), dp_rank=int(getattr(parallel, "data_parallel_rank", 0)))
            return result

        return reply

    def orsi_flush_cache(self):
        return {"ok": self.reset_prefix_cache() is True}

    def orsi_drain_status(self):
        sched = self.scheduler
        running = len(sched.running)
        waiting = len(sched.waiting)
        unfinished = sched.get_num_unfinished_requests()
        return dict(
            ok=True,
            running=running,
            waiting=waiting,
            unfinished=unfinished,
            batch_queue=len(getattr(self, "batch_queue", None) or ()),
        )

    def orsi_reclaim_host_memory(self):
        from vllm_ascend_hotswap.core.graph_bank import reclaim_memory

        reclaim_memory()
        return {"ok": True}

    for fn in (
        orsi_drain_status,
        orsi_reclaim_host_memory,
        orsi_get_sched,
        orsi_hot_sched,
        orsi_revert_sched,
        orsi_commit_sched,
        orsi_flush_cache,
    ):
        setattr(cls, fn.__name__, identified(fn))
    setattr(cls, "_orsi_sched_hooked", True)


def _patch_base_device_comm_module(mod):
    from cann_allgather_guard import _patch_base_device_comm_module as install

    install(mod)


class _EngineCorePostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, hook_fn: Any) -> None:
        self._orig = orig_loader
        self._hook_fn = hook_fn

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        self._hook_fn(module)


def _patch_camem_module(mod: Any) -> None:
    try:
        import turbo_camem

        turbo_camem.install_turbo_camem_shadow(mod)
    except Exception as exc:
        import sys as _sys

        print(
            f"[RedRSI][ERROR] Failed to install Turbo CaMem shadow: {type(exc).__name__}: {exc}",
            file=_sys.stderr,
            flush=True,
        )
        raise


def _patch_cudagraph_utils_module(mod: Any) -> None:
    """Fix upstream vLLM CudaGraphManager._init_candidates cross-query_len shadowing bug.

    Under Dynamic Speculative Decoding (e.g. K in {0, 1, 3, 5} => uniform_token_count in {1, 2, 4, 6}),
    upstream groups all FULL descriptors solely by `num_tokens` in one range sweep. A descriptor from
    one query_len (e.g. num_tokens=6 for qlen=6, or 12 for qlen=6, or 32 for qlen=2/4) advances
    `current_range_start` and leaves EAGER holes for all other query_lens (e.g. K=0 at c=5,6; K=1 at
    c=3,5,6; K=3 at c=3; K=5 at c=5), causing a 2x-4.3x batch throughput cliff.

    Rebuilding `_candidates` per `(uniform_token_count, num_ubatches)` eliminates every eager hole
    with zero extra captured graphs, zero extra HBM, and zero extra boot latency.
    """
    if setting("FIX_DYNAMIC_SD_CANDIDATES", "0") == "0":
        return
    cls = getattr(mod, "CudaGraphManager", None)
    cg_mode_cls = getattr(mod, "CUDAGraphMode", None)
    if cls is None or cg_mode_cls is None or getattr(cls, "_orsi_dyn_sd_candidates_patched", False):
        return
    orig_init_candidates = getattr(cls, "_init_candidates", None)
    if not callable(orig_init_candidates):
        return

    def _fixed_init_candidates(self) -> None:
        orig_init_candidates(self)
        capture_descs = getattr(self, "_capture_descs", None)
        if not capture_descs:
            return
        full_descs = capture_descs.get(cg_mode_cls.FULL, [])
        distinct_qlens = {
            getattr(d, "uniform_token_count", None)
            for d in full_descs
            if getattr(d, "uniform_token_count", None) is not None
        }
        if len(distinct_qlens) <= 1:
            return
        from itertools import groupby

        new_candidates: Dict[Tuple[int, int], Any] = {}
        for mode in (cg_mode_cls.FULL, cg_mode_cls.PIECEWISE):
            mode_descs = tuple(reversed(capture_descs.get(mode, [])))
            if not mode_descs:
                continue
            for num_active_loras in getattr(self, "lora_capture_cases", [0]):
                lora_descs = [d for d in mode_descs if d.num_active_loras == num_active_loras]
                if not lora_descs:
                    continue

                def _sort_key(d):
                    return (
                        d.uniform_token_count is None,
                        d.uniform_token_count or 0,
                        getattr(d, "num_ubatches", 1),
                        d.num_tokens,
                    )

                for _grp_key, sub_iter in groupby(
                    sorted(lora_descs, key=_sort_key),
                    key=lambda d: (d.uniform_token_count, getattr(d, "num_ubatches", 1)),
                ):
                    current_range_start = 0
                    for num_tokens, tok_grp in groupby(sub_iter, lambda d: d.num_tokens):
                        matching = list(tok_grp)
                        for i in range(current_range_start, num_tokens + 1):
                            key = (i, num_active_loras)
                            new_candidates.setdefault(key, []).extend(matching)
                        current_range_start = num_tokens + 1
        self._candidates = new_candidates

    setattr(cls, "_init_candidates", _fixed_init_candidates)
    setattr(cls, "_orsi_dyn_sd_candidates_patched", True)


class _EngineCoreFinder(importlib.abc.MetaPathFinder):
    TARGETS = {
        "vllm.v1.engine.core": _patch_engine_core_module,
        "vllm.distributed.device_communicators.base_device_communicator": _patch_base_device_comm_module,
        "vllm_ascend.device_allocator.camem": _patch_camem_module,
        "vllm.v1.worker.gpu.cudagraph_utils": _patch_cudagraph_utils_module,
    }

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        hook_fn = self.TARGETS.get(fullname)
        if hook_fn is None or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _EngineCorePostImportLoader(spec.loader, hook_fn)
                        return spec
        finally:
            self._in_find = False
        return None


def install():
    flags = {
        _patch_engine_core_module: ("VAHS_ENABLE_SCHED_HOOK", "OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK"),
        _patch_camem_module: ("VAHS_TURBO_SLEEP_SHADOW", "OPEN_RSI_TURBO_SLEEP_SHADOW"),
        _patch_base_device_comm_module: (
            "VAHS_ENABLE_CANN_ALLGATHER_GUARD",
            "VLLM_HOTSWAP_CANN_ALLGATHER_GUARD",
        ),
        _patch_cudagraph_utils_module: (
            "VAHS_FIX_DYNAMIC_SD_CANDIDATES",
            "OPEN_RSI_FIX_DYNAMIC_SD_CANDIDATES",
        ),
    }
    finder = _EngineCoreFinder()
    finder.TARGETS = {
        n: fn
        for n, fn in finder.TARGETS.items()
        if next((os.environ[f] for f in flags[fn] if f in os.environ), "0") == "1"
    }
    if not finder.TARGETS:
        return
    for n, fn in finder.TARGETS.items():
        if n in sys.modules:
            fn(sys.modules[n])
    for existing in sys.meta_path:
        if isinstance(existing, _EngineCoreFinder):
            existing.TARGETS.update(finder.TARGETS)
            return
    sys.meta_path.insert(0, finder)
