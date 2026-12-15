"""Opt-in sitecustomize hook for isolated RedRSI-Serve Tier-1A live EngineCore scheduler refresh.

Active ONLY when `OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1`. Does not touch `/vllm-workspace`.
Attaches `orsi_get_sched` and `orsi_hot_sched` to `vllm.v1.engine.core.EngineCore` in both
the API server process and spawned `EngineCoreProc` worker subprocesses.
"""

import importlib.abc
import os
import sys
import time
from typing import Any, Dict


def _patch_engine_core_module(mod: Any) -> None:
    cls = getattr(mod, "EngineCore", None)
    if cls is None or getattr(cls, "_orsi_sched_hooked", False):
        return

    def orsi_get_sched(self) -> Dict[str, Any]:
        sched = getattr(self, "scheduler", None)
        if sched is None:
            return {"ok": False, "error": "EngineCore has no scheduler"}
        sc = getattr(sched, "scheduler_config", None)
        return {
            "ok": True,
            "pid": os.getpid(),
            "max_num_seqs": getattr(sc, "max_num_seqs", None),
            "max_num_batched_tokens": getattr(sc, "max_num_batched_tokens", None),
            "max_num_running_reqs": getattr(sched, "max_num_running_reqs", None),
            "max_num_active_reqs": getattr(sched, "max_num_active_reqs", None),
            "max_num_scheduled_tokens": getattr(sched, "max_num_scheduled_tokens", None),
        }

    def orsi_hot_sched(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.monotonic()
        sched = getattr(self, "scheduler", None)
        if sched is None:
            return {"ok": False, "error": "EngineCore has no scheduler"}
        sc = getattr(sched, "scheduler_config", None)
        if sc is None:
            return {"ok": False, "error": "Scheduler has no scheduler_config"}

        before = orsi_get_sched(self)
        applied: Dict[str, Any] = {}
        rejected: Dict[str, str] = {}

        for key, val in dict(updates or {}).items():
            if key == "max_num_seqs":
                iv = int(val)
                if iv < 1:
                    rejected[key] = "must be >= 1"
                    continue
                sc.max_num_seqs = iv
                if hasattr(sched, "max_num_running_reqs"):
                    sched.max_num_running_reqs = iv
                if hasattr(sched, "max_num_active_reqs") and getattr(sc, "max_num_active_seqs", None) is None:
                    sched.max_num_active_reqs = iv
                applied[key] = iv
            elif key == "max_num_batched_tokens":
                iv = int(val)
                if iv < 16:
                    rejected[key] = "must be >= 16"
                    continue
                sc.max_num_batched_tokens = iv
                if hasattr(sched, "max_num_scheduled_tokens") and getattr(sc, "max_num_scheduled_tokens", None) is None:
                    sched.max_num_scheduled_tokens = iv
                applied[key] = iv
            elif key == "max_num_scheduled_tokens":
                iv = int(val)
                if iv < 16:
                    rejected[key] = "must be >= 16"
                    continue
                if hasattr(sc, "max_num_scheduled_tokens"):
                    sc.max_num_scheduled_tokens = iv
                if hasattr(sched, "max_num_scheduled_tokens"):
                    sched.max_num_scheduled_tokens = iv
                applied[key] = iv
            else:
                rejected[key] = "unsupported live scheduler key"

        after = orsi_get_sched(self)
        return {
            "ok": bool(applied) and not rejected,
            "pid": os.getpid(),
            "applied": applied,
            "rejected": rejected,
            "before": before,
            "after": after,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        }

    setattr(cls, "orsi_get_sched", orsi_get_sched)
    setattr(cls, "orsi_hot_sched", orsi_hot_sched)
    setattr(cls, "_orsi_sched_hooked", True)


class _EngineCorePostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any) -> None:
        self._orig = orig_loader

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        _patch_engine_core_module(module)


class _EngineCoreFinder(importlib.abc.MetaPathFinder):
    TARGET = "vllm.v1.engine.core"

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if fullname != self.TARGET or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _EngineCorePostImportLoader(spec.loader)
                        return spec
        finally:
            self._in_find = False
        return None


if os.environ.get("OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK") == "1":
    _existing = sys.modules.get("vllm.v1.engine.core")
    if _existing is not None:
        _patch_engine_core_module(_existing)
    elif not any(isinstance(f, _EngineCoreFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _EngineCoreFinder())
