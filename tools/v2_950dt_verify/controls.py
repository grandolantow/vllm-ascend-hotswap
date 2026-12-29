"""Negative controls shared between the CPU demo and the device runs."""

import gc
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import sys
from vllm_ascend_hotswap import (
    ConsistencyError,
    ModulePatch,
    HotSwapTier,
    plan_patch,
    PatchIntent,
    StateCompatibility,
    AdapterCapabilities,
)
from vllm_ascend_hotswap.core.binding import EscapedReferenceError, stage_module_patch
from .common import require


def escapes():
    mod = ModuleType("vllm.vahs_escape_fixture")
    old = "def f(): return 1"
    edit = ModulePatch(mod.__name__, "fixture.py", old, "def f(): return 2")
    results = {}
    for kind in ("module_alias", "heap_container", "frozen_refcount"):
        exec(old, vars(mod))
        alias = ModuleType("vllm.vahs_alias")
        if kind == "module_alias":
            alias.other = mod.f
        hidden = [mod.f] if kind != "module_alias" else []
        frozen = kind == "frozen_refcount"
        if frozen:
            gc.freeze()
        try:
            if frozen:
                require(not any(x is hidden for x in gc.get_referrers(mod.f)), "escape still visible")
            with patch.dict(sys.modules, {alias.__name__: alias}):
                stage_module_patch(mod, edit)
        except EscapedReferenceError as e:
            plan = plan_patch(
                PatchIntent("Base", modules=(edit,), state_compatibility=StateCompatibility.IDENTICAL),
                AdapterCapabilities("fixture", "FULL", "0", False, (1,)),
                escaped_references=(str(e),),
            )
            require(
                e.needs_cold_restart
                and e.server_untouched
                and plan.effective_tier == HotSwapTier.L4_GENERATION_SWAP,
                "escape not escalated",
            )
            results[kind] = str(e)
        else:
            raise RuntimeError(f"missed {kind}")
        finally:
            if frozen:
                gc.unfreeze()
    return results


def negatives(verifier, ref):
    path = Path(ref.path)
    verifier.verify_static(ref)
    results = {}

    def rejected(key, item):
        try:
            verifier.verify_static(item)
        except ConsistencyError as exc:
            require(exc.server_untouched, "mutating rejection")
            results[key] = str(exc)
        else:
            raise RuntimeError(f"accepted {key}")

    rejected("bad_abi", replace(ref, abi_tag="invalid"))
    rejected("duplicate_path", replace(ref, sha256="0" * 64))
    backup = path.with_suffix(".original")
    path.rename(backup)
    try:
        path.symlink_to(backup)
        rejected("symlink", ref)
        path.unlink()
        path.write_bytes(backup.read_bytes() + b"corrupt")
        path.chmod(0o444)
        rejected("bad_sha", ref)
        path.chmod(0o644)
        rejected("writable", ref)
    finally:
        path.unlink(missing_ok=True)
        backup.rename(path)
    verifier.verify_static(ref)
    return results
