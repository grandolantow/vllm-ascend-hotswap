"""V1 general plugin. Disabled unless explicitly selected."""

from importlib import import_module
import os


def register():
    if os.getenv("VAHS_ENABLED") != "1":
        return
    from ..platform_hooks import _patch_engine_core_module

    core = import_module("vllm.v1.engine.core")
    _patch_engine_core_module(core)
    if not all(
        callable(getattr(core.EngineCore, "orsi_" + op, None))
        for op in (
            "get_sched",
            "hot_sched",
            "revert_sched",
            "commit_sched",
            "drain_status",
            "flush_cache",
        )
    ):
        raise RuntimeError("VAHS scheduler utilities missing")
