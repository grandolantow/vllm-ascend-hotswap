"""Lazy adapter exports keep CPU tooling independent of engine installations."""

from importlib import import_module

_MODULES = {
    "worker": ("Worker", "SerialAdapter"),
    "vllm_ascend": (
        "VllmAscendHotSwapAdapter",
        "VllmWorker",
        "HybridRsiVllmExtension",
        "V2HotSwapWorkerExtension",
        "VllmAscendWorkerExtension",
    ),
    "control": ("AsyncVllmAscendHotSwapAdapter",),
    "compiler": ("NativeCompilerCacheHook", "ScopedVllmBackendObserver"),
    "native": ("NativeArtifactVerifier", "compute_runtime_abi_tag"),
    "runtime": (
        "VllmRuntimeController",
        "TurboCaMemGenerationHook",
        "preflight_l3_sleep_check",
        "capture_weight_descriptors",
        "can_share_cross_process_ipc",
        "rss_anatomy",
    ),
}
__all__ = ["hsb_bridge", *(key for names in _MODULES.values() for key in names)]


def __getattr__(name):
    if name == "hsb_bridge":
        return import_module(".hsb_bridge", __name__)
    for module, names in _MODULES.items():
        if name in names:
            value = getattr(import_module("." + module, __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
