"""Optional startup hooks. An ordinary interpreter installs nothing."""
import os

if any(os.environ.get(key)=="1" for key in (
    "OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK","VAHS_ENABLE_SCHED_HOOK",
    "OPEN_RSI_TURBO_SLEEP_SHADOW","VAHS_TURBO_SLEEP_SHADOW",
    "VAHS_FIX_DYNAMIC_SD_CANDIDATES","OPEN_RSI_FIX_DYNAMIC_SD_CANDIDATES","VAHS_ENABLE_CANN_ALLGATHER_GUARD",
    "VLLM_HOTSWAP_CANN_ALLGATHER_GUARD",
)):
    from vllm_ascend_hotswap.platform_hooks import install
    install()
