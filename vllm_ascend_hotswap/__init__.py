"""Engine-independent public API. Worker imports are resolved on first access."""

from . import core
from .core import *  # noqa: F403
from .core.binding import EscapedReferenceError
from .core.tiering import reverse_intent
from .core.cold_verify import cold_verify

_LAZY = (
    "NativeArtifactVerifier",
    "VllmAscendWorkerExtension",
    "V2HotSwapWorkerExtension",
    "HybridRsiVllmExtension",
)
__all__ = [*core.__all__, "EscapedReferenceError", "reverse_intent", "cold_verify", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        from . import adapters

        value = getattr(adapters, name)
        globals()[name] = value
        return value
    raise AttributeError(name)
