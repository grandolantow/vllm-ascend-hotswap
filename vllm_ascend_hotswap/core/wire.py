"""Engine-independent wire codec. Only the local schema chooses a payload type."""

from dataclasses import asdict, fields, is_dataclass
from enum import Enum, IntEnum
from functools import cache
import hashlib
import json
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

# types re-exports this codec. Resolve DTO classes only when a message is processed.
from . import types as dto


def strict_rpc_ok(reply: Any) -> bool:
    """Fixes BUG-09 (HSB-N08): bool({'ok': False}) is True in Python!
    Only literal True or {'ok': True} without error evaluates truthy.
    """
    if reply is True:
        return True
    if isinstance(reply, dict):
        return reply.get("ok") is True and not reply.get("error")
    return False


def _telemetry(value):
    if isinstance(value, dto.TxReceipt):
        return dict(
            is_verified=value.is_verified,
            elapsed_ms=value.phase_timings.wall_ms,
            switch_ms=value.phase_timings.switch_ms,
        )
    if isinstance(value, dto.PhaseTimings):
        return dict(switch_ms=value.switch_ms)
    return {}


def to_wire(value):
    """Only msgpack primitives cross the default V1 executor boundary."""
    if isinstance(value, Enum):
        return to_wire(value.value)
    if is_dataclass(value):
        return {f.name: to_wire(getattr(value, f.name)) for f in fields(value)} | _telemetry(value)
    if isinstance(value, dict):
        return {str(k): to_wire(v) for k, v in value.items()}
    if isinstance(value, frozenset):
        value = sorted(value)
    if isinstance(value, (tuple, list)):
        return [to_wire(v) for v in value]
    if value is None or type(value) in (str, int, bool, float):
        return value
    raise TypeError(f"unsupported RPC value {type(value).__name__}")


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda obj: sorted(obj) if isinstance(obj, frozenset) else asdict(obj),
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def parse_intent(data):
    data = dict(data)
    data["modules"] = tuple(dto.ModulePatch(**item) for item in data.get("modules", ()))
    data["parent_native_artifacts"] = tuple(
        dto.NativeArtifactRef(**item) for item in data.get("parent_native_artifacts", ())
    )
    data["native_artifacts"] = tuple(
        dto.NativeArtifactRef(**item) for item in data.get("native_artifacts", ())
    )
    if data.get("requested_tier") is not None and not isinstance(data["requested_tier"], str):
        data["requested_tier"] = dto.HotSwapTier(data["requested_tier"])
    if "state_compatibility" in data:
        data["state_compatibility"] = dto.StateCompatibility(data["state_compatibility"])
    if data.get("expected_ranks") is not None:
        data["expected_ranks"] = frozenset(data["expected_ranks"])
    if data.get("target_buckets") is not None:
        data["target_buckets"] = tuple(data["target_buckets"])
    return dto.PatchIntent(**data)


@cache
def _schema(cls):
    return get_type_hints(cls)


def from_wire(data, cls):
    """Rebuild local dataclasses, checking containers before iterating them."""
    if cls is Any:
        return data
    origin = get_origin(cls)
    args = get_args(cls)
    if data is None:
        if cls is type(None) or type(None) in args:
            return None
        raise TypeError(f"missing {cls} payload")
    if origin in (UnionType, Union):
        for member in args:
            if member is not type(None):
                try:
                    return from_wire(data, member)
                except (TypeError, ValueError):
                    pass
        raise TypeError(f"invalid {cls} payload")
    if origin in (tuple, frozenset, list) or cls in (tuple, list):
        if not isinstance(data, (list, tuple)):
            raise TypeError("expected wire array")
        if origin is tuple and args and args[-1] is not Ellipsis:
            return tuple(from_wire(v, t) for v, t in zip(data, args, strict=True))
        return (origin or cls)(from_wire(v, args[0] if args else Any) for v in data)
    if origin is dict:
        if not isinstance(data, dict):
            raise TypeError("expected wire mapping")
        return {from_wire(k, args[0]): from_wire(v, args[1]) for k, v in data.items()}
    if is_dataclass(cls):
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise TypeError(f"invalid {cls.__name__} payload")
        schema = _schema(cls)
        obj = cls(**{k: from_wire(v, schema[k]) for k, v in data.items() if k in schema})
        extra = data.keys() - schema.keys()
        if extra:
            derived = _telemetry(obj)
            for name in extra:
                if name not in derived:
                    raise TypeError(f"unknown {cls.__name__} field {name}")
                expected = derived[name]
                if type(data[name]) is not type(expected) or data[name] != expected:
                    raise ValueError(f"inconsistent {name}")
        return obj
    if isinstance(cls, type) and issubclass(cls, Enum):
        if issubclass(cls, IntEnum) and isinstance(data, bool):
            raise TypeError("boolean is not an integer enum value")
        return cls(data)
    if origin is Literal and data not in args:
        raise ValueError("unexpected wire literal")
    if (
        cls in (bool, int, str, float)
        and type(data) is not cls
        and not (cls is float and type(data) is int)
    ):
        raise TypeError(f"expected {cls.__name__}")
    return data


def _unpack_row(data, cls):
    return from_wire(data, cls)


def _unpack_plan(data):
    return from_wire(data, dto.PlanResult)
