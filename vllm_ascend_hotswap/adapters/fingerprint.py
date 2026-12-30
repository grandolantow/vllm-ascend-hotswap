"""Content identity shared by compiled regions and the isolated build cache."""

from enum import Enum
from functools import partial
import inspect
import re
from types import CodeType, FunctionType, MethodType, ModuleType
from ..core.types import ConsistencyError, digest


def region(domain, key, sha):
    return dict(domain=domain, schema_version=1, region_key=str(key), sha256=sha)


def comparable(before, after):
    return bool(
        before
        and before.keys() == after.keys()
        and all(
            isinstance(v, dict)
            and v.get("domain") == "fx_ir"
            and v.get("region_key") == str(k)
            and v.get("schema_version") == 1
            and re.fullmatch("[a-f0-9]{64}", v.get("sha256", ""))
            for table in (before, after)
            for k, v in table.items()
        )
    )


class Semantic:
    def __init__(self):
        self.seen = {}
        self.symbols = {}

    def symbol(self, m):
        return self.symbols.setdefault(m[0], f"{m[0][0]}_{len(self.symbols)}")

    def __call__(self, x):
        cls = type(x)
        name = cls.__name__
        if cls in (str, int, bool, float, bytes, complex, type(None)) or x is Ellipsis:
            return repr(x)
        if name in ("SymInt", "SymFloat", "SymBool") or cls.__module__.startswith("sympy."):
            return (name, re.sub(r"\b[suf]\d+\b", self.symbol, str(x)))
        if isinstance(x, Enum):
            return (cls.__module__, cls.__qualname__, x.name)
        if isinstance(x, ModuleType):
            return ("module", x.__name__)
        if isinstance(x, type):
            return ("class", x.__module__, x.__qualname__)
        if isinstance(x, CodeType):
            return (
                x.co_code.hex(),
                x.co_names,
                x.co_varnames,
                x.co_freevars,
                x.co_cellvars,
                x.co_argcount,
                x.co_posonlyargcount,
                x.co_kwonlyargcount,
                x.co_flags,
                x.co_exceptiontable.hex(),
                [self(c) for c in x.co_consts],
            )
        if isinstance(x, slice):
            return ("slice", self(x.start), self(x.stop), self(x.step))
        if isinstance(x, tuple):
            return (name, [self(v) for v in x])
        if isinstance(x, frozenset):
            return sorted((self(v) for v in x), key=repr)
        if inspect.isbuiltin(x) or inspect.ismethoddescriptor(x):
            return (getattr(x, "__module__", None), x.__qualname__)
        if cls.__module__.startswith("torch") and name in (
            "OpOverload",
            "OpOverloadPacket",
            "dtype",
            "device",
            "layout",
            "memory_format",
            "HigherOrderOperator",
            "Tag",
            "DispatchKey",
        ):
            return (name, str(x))
        if id(x) in self.seen:
            return ("ref", self.seen[id(x)][0])
        self.seen[id(x)] = (len(self.seen), x)
        if cls is object:
            return ("object", len(self.seen) - 1)
        if isinstance(x, list):
            return ("list", [self(v) for v in x])
        if isinstance(x, dict):
            return ("dict", [(self(k), self(v)) for k, v in x.items()])
        if isinstance(x, FunctionType):
            return (
                "function",
                x.__module__,
                x.__qualname__,
                self(x.__code__),
                self(x.__defaults__),
                self(x.__kwdefaults__),
                [self(c.cell_contents) for c in x.__closure__ or ()],
                [(k, self(x.__globals__[k])) for k in x.__code__.co_names if k in x.__globals__],
            )
        if isinstance(x, MethodType):
            return ("method", self(x.__func__), self(x.__self__))
        if isinstance(x, partial):
            return ("partial", self(x.func), self(x.args), self(x.keywords))
        if name in ("JITFunction", "Autotuner", "Heuristics"):
            return (name, self(x.fn), self(getattr(x, "configs", None)), self(getattr(x, "values", None)))
        if (
            hasattr(x, "__dict__")
            and (vars(x) or cls.__repr__ is object.__repr__)
            and not cls.__module__.startswith("torch")
        ):
            return (cls.__module__, cls.__qualname__, self(vars(x)))
        if cls.__module__.startswith("torch") and hasattr(x, "__name__"):
            return (cls.__module__, name, x.__name__)
        raise ConsistencyError(f"opaque compiler operand {cls.__module__}.{name}")


def cache_key(code, config, rank):
    return digest([1, digest(code), digest(config), rank])
