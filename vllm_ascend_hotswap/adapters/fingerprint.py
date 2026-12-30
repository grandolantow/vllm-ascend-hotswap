"""Content identity shared by compiled regions and the isolated build cache."""

import dataclasses
from enum import Enum
from functools import partial
import inspect
import logging
import pathlib
import tempfile
import typing
import _thread
import re
from types import CellType, CodeType, FunctionType, GenericAlias, MappingProxyType, MethodType, ModuleType, UnionType
import weakref
from ..core.types import ConsistencyError, digest


def binding_digest(staged):
    """Hash the edited definitions, independent of which consumers imported aliases."""
    edits = []
    for item in staged:
        for symbol, index in item.symbols:
            value = item.changes[index][2]
            edits.append((symbol, Semantic()(getattr(value, "__func__", value))))
    return digest(sorted(edits, key=lambda pair: pair[0]))


def region(domain, key, sha):
    return dict(domain=domain, schema_version=1, region_key=str(key), sha256=sha)


def comparable(before, after):
    return bool(
        before
        and before.keys() == after.keys()
        and all(a.get("sha256") != b.get("sha256") or
                ("implementation_sha256" in a)==("implementation_sha256" in b)
                for k,a in before.items() for b in (after[k],) if isinstance(a,dict) and isinstance(b,dict))
        and all(
            isinstance(v, dict)
            and set(v) in ({"domain","schema_version","region_key","sha256"}, {"domain","schema_version","region_key","sha256","implementation_sha256"})
            and ("implementation_sha256" not in v or re.fullmatch("[a-f0-9]{64}",v["implementation_sha256"]))
            and v.get("domain") == "fx_ir"
            and v.get("region_key") == str(k)
            and v.get("schema_version") == 1
            and re.fullmatch("[a-f0-9]{64}", v.get("sha256", ""))
            for table in (before, after)
            for k, v in table.items()
        )
    )


def global_names(code):
    yield from code.co_names
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from global_names(constant)


def callable_code(fn):
    seen = set()
    while id(fn) not in seen:
        seen.add(id(fn))
        if isinstance(fn, (classmethod, staticmethod, MethodType)):
            fn = fn.__func__
        elif type(fn).__name__ in ("JITFunction", "Autotuner", "Heuristics"):
            fn = fn.fn
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__
        else:
            return getattr(fn, "__code__", None)


def stable_path(path):
    value = path.as_posix()
    # Preserve relative names and real weight paths. Remove the per-user macOS
    # temp root and the first ephemeral directory under a temp root.
    value = re.sub(r"^/(?:private/)?var/folders/[^/]+/[^/]+(?:/[TC])?(?=/|$)", "/tmp", value)
    for base in (tempfile.gettempdir(), "/private/tmp", "/tmp"):
        if value == base:
            return "<tmp>"
        if value.startswith(base + "/"):
            tail = value[len(base) + 1:].split("/")
            return "<tmp>/" + "/".join(tail[1:] if len(tail) > 1 else tail)
    return value


class Semantic:
    def cell(self, cell):
        try:
            value = cell.cell_contents
        except ValueError:
            return ("empty_cell",)
        return self(value)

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
        if isinstance(x, logging.Logger):
            return ("logger", x.name, x.getEffectiveLevel())
        if isinstance(x, (_thread.RLock, _thread.LockType)):
            return ("lock", name)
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
        if isinstance(x, pathlib.PurePath):
            return ("path", name, stable_path(x))
        if isinstance(x, re.Pattern):
            return ("regex", self(x.pattern), x.flags)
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
        if cls.__module__.startswith(("torch.", "torch_npu.")) and name in ("Event", "Stream"):
            return (cls.__module__, cls.__qualname__)
        if cls.__module__.startswith("torch.distributed") and name == "ProcessGroup":
            return (
                "ProcessGroup",
                getattr(x, "group_name", ""),
                x.rank() if callable(getattr(x, "rank", None)) else None,
                x.size() if callable(getattr(x, "size", None)) else None,
            )
        if cls.__module__ == "torch.library" and name == "Library":
            return ("torch_library", getattr(x, "ns", ""), getattr(x, "kind", ""))
        if id(x) in self.seen:
            return ("ref", self.seen[id(x)][0])
        self.seen[id(x)] = (len(self.seen), x)
        if isinstance(x, CellType):
            return ("cell", self.cell(x))
        if isinstance(x, set):
            return ("set", sorted((self(v) for v in x), key=repr))
        if isinstance(x, MappingProxyType):
            return ("mappingproxy", sorted(((self(k), self(v)) for k, v in x.items()), key=repr))
        if isinstance(x, weakref.ReferenceType):
            return ("weakref", self(x()))
        if isinstance(x, (GenericAlias, UnionType)) or cls.__module__ == "typing":
            origin = typing.get_origin(x)
            attrs = [
                (k, self(getattr(x, k)))
                for k in (
                    "__name__",
                    "_name",
                    "__bound__",
                    "__constraints__",
                    "__covariant__",
                    "__contravariant__",
                    "__infer_variance__",
                    "__default__",
                    "__forward_arg__",
                    "__forward_module__",
                    "__supertype__",
                )
                if hasattr(x, k)
            ]
            if origin is None and not attrs:
                raise ConsistencyError(f"opaque typing operand {name}")
            return ("typing", cls.__qualname__, self(origin), self(typing.get_args(x)), attrs)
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
                [self.cell(c) for c in x.__closure__ or ()],
                [(k, self(x.__globals__[k])) for k in dict.fromkeys(global_names(x.__code__)) if k in x.__globals__],
            )
        if isinstance(x, MethodType):
            return ("method", self(x.__func__), self(x.__self__))
        if isinstance(x, partial):
            return ("partial", self(x.func), self(x.args), self(x.keywords))
        if isinstance(x, (staticmethod, classmethod)):
            return (name, self(x.__func__))
        if isinstance(x, property):
            return ("property", self(x.fget), self(x.fset), self(x.fdel))
        if name == "_lru_cache_wrapper" and hasattr(x, "__wrapped__"):
            return ("lru_cache", self(x.__wrapped__))
        if name in ("JITFunction", "Autotuner", "Heuristics"):
            return (name, self(x.fn), self(getattr(x, "configs", None)), self(getattr(x, "values", None)), self(getattr(x, "key", None)))
        if dataclasses.is_dataclass(x) and not isinstance(x, type) and not cls.__module__.startswith("torch"):
            return (
                "dataclass",
                cls.__module__,
                cls.__qualname__,
                [(f.name, self(getattr(x, f.name))) for f in dataclasses.fields(x)],
            )
        if (
            hasattr(x, "__dict__")
            and (vars(x) or cls.__repr__ is object.__repr__)
            and not cls.__module__.startswith("torch")
        ):
            return (cls.__module__, cls.__qualname__, self(vars(x)))
        if not cls.__module__.startswith("torch") and any(hasattr(b, "__slots__") for b in cls.__mro__):
            slot_items = []
            for base in cls.__mro__:
                slots = getattr(base, "__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for slot in slots:
                    if slot not in ("__dict__", "__weakref__") and hasattr(x, slot):
                        slot_items.append((slot, self(getattr(x, slot))))
            if slot_items:
                return ("slots", cls.__module__, cls.__qualname__, slot_items)
        if cls.__module__ in ("dataclasses", "inspect", "abc", "_abc", "contextlib"):
            # Only accept identifiable singletons. Opaque instances with the
            # same type may have different semantics and address-bearing reprs.
            module = inspect.getmodule(cls)
            names = sorted(k for k, v in vars(module).items() if v is x) if module else []
            if names:
                return ("stdlib_obj", cls.__module__, cls.__qualname__, names)
        if cls.__module__.startswith("torch") and hasattr(x, "__name__"):
            return (cls.__module__, name, x.__name__)
        raise ConsistencyError(f"opaque compiler operand {cls.__module__}.{name}")


def cache_key(code, config, rank):
    return digest([1, digest(code), digest(config), rank])
