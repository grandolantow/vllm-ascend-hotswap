"""Reference inventory. Measure in the original frame, retaining only locations and IDs."""

import functools
import gc
import sys
import types

from .types import ConsistencyError


def _escapes(value, targets, seen):
    if id(value) in targets:
        return True
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, types.MethodType):
        return _escapes(value.__func__, targets, seen)
    if isinstance(value, functools.partial):
        children = (value.func, *value.args, *value.keywords.values())
    elif isinstance(value, types.FunctionType):
        children = list(value.__defaults__ or ()) + list((value.__kwdefaults__ or {}).values())
        for cell in value.__closure__ or ():
            try:
                children.append(cell.cell_contents)
            except ValueError:
                pass
    elif isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (tuple, list)):
        children = value
    else:
        return False
    return any(_escapes(child, targets, seen) for child in children)


class EscapedReferenceError(ConsistencyError):
    def __init__(self, reason):
        super().__init__(
            "ESCAPED_REFERENCE_DETECTED: " + reason, needs_cold_restart=True, server_untouched=True
        )


def scan_references(
    owner, key, instances=(), *, engine_modules=None, rebind_module_aliases=False, deferred_checks=None
):
    """Return locations only. Never retain a target in the inventory itself."""
    instances = tuple(instances)
    old = vars(owner)[key]
    if isinstance(old, (functools.cached_property, functools._lru_cache_wrapper)):
        raise EscapedReferenceError("cached wrapper")
    if isinstance(old, (staticmethod, classmethod, property)):
        if deferred_checks is None and sys.getrefcount(old) != 3:
            raise EscapedReferenceError("descriptor")
        old = old.fget if isinstance(old, property) else old.__func__
    if not callable(old) or isinstance(old, type):
        return [], []
    aliases, forwards = [], []
    # Pass A includes permanent-generation objects. Scan module dictionaries
    # by identity only. Closure/container traversal is covered by passes B/C.
    mods = {
        id(m): m
        for m in (*sys.modules.copy().values(), *(engine_modules or ()))
        if isinstance(m, types.ModuleType)
    }
    if isinstance(owner, types.ModuleType):
        mods[id(owner)] = owner
    for mod in mods.values():
        for name, value in tuple(vars(mod).items()):
            if value is old and (mod is not owner or name != key):
                if not rebind_module_aliases or not isinstance(owner, types.ModuleType):
                    raise EscapedReferenceError("module alias " + name)
                aliases.append((mod, name))
    value = None
    if isinstance(owner, type):
        children = list(owner.__subclasses__())
        seen = set()
        while children:
            cls = children.pop()
            if cls in seen:
                continue
            seen.add(cls)
            children.extend(cls.__subclasses__())
            for v in vars(cls).values():
                if v is old:
                    raise EscapedReferenceError("subclass alias")
    for inst in {id(i): i for i in instances if i is not None}.values():
        for name in getattr(inst, "__dict__", {}):
            value = vars(inst)[name]
            if value is old:
                raise EscapedReferenceError("instance alias")
            if isinstance(value, types.MethodType) and value.__func__ is old:
                if (
                    name != "_forward_method"
                    or value.__self__ is not inst
                    or (deferred_checks is None and sys.getrefcount(value) != 3)
                ):
                    raise EscapedReferenceError("escaped bound method")
                forwards.append((inst, key))
    value = None
    if deferred_checks is not None:
        # Dynamo retains compiled functions until reset. Keep locations and IDs only.
        expected = [(id(o), k) for o, k in (*aliases, *forwards)]
        original_id = id(vars(owner)[key])

        def recheck(*, inventory_only=False):
            try:
                verify_bindings(inventory_only)
            except BaseException as exc:
                # The deferred scan runs after the compiler has been reset.
                exc.server_untouched = False
                raise

        def verify_bindings(inventory_only):
            new_aliases, new_methods = scan_references(
                owner,
                key,
                instances,
                engine_modules=engine_modules,
                rebind_module_aliases=rebind_module_aliases,
                deferred_checks=[] if inventory_only else None,
            )
            if (
                id(vars(owner)[key]) != original_id
                or [(id(o), k) for o, k in (*new_aliases, *new_methods)] != expected
            ):
                raise EscapedReferenceError("binding changed during compiler reset")

        deferred_checks.append(recheck)
        return aliases, forwards
    # B rejects visible immutable/indirect owners. C counts every direct
    # reference, including those hidden by gc.freeze or native registries.
    expected_count = 3 + len(aliases) + len(forwards)
    for attempt in range(2):
        unexpected = {
            type(r).__name__
            for r in gc.get_referrers(old)
            if not isinstance(
                r, (dict, types.MethodType, staticmethod, classmethod, property, types.CellType)
            )
        }
        # 'old' is one local (or cell), getrefcount adds one temporary.
        refcount = sys.getrefcount(old)
        if not unexpected and refcount == expected_count:
            return aliases, forwards
        if not attempt:
            # Retry after dropping unreachable cycles, without a full heap
            # collection on every successful scan. Frozen owners still count.
            gc.collect()
    reason = ",".join(sorted(unexpected)) or _unaccounted_refs(old, owner, key, aliases, forwards)
    raise EscapedReferenceError(
        f"{reason} (refcount={refcount}, expected={expected_count}, "
        f"aliases={len(aliases)}, forwards={len(forwards)})"
    )


def _unaccounted_refs(old, owner, key, aliases, forwards):
    # Only inspect after measuring. Never repr arbitrary values or dump frame locals.
    locations = {(id(vars(m)), name) for m, name in aliases}
    if isinstance(owner, types.ModuleType):
        locations.add((id(vars(owner)), key))
    methods = {id(inst._forward_method) for inst, _ in forwards}
    details = []
    for ref in gc.get_referrers(old):
        if isinstance(ref, dict):
            for name, value in tuple(dict.items(ref)):
                if value is old and (id(ref), name) not in locations:
                    label = name[:80] if type(name) is str else type(name).__name__
                    details.append(f"dict[{label}]")
        elif isinstance(ref, types.CellType):
            details.append("CellType")
        elif id(ref) not in methods:
            details.append(type(ref).__name__)
    return ", ".join(sorted(details)) or "unaccounted frozen or native owner"


def deferred_refs(obj, deferred_checks):
    # Existing Dynamo references are legitimate until reset. New owners
    # created by an initializer must still fail during prepare.
    if deferred_checks is None:
        return ()
    if isinstance(obj, (classmethod, staticmethod)):
        return sys.getrefcount(obj), sys.getrefcount(obj.__func__)
    if isinstance(obj, property):
        if obj.fget is None:
            return (sys.getrefcount(obj),)
        return sys.getrefcount(obj), sys.getrefcount(obj.fget)
    return (sys.getrefcount(obj),) if callable(obj) and not isinstance(obj, type) else ()


def inventory(aliases, methods):
    return tuple((id(o), k) for o, k in (*aliases, *methods))


def inventory_targets(module, paths, instances, engine_modules, deferred_checks, rebind_module_aliases):
    """Keep only locations and counts across isolation of the candidate namespace."""
    alias_map = {}
    scanned_targets = []

    forwards = []
    for path in sorted(paths):
        *parents, key = path.split(".")
        owner = module
        for part in parents:
            owner = vars(owner).get(part)
            if owner is None:
                break
        if owner is not None and key in vars(owner):
            aliases, methods = scan_references(
                owner,
                key,
                instances,
                engine_modules=engine_modules,
                deferred_checks=deferred_checks,
                rebind_module_aliases=rebind_module_aliases,
            )
            scanned_targets.append(
                (
                    owner,
                    key,
                    id(vars(owner)[key]),
                    inventory(aliases, methods),
                    deferred_refs(vars(owner)[key], deferred_checks),
                )
            )
            alias_map[id(owner), key] = aliases
            forwards.extend(methods)
    return alias_map, forwards, scanned_targets


def verify_inventory(scanned_targets, instances, engine_modules, deferred_checks, rebind_module_aliases):
    """Recheck immediately after execution, before the later full Dynamo-reset scan."""
    for owner, key, original_id, expected, counts in scanned_targets:
        if id(vars(owner).get(key)) != original_id:
            raise EscapedReferenceError("target changed during execution")
        aliases, methods = scan_references(
            owner,
            key,
            instances,
            engine_modules=engine_modules,
            # The pre-exec scan already scheduled the full post-Dynamo check.
            deferred_checks=[] if deferred_checks is not None else None,
            rebind_module_aliases=rebind_module_aliases,
        )
        if counts and any(
            a > b for a, b in zip(deferred_refs(vars(owner)[key], deferred_checks), counts)
        ):
            raise EscapedReferenceError("new reference during execution")
        if inventory(aliases, methods) != expected:
            raise EscapedReferenceError("binding changed during execution")
