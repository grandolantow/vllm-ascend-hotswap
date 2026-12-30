"""Transactional binding of reviewed, side-effect-free module definitions."""

import ast
import builtins
from importlib.util import resolve_name
import copy
import gc
import functools
import linecache
import sys
import types
import weakref
from collections import Counter
from contextlib import ExitStack

from .tiering import _definitions, analyze_python_ast_diff, imports_for
from .types import ConsistencyError, HotSwapError, digest


@functools.lru_cache(maxsize=64)
def compile_slot(source):
    return compile(source, "<slot-" + digest(source) + ">", "exec", dont_inherit=True)


def build_slot(source, **deps):
    ns = {}
    exec(compile_slot(source), ns)
    fn = ns["build"](deps)
    if not callable(fn):
        raise ConsistencyError("slot build must return a callable")
    return fn


def rehome_globals(value, stage_ns, live_ns, memo=None, cell_memo=None):
    """Clone staged functions, preserving recursive closures and the live __class__ cell."""
    memo = {} if memo is None else memo
    cells = {} if cell_memo is None else cell_memo

    def clone(obj):
        if id(obj) in memo:
            return memo[id(obj)]
        if isinstance(obj, functools._lru_cache_wrapper):
            _cold("ESCAPED_REFERENCE_DETECTED: immutable wrapper")
        if isinstance(obj, types.FunctionType) and (
            obj.__globals__ is stage_ns or hasattr(obj, "__wrapped__") or obj.__closure__
        ):
            closure = obj.__closure__ or ()
            fresh = []
            for cell in closure:
                if id(cell) not in cells:
                    cells[id(cell)] = types.CellType()
                    fresh.append(cell)
            fn = types.FunctionType(
                obj.__code__,
                live_ns if obj.__globals__ is stage_ns else obj.__globals__,
                obj.__name__,
                None,
                tuple(cells[id(c)] for c in closure) or None,
            )
            memo[id(obj)] = fn
            for cell in fresh:
                try:
                    item = cell.cell_contents
                except ValueError:
                    continue
                cells[id(cell)].cell_contents = clone(item)
            fn.__defaults__ = clone(obj.__defaults__)
            fn.__kwdefaults__ = clone(obj.__kwdefaults__)
            fn.__annotations__ = clone(obj.__annotations__)
            fn.__doc__, fn.__module__, fn.__qualname__ = obj.__doc__, obj.__module__, obj.__qualname__
            fn.__dict__.update(clone(vars(obj)))
            return fn
        if isinstance(obj, (staticmethod, classmethod)):
            result = type(obj)(clone(obj.__func__))
        elif isinstance(obj, property):
            result = property(clone(obj.fget), clone(obj.fset), clone(obj.fdel), obj.__doc__)
        elif isinstance(obj, functools.partial):
            result = functools.partial(clone(obj.func), *clone(obj.args), **clone(obj.keywords))
            result.__dict__.update(clone(vars(obj)))
        elif isinstance(obj, functools.cached_property):
            result = functools.cached_property(clone(obj.func))
        elif type(obj).__name__ in ("JITFunction", "Autotuner", "Heuristics") and hasattr(obj, "fn"):
            result = copy.copy(obj)
            memo[id(obj)] = result
            result.fn = clone(obj.fn)
            for k in ("cache", "device_caches"):
                if hasattr(result, k):
                    cache = copy.copy(getattr(result, k))
                    cache.clear()
                    setattr(result, k, cache)
            if hasattr(result, "best_config"):
                result.best_config = None
        elif type(obj) in (dict, list):
            result = type(obj)()
            memo[id(obj)] = result
            if isinstance(obj, dict):
                result.update((k, clone(v)) for k, v in obj.items())
            else:
                result.extend(map(clone, obj))
        elif isinstance(obj, tuple):
            result = tuple(map(clone, obj))
        else:
            return obj
        memo[id(obj)] = result
        return result

    return clone(value)


class CallCounters:
    def __init__(self, capturing=lambda: False):
        self.capturing = capturing
        self.capture_call_counts = Counter()
        self.infer_call_counts = Counter()
        self.eager_call_counts = Counter()
        self.stream_state_unknown = False
        self.bound = []
        self.instances = []

    def wrap(self, fn, name):
        @functools.wraps(fn)
        def counted(*a, **kw):
            try:
                capturing = self.capturing()
            except RuntimeError:
                capturing = None
            if capturing is True:
                self.capture_call_counts[name] += 1
            elif capturing is False:
                self.infer_call_counts[name] += 1
                self.eager_call_counts[name] += 1
            else:
                self.stream_state_unknown = True
            return fn(*a, **kw)

        counted._hybridrsi_counted = True
        return counted

    def freeze_stats(self):
        disable_call_counters(self)


def disable_call_counters(counters):
    for owner, key, wrapper, original in reversed(counters.bound):
        if vars(owner).get(key) is wrapper:
            setattr(owner, key, original)
    for instance, key in counters.instances:
        setattr(instance, "_forward_method", getattr(instance, key))
        if getattr(instance._forward_method, "_hybridrsi_counted", False):
            raise ConsistencyError("live counter remains")
    counters.bound.clear()
    counters.instances.clear()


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


_METADATA = {
    "__module__",
    "__doc__",
    "__qualname__",
    "__dict__",
    "__weakref__",
    "__annotations__",
    "__classcell__",
    "__firstlineno__",
    "__static_attributes__",
}


def _cold(reason):
    raise ConsistencyError(reason, needs_cold_restart=True, server_untouched=True)


_DELETE = object()


def _counted(value, counters):
    def wrap(fn):
        return counters.wrap(fn, f"{fn.__module__}.{fn.__qualname__}")

    if isinstance(value, types.FunctionType):
        return wrap(value)
    if isinstance(value, (staticmethod, classmethod)):
        return type(value)(wrap(value.__func__))
    if isinstance(value, property) and value.fget:
        return value.getter(wrap(value.fget))
    return value


class StagedBindings:
    def __init__(self, changes, instances, counters, source, filename):
        self.changes = changes
        self.instances = instances
        self.counters = counters
        self.source, self.filename = source, filename

    def activate(self):
        with ExitStack() as undo:
            if self.counters:
                sizes = len(self.counters.bound), len(self.counters.instances)

                def truncate():
                    del self.counters.bound[sizes[0] :]
                    del self.counters.instances[sizes[1] :]

                undo.callback(truncate)
            for owner, key, value in self.changes:
                old = vars(owner)
                if key in old:
                    undo.callback(setattr, owner, key, old[key])
                else:
                    undo.callback(delattr, owner, key)
                if value is _DELETE:
                    delattr(owner, key)
                    continue
                if self.counters:
                    wrapped = _counted(value, self.counters)
                    if wrapped is not value:
                        self.counters.bound.append((owner, key, wrapped, value))
                    value = wrapped
                setattr(owner, key, value)
            for inst, key in self.instances:
                undo.callback(setattr, inst, "_forward_method", inst._forward_method)
                inst._forward_method = getattr(inst, key)
                if self.counters:
                    self.counters.instances.append((inst, key))
            return undo.pop_all().close


_source_users = Counter()


def _release_source(filename):
    _source_users[filename] -= 1
    if not _source_users[filename]:
        del _source_users[filename]
        linecache.cache.pop(filename, None)


def _guard_registrations(stack, live_ns=None):
    # Re-execution is isolated. The registry must keep the original class identities.
    def register(cls, name=None, *args, **kwargs):
        explicit = name if isinstance(name, str) else None

        def decorate(subcls):
            stamped = explicit
            old = (live_ns or {}).get(subcls.__name__)
            if stamped is None and isinstance(old, type):
                stamped = vars(old).get("name")
            if isinstance(stamped, str) and "name" not in vars(subcls):
                subcls.name = stamped
            return subcls

        return decorate(name) if isinstance(name, type) else decorate

    registry = sys.modules.get("vllm.model_executor.custom_op")
    for name in ("CustomOp", "PluggableLayer"):
        cls = getattr(registry, name, None)
        if cls is not None:
            for key in ("register", "register_oot"):
                if key in vars(cls):
                    stack.callback(setattr, cls, key, vars(cls)[key])
                    setattr(cls, key, classmethod(register))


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


def patch_tree(patch):
    """Only existing dispatcher registrations may be omitted, never replayed."""
    old, new = map(ast.parse, (patch.original_source, patch.new_source))

    def registration(stmt):
        return (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func).split(".")[-1] in (
                "direct_register_custom_op", "register_custom_op", "custom_op",
                "register_fake", "register_kernel", "register_dispatch",
            )
        )

    original = [ast.dump(n) for n in old.body if registration(n)]
    if original != [ast.dump(n) for n in new.body if registration(n)]:
        _cold("dispatcher registration changed")
    new.body = [n for n in new.body if not registration(n)]
    _reject_top_level_imperatives(new)
    return new


def _reject_top_level_imperatives(source):
    # Allow declaration-only import guards (TYPE_CHECKING, optional dependencies).
    # Initializers, decorators and class bodies still require a post-exec scan.
    def declarations(body):
        for node in body:
            if isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Pass,
                ),
            ):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str) or node.value.value is Ellipsis:
                    continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if not any(
                    isinstance(n, (ast.Attribute, ast.Subscript))
                    for target in targets
                    for n in ast.walk(target)
                ):
                    continue
            if isinstance(node, ast.If) and not any(
                isinstance(n, (ast.Call, ast.NamedExpr, ast.comprehension)) for n in ast.walk(node.test)
            ):
                declarations(node.body)
                declarations(node.orelse)
                continue
            if isinstance(node, ast.Try):
                for handler in node.handlers:
                    if handler.type and any(
                        not isinstance(n, (ast.Name, ast.Attribute, ast.Tuple, ast.Load))
                        for n in ast.walk(handler.type)
                    ):
                        _cold("top-level imperative exception handler")
                    declarations(handler.body)
                declarations(node.body)
                declarations(node.orelse)
                declarations(node.finalbody)
                continue
            _cold(f"top-level imperative statement ({type(node).__name__}) not allowed in hot patch")

    declarations((ast.parse(source) if isinstance(source, str) else source).body)


def stage_modules(patches, *, deletions=(), **options):
    """Execute dependency-first against private import views. Never publish via sys.modules."""
    views, staged = {}, []
    pending = {p.module_name: p for p in patches}
    if len(pending) != len(patches):
        _cold("duplicate candidate module")

    def view(name):
        if name not in views:
            obj = views[name] = types.ModuleType(name)
            vars(obj).update(vars(sys.modules[name]))
            parent, _, key = name.rpartition(".")
            if parent and parent in sys.modules:
                setattr(view(parent), key, obj)
        return views[name]

    def candidate_import(name, globals=None, locals=None, fromlist=(), level=0):
        absolute = resolve_name("."*level + name, globals["__package__"]) if level else name
        root = absolute if fromlist else absolute.split(".")[0]
        if absolute in views:
            return views[root]
        return builtins.__import__(name, globals, locals, fromlist, level)

    while pending:
        # Ordinary mutually recursive functions resolve through the live dictionaries
        # after atomic activation. Stage providers of imported defaults first.
        def unresolved(p):
            return sum(any(dep == name or dep.startswith(name+".") for name in pending)
                       for dep in imports_for(p).values())
        patch = min(pending.values(), key=unresolved)
        name = patch.module_name
        pending.pop(name)
        item = stage_module_patch(sys.modules[name], patch,
            allowed_deletions=tuple(k.removeprefix(name+".") for k in deletions if k.startswith(name+".")),
            import_hook=candidate_import if views else None, **options)
        staged.append(item)
        if pending:
            for owner, key, value in item.changes:
                if owner is sys.modules[name]:
                    setattr(view(name), key, value)
    return staged


def stage_module_patch(
    module,
    patch,
    *,
    instances=(),
    counters=None,
    engine_modules=None,
    allowed_deletions=(),
    import_hook=None,
    rebind_module_aliases=False,
    deferred_checks=None,
):
    changed, removed, startup = analyze_python_ast_diff(patch.original_source, patch.new_source)
    if removed - set(allowed_deletions) or startup:
        _cold(f"deleted members or initialization change: {sorted(removed)}")
    tree = patch_tree(patch)
    live = vars(module)
    instances = tuple(instances)
    alias_map = {}
    engine_modules = tuple(engine_modules or ())
    scanned_targets = []

    def deferred_refs(obj):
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

    forwards = []
    for path in sorted(changed | removed):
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
                    deferred_refs(vars(owner)[key]),
                )
            )
            alias_map[id(owner), key] = aliases
            forwards.extend(methods)
    filename = "<hot_sources/" + digest(patch.new_source) + ".py>"
    code = compile(tree, filename, "exec", dont_inherit=True)

    def execute():
        # Keep the namespace, edits and loop temporaries out of the refcount scan.
        ns = live.copy()
        if import_hook:
            ns["__builtins__"] = dict(vars(builtins), __import__=import_hook)
        deletions = []
        for path in sorted(removed):
            *parents, key = path.split(".")
            owner = module
            for parent in parents:
                owner = vars(owner)[parent]
            if key not in vars(owner):
                _cold("missing rollback member: " + path)
            if owner is module:
                ns.pop(key)
            deletions.append((owner, key, _DELETE))
        linecache.cache[filename] = (
            len(patch.new_source),
            None,
            patch.new_source.splitlines(True),
            filename,
        )
        _source_users[filename] += 1
        try:
            with ExitStack() as guards:
                _guard_registrations(guards, live)
                exec(code, ns)
        finally:
            _release_source(filename)
        memo, cells, edits = {}, {}, deletions

        orig_defs = _definitions(patch.original_source)

        def classes(old, new, prefix):
            memo[id(new)] = old
            missing = vars(old).keys() - vars(new).keys() - _METADATA
            if (
                "name" in missing
                and isinstance(vars(old)["name"], str)
                and prefix + "name" not in orig_defs
            ):
                missing.remove("name")
            if any(prefix + key not in removed for key in missing):
                _cold(f"deleted class member: {missing}")
            for key, val in vars(new).items():
                if key in _METADATA:
                    continue
                if isinstance(val, type) and key in vars(old) and val.__module__ == module.__name__:
                    classes(vars(old)[key], val, prefix + key + ".")
                elif prefix + key in changed:
                    edits.append((old, key, val))

        for key, value in ns.items():
            if (
                isinstance(value, type)
                and value is not live.get(key)
                and key in live
                and value.__module__ == module.__name__
            ):
                classes(live[key], value, key + ".")
            elif key in changed:
                if import_hook and isinstance(value, types.ModuleType):
                    value = sys.modules.get(value.__name__, value)
                edits.append((module, key, value))
        changes, symbols = [], []
        for o, k, v in edits:
            new = rehome_globals(v, ns, live, memo, cells)
            owner = module.__name__ if o is module else module.__name__ + "." + o.__qualname__
            symbols.append((owner + "." + k, len(changes)))
            changes.append((o, k, new))
            changes.extend((m, name, new) for m, name in alias_map.get((id(o), k), ()))
        for fn in memo.values():
            if isinstance(fn, types.FunctionType) and fn.__code__.co_filename == filename:
                linecache.cache.setdefault(
                    filename, (len(patch.new_source), None, patch.new_source.splitlines(True), filename)
                )
                _source_users[filename] += 1
                weakref.finalize(fn, _release_source, filename)
        ns.clear()
        edits.clear()
        memo.clear()
        cells.clear()
        return changes, symbols

    try:
        changes, symbols = execute()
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
            if counts and any(a > b for a, b in zip(deferred_refs(vars(owner)[key]), counts)):
                raise EscapedReferenceError("new reference during execution")
            if inventory(aliases, methods) != expected:
                raise EscapedReferenceError("binding changed during execution")
        result = StagedBindings(changes, forwards, counters, patch.new_source, filename)
        result.symbols = symbols
        return result
    except BaseException as exc:
        # Initializers can mutate live objects even when they raise. Preserve
        # diagnostic and fencing exceptions, convert other failures to negative votes.
        exc.server_untouched = False
        if isinstance(exc, Exception) and not isinstance(exc, (HotSwapError, NameError, OSError)):
            raise ConsistencyError(f"patch staging failed during execution: {exc}") from exc
        raise


class HotBinder:
    def __init__(self):
        self._active_tx_id = None
        self.undo = ExitStack()
        self.journals = {}
        self.rollback_of = None

    def inverse(self, version, counters=None, *, deferred_checks=None):
        if version not in self.journals:
            _cold("missing binding journal")
        changes, methods, bound = self.journals[version]
        locations = {(id(o), k) for o, k, _ in changes}
        for owner, key, _ in changes:
            if key in vars(owner):
                aliases, _ = scan_references(
                    owner,
                    key,
                    [m for m, _ in methods],
                    rebind_module_aliases=True,
                    deferred_checks=deferred_checks,
                )
                if any((id(o), k) not in locations for o, k in aliases):
                    raise EscapedReferenceError("new alias outside the rollback journal")
        self.rollback_of = version
        return StagedBindings(changes, methods, counters, "", "")

    def prepare(self, tx_id, staged):
        if self._active_tx_id is not None:
            raise ConsistencyError("transaction_already_pending", server_untouched=True)
        items = list(staged)
        locations = {}
        for item in items:
            for owner, key, value in item.changes:
                location = (id(owner), key)
                if location in locations and locations[location] is not value:
                    _cold("conflicting candidate aliases: " + key)
                locations[location] = value
        self.staged = items
        self.previous = (
            [(o, k, vars(o).get(k, _DELETE)) for item in self.staged for o, k, _ in item.changes],
            [pair for item in self.staged for pair in item.instances],
            [(inst, inst._forward_method) for item in self.staged for inst, _ in item.instances],
        )
        self._active_tx_id = tx_id

    def activate(self, tx_id):
        if self._active_tx_id != tx_id or self.staged is None:
            raise ConsistencyError("transaction_already_pending", server_untouched=True)
        try:
            for item in self.staged:
                self.undo.callback(item.activate())
            self.staged = None
        except BaseException:
            self.finish(tx_id, False)
            raise

    def finish(self, tx_id, commit, version=None):
        if self._active_tx_id != tx_id:
            raise ConsistencyError("wrong transaction")
        if commit:
            self.undo.pop_all()
            if self.rollback_of:
                _, _, bound = self.journals.pop(self.rollback_of)
                for inst, original in bound:
                    if inst._forward_method.__func__ is not original.__func__:
                        raise ConsistencyError("unexpected rolled back forward method")
                    inst._forward_method = original
            elif self.previous[0]:
                self.journals[version or tx_id] = self.previous
        else:
            self.undo.close()
        self.previous = self.rollback_of = self.staged = self._active_tx_id = None
