"""Transaction-scoped staging, activation and reversible marker installation."""

import hashlib
import marshal
import sys
from dataclasses import dataclass
from types import MethodType, ModuleType
from typing import Callable

from ..core.binding import build_slot, guard_registries, stage_modules
from ..core.types import ConsistencyError, digest
from .compiler import NativeCompilerCacheHook
from .fingerprint import Semantic, binding_digest, callable_code
from .markers import ROUTES, KernelLaunch
from .native import native_binding, native_locations
from .targets import TargetResolver, python_slots


def slot_digest(slots):
    """Hash the installed code objects independently of the requested manifest and graph map."""
    return digest(
        {key: hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest() for key, fn in slots.items()}
    )


def guard_registrations(stack, live_ns):
    registry = sys.modules.get("vllm.model_executor.custom_op")
    guard_registries(
        stack, live_ns, (getattr(registry, name, None) for name in ("CustomOp", "PluggableLayer"))
    )


def stage_python(patches, instances, **options):
    return stage_modules(
        patches,
        instances=instances,
        registration_guard=guard_registrations,
        rebind_module_aliases=True,
        **options,
    )


@dataclass
class MarkerInjector:
    targets: TargetResolver
    binder: object
    compiled: bool
    clean: bool
    patches: tuple
    touch: Callable
    edited_fused_norm: Callable
    stats: object = None

    def patch_target(self, stack, symbols, native_symbols=()):
        for slot, symbol in python_slots(symbols, native_symbols).items():
            self.patch_one(stack, symbol, slot)

    def patch_one(self, stack, symbol, slot):
        owner, key = self.targets.resolve(symbol)
        raw = vars(owner)[key]
        descriptor = type(raw) if isinstance(raw, (staticmethod, classmethod)) else None
        fn = raw.__func__ if descriptor else raw
        groups = []
        if isinstance(owner, type) and not descriptor:
            groups = self.targets.operator_groups(owner)
            if not groups:
                raise ConsistencyError("missing live operator")
        instances = [row for group in groups for row in group]
        if not callable(fn) and not hasattr(fn, "__getitem__"):
            raise ConsistencyError("non-callable target")

        input_norm = key == "forward_oot" and getattr(owner, "__name__", "") in (
            "AscendRMSNorm",
            "AscendGemmaRMSNorm",
        )

        fused = False
        if input_norm:
            import inspect

            sig = inspect.signature(fn)
            params = list(sig.parameters)
            residual_arg = sig.parameters.get("residual")
            if (
                not params
                or params[0] != "self"
                or any(p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) for p in sig.parameters.values())
            ):
                raise ConsistencyError("ambiguous norm signature")
            fused = self.edited_fused_norm(self.patches)
            if fused and residual_arg is None:
                raise ConsistencyError("missing fused norm residual")
            position = params.index("residual") if residual_arg else -1
            default = residual_arg.default if residual_arg else None
            compiling = getattr(
                getattr(sys.modules.get("torch"), "compiler", None), "is_compiling", lambda: False
            )

        selected, draft = self.targets.representatives(groups, input_norm=input_norm, fused=fused)
        compiled = self.compiled
        if compiled and self.clean:
            return
        mark_op = self.touch() if compiled else None

        def mark(index=slot):
            if mark_op is not None:
                mark_op(index)
            else:
                if not self.clean and index in ROUTES:
                    ROUTES[index].add_(1)
                if self.stats.capturing():
                    self.stats.capture_call_counts[symbol if index == slot else "draft:" + symbol] += 1

        def marked(*args, **kwargs):
            if input_norm:
                # Dynamo needs the marker before the norm. Eager failures must
                # never accrue execution credit, including binding failures.
                tracing = compiling()
                if tracing:
                    instance = args[0] if args else kwargs["self"]
                    residual = (
                        args[position] if 0 <= position < len(args) else kwargs.get("residual", default)
                    )
                else:
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    instance = bound.arguments["self"]
                    residual = bound.arguments.get("residual")
                    out = fn(*args, **kwargs)
                if (residual is not None) == fused:
                    if instance is selected:
                        mark()
                    elif draft is not None and instance is draft:
                        mark(16 + slot)
                return fn(*args, **kwargs) if tracing else out
            out = fn(*args, **kwargs)
            if selected is None or args[0] is selected:
                mark()
            elif draft is not None and args[0] is draft:
                mark(16 + slot)
            return out

        wrapper = marked
        if type(fn).__name__ in ("JITFunction", "Autotuner", "Heuristics"):
            wrapper = KernelLaunch(fn, mark, compiled)
        stack.patch(owner, key, descriptor(wrapper) if descriptor else wrapper)
        for mod, alias in self.binder.binding_locations() if self.binder is not None else ():
            if isinstance(mod, ModuleType) and vars(mod).get(alias) is fn:
                stack.patch(mod, alias, wrapper)
        for _, inst in instances:
            if getattr(getattr(inst, "_forward_method", None), "__func__", None) is fn:
                stack.patch(inst, "_forward_method", MethodType(wrapper, inst))


def binding_code(symbols, slots, resolve_symbol):
    codes = []
    for symbol in symbols:
        owner, key = resolve_symbol(symbol)
        fn = vars(owner).get(key)
        code = callable_code(fn)
        codes.append((symbol, Semantic()(code if code else fn)))
    return digest([slot_digest(slots), codes])


def stage_bindings(worker):
    checks = [] if worker.plan.requires_compiler_invalidation else None

    def prepare_bindings(staged):
        if checks:
            # Saving old methods in the undo journal would itself perturb getrefcount.
            worker._deferred = (checks, staged)
        else:
            worker.binder.prepare(worker._active_tx_id, staged)

    if worker.native_meta and not worker.plan.rollback:
        for meta in worker.native_meta:
            native_locations(worker, meta, deferred_checks=checks)
    worker.next_slots = worker.slots.copy()
    if worker.manifest["kind"] == "rollback":
        worker.next_slots = worker._parent_slots()
    else:
        worker.next_slots.update({k: build_slot(source) for k, source in worker.intent.slots.items()})
    if (
        worker.plan.rollback
        and (worker.intent.modules or worker.intent.parent_native_artifacts)
        and worker.intent.base_version not in worker.binder.journals
    ):
        raise ConsistencyError("missing binding journal", needs_cold_restart=True, server_untouched=True)
    if worker.plan.rollback and worker.intent.base_version in worker.binder.journals:
        staged = [
            worker.binder.inverse(
                worker.intent.base_version,
                None if worker.plan.recapture_decode_graph else worker.stats,
                deferred_checks=checks,
            )
        ]
        prepare_bindings(staged)
        return
    staged = stage_python(
        worker.intent.modules,
        instances=worker.binding_instances(),
        deferred_checks=checks,
        deletions=worker.plan.deleted_members if worker.plan.rollback else (),
        counters=None if worker.plan.recapture_decode_graph else worker.stats,
    )
    if isinstance(worker.hook, NativeCompilerCacheHook) and worker.plan.requires_compiler_invalidation:
        worker.binding_digest = binding_digest(staged)
    prepare_bindings(staged)


def activate_bindings(worker):
    if getattr(worker, "_deferred", None) is not None:
        checks, staged = worker._deferred
        for recheck in checks:
            if worker.strategy == "reuse":
                # Resident snapshots and Dynamo retain the previous function.
                # Verify the complete alias and bound-method inventory without reset.
                recheck(inventory_only=True)
            else:
                recheck()
        worker.binder.prepare(worker._active_tx_id, staged)
        worker._deferred = None
    if getattr(worker, "native_meta", ()) and not worker.plan.rollback:
        items = [native_binding(worker, m) for m in worker.native_meta]

        worker.binder.append_staged(worker._active_tx_id, items)
    worker.binder.activate(worker._active_tx_id)



def marker_injector(model, draft, binder, patches, *, compiled, clean, stats=None):
    """Resolve facade hooks at each capture, including in the shadow interpreter."""
    from .hooks import facade_hook
    from .markers import compiled_touch
    from .targets import resolve_symbol
    from .quirks import first_input_norm, edited_fused_norm

    return MarkerInjector(
        TargetResolver(
            model,
            draft,
            facade_hook("resolve_symbol", resolve_symbol),
            facade_hook("first_input_norm", first_input_norm),
        ),
        binder,
        compiled,
        clean,
        patches,
        facade_hook("compiled_touch", compiled_touch),
        facade_hook("edited_fused_norm", edited_fused_norm),
        stats,
    )
