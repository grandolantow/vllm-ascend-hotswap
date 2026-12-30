"""Conservative source and runtime classification. Workers repeat the same analysis."""

from dataclasses import replace
import ast
from importlib.util import resolve_name
import re
from pathlib import Path

from .types import (
    HotSwapTier as Tier,
    PlanResult,
    digest,
    parse_intent,
    canonical,
    StateCompatibility,
    TierDowngradeError,
    CompiledOpBypassError,
    ConsistencyError,
)

L1, L2, L3, L4, REJECT = Tier
ALIASES = {
    alias: level
    for level, names in zip(
        Tier,
        (
            "hot_fast tier0 hot_sched",
            "hot_graph tier1 hot_code hot_cuda_cpp",
            "runtime_reconfig tier2_plus tier3b",
            "cold_restart cold tier3 generation_swap",
        ),
    )
    for alias in names.split()
}


def enforce_tier_floor(required, requested=None, requested_recapture=None):
    if isinstance(requested, str):
        requested = ALIASES[requested] if requested in ALIASES else Tier[requested.upper()]
    if requested_recapture is not None and type(requested_recapture) is not bool:
        raise TierDowngradeError("recapture must be boolean", server_untouched=True)
    if requested is not None and Tier(requested) < required:
        raise TierDowngradeError("tier below required floor", server_untouched=True)
    level = max(
        required,
        Tier(requested) if requested is not None else L1,
        L2 if requested_recapture is True else L1,
    )
    if requested_recapture is False and level in (L2, L3):
        raise TierDowngradeError("recapture=False violates graph floor", server_untouched=True)
    return level


def _definitions(source):
    definitions = {}

    def visit(body, prefix):
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
                node.body = []
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                names = [
                    n.id
                    for n in ast.walk(node)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                ]
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, (ast.Pass, ast.Expr)) and (
                isinstance(node, ast.Pass) or isinstance(node.value, ast.Constant)
            ):
                continue
            else:
                names = ["<initialization>"]
            for name in names:
                definitions.setdefault(prefix + name, []).append(ast.dump(node))

    visit(ast.parse(source).body, "")
    return definitions


def analyze_python_ast_diff(original_source, new_source):
    if not isinstance(original_source, str):
        raise ConsistencyError("original source required")
    for source in (original_source, new_source):
        compile(source, "<module>", "exec", dont_inherit=True)
    old, new = map(_definitions, (original_source, new_source))
    deleted = set(old) - set(new)
    deleted.update(k for k in old.keys() & new.keys() if len(old[k]) > len(new[k]))
    changed = {name for name in new if old.get(name) != new[name]}
    startup = any(
        name.split(".")[-1]
        in (
            "__init__",
            "__new__",
            "__post_init__",
            "load_weights",
            "process_weights_after_loading",
            "<initialization>",
        )
        or new[name][0].startswith("ClassDef")
        or (name in old and old[name][0].split("(")[0] != new[name][0].split("(")[0])
        for name in changed
    )
    return changed, deleted, startup


def reverse_intent(version, body):
    """Only the exact inverse of the content-addressed committed version may delete helpers."""
    if digest(body) != version:
        raise ConsistencyError("rollback source mismatch")
    previous = parse_intent(body["intent"])
    modules = tuple(
        replace(m, new_source=m.original_source, original_source=m.new_source) for m in previous.modules
    )
    return replace(
        previous,
        base_version=version,
        modules=modules,
        native_artifacts=previous.parent_native_artifacts,
        parent_native_artifacts=previous.native_artifacts,
        recapture_clean_graph=False,
    )


def functions(body, prefix=""):
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield from functions(node.body, prefix + node.name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node


def imports_for(patch):
    result = {}
    for node in ast.parse(patch.new_source).body:
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), patch.module_name.rpartition(".")[0])
            for alias in node.names:
                result[alias.asname or alias.name] = base + "." + alias.name
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                result[alias.asname or root] = alias.name if alias.asname else root
    return result


def plan_patch(intent, caps, *, escaped_references=(), rollback_of=None):
    rollback = rollback_of is not None
    if rollback and canonical(reverse_intent(intent.base_version, rollback_of)) != canonical(intent):
        raise ConsistencyError("rollback is not the committed inverse")
    graph_edits = set()
    symbols, deleted, reasons = set(), set(), []
    auxiliary, dependencies = set(), {}
    required = L1
    graph = bool(caps.captured_buckets) and not caps.enforce_eager
    for patch in intent.modules:
        changed, removed, startup = analyze_python_ast_diff(patch.original_source, patch.new_source)
        symbols.update(patch.module_name + "." + k for k in changed)
        deleted.update(patch.module_name + "." + k for k in removed)
        prefix = patch.module_name + "."
        definitions = _definitions(patch.new_source)
        for name in changed:
            node = definitions[name][0]
            if node.startswith(("Import(", "ImportFrom(")) or (
                node.startswith(("Assign(", "AnnAssign(")) and not re.search(r"value=(Lambda|Call\(func=(?:Name\(id='partial'|Attribute\(.*attr='partial'))", node)
            ):
                auxiliary.add(prefix + name)
        for name, node in functions(ast.parse(patch.new_source).body):
            deps = {prefix + n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in changed}
            if deps:
                dependencies[prefix + name] = sorted(deps)
                if deps & auxiliary:
                    symbols.add(prefix + name)
        path = patch.rel_path
        if (
            any(
                isinstance(node, ast.ClassDef)
                and any(ast.unparse(base).split(".")[-1].endswith("Enum") for base in node.bases)
                for node in ast.walk(ast.parse(patch.new_source))
            )
            and changed
        ):
            startup = True
        if startup or re.search(
            r"entrypoints/|v1/(engine|core|executor)/|compil(er|ation)/|tokenizer_manager|quantization/",
            path,
        ):
            required = L4
        elif (
            graph
            and (changed or removed)
            and not re.search(r"v1/sample/|sampler|logits_processor|input_batch|eplb/", path)
        ):
            graph_edits.update(patch.module_name + "." + k for k in changed | removed)
            required = max(required, L2)
    for key, source in intent.slots.items():
        compile(source, "<slot>", "exec", dont_inherit=True)
        if graph and key not in ("policy", "sampler", "logits_processor"):
            graph_edits.add(key)
            required = max(required, L2)
    for ref in (*intent.native_artifacts, *(intent.parent_native_artifacts if rollback else ())):
        path = Path(ref.path)
        if (
            not re.fullmatch("[0-9a-f]{64}", ref.sha256)
            or path.parent.name != ref.sha256
            or not re.fullmatch(r"ext_[a-f0-9]{8,64}\.so", path.name)
            or not ref.sha256.startswith(path.stem[4:])
            or not ref.abi_tag
            or not ref.target_symbol
        ):
            raise ConsistencyError("immutable ABI-tagged native artifact required")
        graph_edits.add(ref.target_symbol)
        symbols.add(ref.target_symbol)
        required = max(required, L2)
    for name in intent.launch_updates:
        if name in {"max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens"}:
            continue
        required = max(
            required,
            L3
            if name
            in {
                "dynamic_sd_lookup",
                "num_speculative_tokens",
                "cuda_graph_bs",
                "attention_backend",
                "sleep",
                "wake_up",
            }
            else L4,
        )
    compiled = set()
    if str(caps.compilation_mode).upper() not in ("0", "NONE", ""):
        for symbol in graph_edits:
            op = symbol.partition("@")[0]
            if op in caps.opaque_ops or symbol in caps.opaque_ops:
                continue
            # Recognized lowerings improve diagnostics. Unknown graph ops
            # require the same invalidation and cannot escape via a rename.
            known = {name for name in caps.compiled_lowered_ops if name in op.split(".")}
            compiled.update(known or {op})
    if (
        (deleted and not rollback)
        or escaped_references
        or intent.env_updates
        or intent.state_compatibility == StateCompatibility.INCOMPATIBLE
    ):
        required = L4
    requested = intent.requested_tier
    if isinstance(requested, str):
        requested = ALIASES[requested] if requested in ALIASES else Tier[requested.upper()]
    elif requested is not None:
        requested = Tier(requested)
    level = enforce_tier_floor(required, requested, intent.requested_recapture)
    if compiled and level < L4 and not caps.supports_compiler_invalidation:
        raise CompiledOpBypassError("X01 requires native invalidation", server_untouched=True)
    buckets = intent.target_buckets
    scoped = {int(k.rsplit("@", 1)[1]) for k in intent.slots if "@" in k}
    if buckets is not None and (
        not buckets or not scoped.issubset(buckets) or not set(buckets).issubset(caps.captured_buckets)
    ):
        raise ConsistencyError("invalid bucket scope")
    if level in (L2, L3):
        if (
            not caps.supports_selective_recapture
            or intent.modules
            or intent.native_artifacts
            or intent.parent_native_artifacts
            or intent.recapture_clean_graph
            or level == L3
            or compiled
        ):
            buckets = caps.captured_buckets
        elif buckets is None:
            buckets = tuple(sorted(scoped)) if scoped else caps.captured_buckets
        if not buckets or not set(buckets) <= set(caps.captured_buckets):
            raise ConsistencyError("graph inventory mismatch")
    else:
        buckets = None
    if deleted:
        reasons.append("deleted members")
    if compiled:
        reasons.append("lowered operator")
    for patch in intent.modules:
        body = ast.parse(patch.new_source).body
        imports = imports_for(patch)
        for name, node in functions(body):
            target = patch.module_name + "." + name
            uses = set()
            for n in ast.walk(node):
                if isinstance(n, (ast.Name, ast.Attribute)):
                    root, dot, suffix = ast.unparse(n).partition(".")
                    if root in imports:
                        uses.add(imports[root] + dot + suffix)
            if uses & symbols:
                dependencies[target] = sorted(set(dependencies.get(target, ())) | (uses & symbols))
                if uses & auxiliary:
                    symbols.add(target)
    targets = sorted(symbols - auxiliary)
    native = [r.target_symbol.replace(":", ".") for r in intent.native_artifacts]
    if (
        len(targets) > 16
        or len(set(native)) != len(native)
        or len({r.sha256 for r in intent.native_artifacts}) != len(native)
    ):
        raise ConsistencyError(
            "excess or duplicate targets", server_untouched=True, needs_cold_restart=True
        )
    inventory = caps.descriptors or {str(n): [n, n] for n in caps.captured_buckets}
    sizes = intent.launch_updates.get("cuda_graph_bs") if not rollback else None
    excluded = set()
    if sizes:
        unit = 1 if set(sizes) <= {v[1] for v in inventory.values()} else 0
        excluded = {k for k, v in inventory.items() if v[unit] not in sizes}
    active = {v[0] for k, v in inventory.items() if k not in excluded}
    return PlanResult(
        required,
        requested,
        level,
        level in (L2, L3),
        bool(compiled) and level < L4,
        level >= L3 or intent.state_compatibility != StateCompatibility.IDENTICAL,
        intent.state_compatibility,
        tuple(sorted(intent.slots)),
        tuple(sorted(symbols)),
        buckets,
        tuple(sorted(deleted)),
        tuple(sorted(compiled)),
        tuple(escaped_references),
        reasons=tuple(reasons),
        captured_buckets=caps.captured_buckets,
        active_buckets=tuple(sorted(active)),
        excluded_buckets=tuple(sorted(set(caps.captured_buckets) - active)),
        descriptors=inventory,
        excluded_descriptors=tuple(sorted(excluded)),
        executable_targets=tuple(targets),
        draft_targets=tuple("draft:" + name for name in targets if name.rpartition(".")[0] in caps.draft_classes),
        auxiliary_symbols=tuple(sorted(auxiliary)),
        dependencies=dependencies,
        launch_updates=intent.launch_updates,
        rollback=rollback,
        recapture_clean_graph=intent.recapture_clean_graph,
    )
