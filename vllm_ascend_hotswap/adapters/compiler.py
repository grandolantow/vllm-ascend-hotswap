from .quirks import (
    _MISSING as _MISSING,
    patch_vllm_envs as _patch_vllm_envs,
    reset_targets,
    WRAPPER_STATE_FIELDS,
    VLLM_CACHE_ROOT,
    compiler_overrides,
)
from .build_cache import BuildCache
from .fingerprint import Semantic, comparable, region, cache_key
from .hooks import HookStack
from ..core.types import (
    RecoveryRequired,
    CompilerWitness,
    CompiledOpBypassError,
    ConsistencyError,
    digest,
)
from functools import partial
from itertools import chain
from contextlib import ExitStack, contextmanager
from threading import local
from time import monotonic_ns
from pathlib import Path
import gc
import os
import re
from types import CodeType, FunctionType, MethodType
import tempfile
import linecache
import weakref
import sys
import hashlib
from collections import Counter, deque


def _norm_consumers(items, rotary=None):
    """Follow only layout changes. An unknown branch invalidates the entire norm."""
    todo = deque((item, 0) for item in items)
    seen, ends = set(), set()
    while todo:
        item, depth = todo.popleft()
        if id(item) in seen:
            continue
        if depth > 8 or len(seen) >= 64 or not item.users:
            return set()
        seen.add(id(item))
        for user in item.users:
            target = str(user.target).lower()
            if getattr(user, "op", None) == "output" or target == "output" or "lm_head" in target:
                ends.add("output")
            elif "rotary" in target or "rope" in target:
                ends.add("rotary")
                if rotary is not None:
                    rotary.add(id(user))
            elif re.search(r"(?:^|[. '])(?:npu_)?quantize(?:$|[. '])", target):
                ends.add("quantize")
            elif re.search(
                r"(?:^|[. '])(view|_unsafe_view|reshape|transpose|contiguous)(?:$|[. '])", target
            ):
                todo.append((user, depth + 1))
            else:
                return set()
    return ends


def _split_branch(node):
    """Follow only layout operations to a concrete index of a split output."""
    for _ in range(9):
        target = str(getattr(node, "target", "")).lower()
        args = getattr(node, "args", ())
        if re.search(r"(?:^|[. '])getitem(?:$|[. '>])", target):
            if len(args) != 2 or type(args[1]) is not int or args[1] < 0:
                return None
            producer = str(getattr(args[0], "target", "")).lower()
            if re.search(r"(?:^|[. '])split(?:_with_sizes)?(?:$|[. '>])", producer):
                return id(args[0]), args[1]
            return None
        if not args or not re.search(r"(?:^|[. '])(?:view|_unsafe_view|reshape)(?:$|[. '>])", target):
            return None
        node = args[0]
    return None


def _rotary_path(node):
    return _norm_consumers([node]) == {"rotary"}


def verify_slots(slots, required):
    if set(slots) != set(required):
        raise CompiledOpBypassError("missing or residual FX witness")


def marker_slot(node):
    schema = getattr(node.target, "_schema", None)
    if str(schema) != "vahs_witness::mark_slot(int slot_id) -> ()":
        return None
    from .markers import compiled_touch

    if (
        node.target is not compiled_touch()
        or node.op != "call_function"
        or node.kwargs
        or node.users
        or len(node.args) != 1
        or type(node.args[0]) is not int
        or not 0 <= node.args[0] < 32
    ):
        raise ConsistencyError("invalid witness schema or slot")
    return node.args[0]


def _analyze_fx_graph(gm, *, trace=None, slots=None, implementations=None):
    from .native import native_implementation
    nodes = []
    matches = Counter()
    for node in gm.graph.nodes:
        slot = marker_slot(node)
        if slot is None:
            nodes.append(node)
        elif slots is not None:
            slots.append(slot)
    positions = {id(n): i for i, n in enumerate(nodes)}
    literal = Semantic()

    def operand(x):
        if isinstance(x, slice):
            return ("slice", operand(x.start), operand(x.stop), operand(x.step))
        if id(x) in positions:
            return ("node", positions[id(x)])
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, [operand(v) for v in x])
        if isinstance(x, dict):
            return [(literal(k), operand(v)) for k, v in x.items()]
        return literal(x)

    lines = []
    rotary_inputs = {}
    for node in nodes:
        op = getattr(node, "op", "")
        target = str(node.target)
        if op == "placeholder":
            # Anchor symbolic operands to input order even when a later
            # expression mentions the second dimension before the first.
            meta = getattr(node, "meta", {})
            example = meta.get("example_value")
            if example is None:
                example = meta.get("val")
            key = "placeholder"
            if type(example).__name__ in ("SymInt", "SymFloat", "SymBool"):
                key = ("placeholder", literal(example))
            elif hasattr(example, "shape") and callable(getattr(example, "stride", None)):
                key = (
                    "tensor",
                    operand(tuple(example.shape)),
                    operand(tuple(example.stride())),
                    str(example.dtype),
                    str(example.device),
                )
        elif op == "get_attr" and type(vars(gm).get(target)).__name__ in (
            "SymInt",
            "SymFloat",
            "SymBool",
        ):
            # Only symbolic attributes can be renamed. Weight and module
            # paths remain part of the IR even if their shapes are identical.
            key = literal(vars(gm)[target])
        else:
            key = literal(node.target)
        implementation = native_implementation(node.target)
        if implementation is not None and implementations is not None:
            symbol, sha = implementation
            key = ("verified_native", symbol)
            implementations.append((len(lines), symbol, sha))
        kwargs = dict(getattr(node, "kwargs", {}))
        if "triton_kernel_wrapper" in target:
            from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

            kwargs["kernel_idx"] = kernel_side_table.get_kernel(kwargs["kernel_idx"])
            if kwargs.get("constant_args_idx") is not None:
                kwargs["constant_args_idx"] = kernel_side_table.get_constant_args(kwargs["constant_args_idx"])
        lines.append((op, key, operand(node.args), operand(kwargs)))
        if "add_rms_norm_bias" in target:
            group = "add_rmsnorm_quant"
        elif "npu_rms_norm" in target:
            group = "qknorm_rope"
        else:
            continue
        items = [
            item
            for item in node.users
            if "getitem" in str(item.target) and len(item.args) >= 2 and item.args[1] == 0
        ]
        rotary = set()
        ends = _norm_consumers(items, rotary)
        add = group == "add_rmsnorm_quant"
        x = node.args[0] if node.args else kwargs.get("x")
        branch = _split_branch(x) if not add and ends == {"rotary"} else None
        if not add and ends == {"rotary"} and (branch is None or len(rotary) != 1):
            matches["unclassified_norms"] += 1
        elif ends == ({"quantize"} if add else {"rotary"}):
            if not add:
                rotary_inputs.setdefault(next(iter(rotary)), []).append(branch)
            matches[group + "_norms"] += 1
            matches["fusible_" + group + "_edges"] += 1
        elif ends == {"output"} or (not add and ends == {"quantize"}):
            matches[group + "_boundaries"] += 1
        else:
            matches["unclassified_norms"] += 1
    if rotary_inputs:
        matches["qknorm_rope_pairs"] = sum(
            len(pair) == 2 and pair[0][0] == pair[1][0] and {pair[0][1], pair[1][1]} == {0, 1}
            for pair in rotary_inputs.values()
        )
    if trace is not None:
        trace.extend(lines)
    return digest(lines), matches


def is_w8a8(config, model_ref=""):
    """Use the configured quantizer as well as the model path."""
    from collections.abc import Mapping

    def field(owner, key):
        return owner.get(key) if isinstance(owner, Mapping) else getattr(owner, key, None)

    def labels(value):
        if isinstance(value, Mapping):
            value = value.values()
        elif isinstance(value, str):
            yield value.lower()
            return
        elif not isinstance(value, (tuple, list)):
            return
        for item in value:
            yield from labels(item)

    positive = re.compile(r"(?<![a-z0-9])w8a8(?![a-z0-9])")
    negated = re.compile(r"(?<![a-z0-9])(?:not|no)[^a-z0-9]+w8a8(?![a-z0-9])")
    other = re.compile(r"(?<![a-z0-9])(?:fp8|w4a16|bf16|fp16)(?![a-z0-9])")
    model = field(config, "model_config") or config
    explicit, descriptions = set(), set()
    for owner in (model, config, field(model, "hf_config")):
        for quant in (owner, field(owner, "quant_config"), field(owner, "quantization_config")):
            if isinstance(quant, str):
                explicit.add(quant.lower())
            for key in ("quant_method", "quantization", "quant_type", "method", "precision"):
                explicit.update(labels(field(quant, key)))
            descriptions.update(labels(field(quant, "quant_description")))
            name = field(quant, "get_name")
            if callable(name):
                explicit.update(labels(name()))
    if any(other.search(v) or negated.search(v) for v in explicit):
        return False
    # Mixed-precision descriptions can legitimately retain BF16 layers.
    if any(positive.search(v) and not negated.search(v) for v in explicit | descriptions):
        return True
    if any(other.search(v) or negated.search(v) for v in descriptions):
        return False
    paths = tuple(labels((model_ref, field(model, "model"))))
    if any(other.search(v) or negated.search(v) for v in paths):
        return False
    return any(positive.search(v) for v in paths)


def validate_w8a8_fusions(counts, baseline=None):
    if (
        counts.get("unclassified_norms", 0)
        or counts.get("qknorm_rope_norms", 0) != 2 * counts.get("qknorm_rope_pairs", 0)
        or counts.get("add_rmsnorm_quant_boundaries", 0) > 1
        or counts.get("qknorm_rope_boundaries", 0) > 2
    ):
        raise CompiledOpBypassError("W8A8 edge changed: unclassified or excess W8A8 norm boundaries")
    for group in ("add_rmsnorm_quant", "qknorm_rope"):
        total = counts.get(group + "_norms", 0)
        if baseline:
            metrics = (group + "_norms", "fusible_" + group + "_edges")
            if group == "qknorm_rope":
                metrics += ("qknorm_rope_pairs",)
            if any(k in baseline and counts.get(k, 0) != baseline[k] for k in metrics):
                raise CompiledOpBypassError("W8A8 edge changed: baseline " + group)
        if total <= 0 or total != counts.get("fusible_" + group + "_edges", 0):
            raise CompiledOpBypassError("unproved W8A8 fusion boundary: " + group)


def _boot_region(module, i):
    parts = []
    in_memory_aot_code = False
    for name in ("_compiled_callable", "_compiled_bytecode", "compiled_codes", "aot_compiled_fn"):
        item = getattr(module, name, None)
        for obj in item if isinstance(item, (list, tuple)) else (item,):
            if obj is None:
                continue
            if name == "aot_compiled_fn":
                # A generic __call__ only identifies the wrapper class, not the executable.
                artifacts = getattr(obj, "_artifacts", None)
                for source, code in (
                    ("fn", getattr(getattr(obj, "fn", None), "__code__", None)),
                    ("bytecode", getattr(getattr(artifacts, "runtime_env", None), "bytecode", None)),
                    ("original_code", getattr(artifacts, "original_code", None)),
                    ("__code__", getattr(obj, "__code__", None)),
                ):
                    if isinstance(code, CodeType):
                        parts.append((name, source, digest(Semantic()(code))))
                        in_memory_aot_code = True
                continue
            code = obj if isinstance(obj, (CodeType, bytes)) else getattr(obj, "__code__", None)
            if code is None:
                code = getattr(getattr(obj, "__call__", None), "__code__", None)
            if isinstance(code, (CodeType, bytes)):
                parts.append((name, digest(Semantic()(code))))
    path = getattr(module, "_aot_compilation_path", None)
    loaded = bool(getattr(module, "was_aot_compile_fn_loaded_from_disk", False))
    has_aot = loaded or getattr(module, "aot_compiled_fn", None) is not None
    if isinstance(path, (str, os.PathLike)) and path:
        try:
            artifact = Path(path).open("rb")
        except FileNotFoundError as exc:
            # Saving can fail even though a freshly compiled executable is live.
            if loaded or (has_aot and not in_memory_aot_code):
                raise ConsistencyError("unreadable boot AOT") from exc
        except IsADirectoryError as exc:
            if has_aot:
                raise ConsistencyError("unreadable boot AOT") from exc
        except OSError as exc:
            raise ConsistencyError("unreadable boot AOT") from exc
        else:
            try:
                with artifact:
                    parts.append(("aot", hashlib.file_digest(artifact, "sha256").hexdigest()))
                has_aot = True
            except OSError as exc:
                raise ConsistencyError("unreadable boot AOT") from exc
    return region("boot_aot" if has_aot else "boot_bytecode", i, digest(parts))


def _fx_region(graph, key, *, trace=None, slots=None):
    implementations = []
    fingerprint, matches = _analyze_fx_graph(
        graph, trace=trace, slots=slots, implementations=implementations
    )
    record = region("fx_ir", key, fingerprint)
    if implementations:
        record["implementation_sha256"] = digest(implementations)
    return record, matches


class ScopedVllmBackendObserver:
    def __init__(self, runner):
        self.runner = runner
        self.regions = {}
        self.serialized_regions = {}
        self.matches = Counter()
        self.nodes, self.slots = {}, []
        self.slot_regions = {}
        self.live_calls = 0
        self.shadow_finalize_calls = 0
        self._finalizing = local()

    @contextmanager
    def shadow_finalize(self, expected_regions, *, require_lowering=False):
        """Only this thread may lower the sealed FX regions, once and in order."""
        if hasattr(self._finalizing, "verify"):
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
        observed = {}
        self.shadow_finalize_calls = 0

        def verify(graph):
            self.shadow_finalize_calls += 1
            key = str(len(observed))
            # Reserve the call even if the loader catches a verification failure.
            observed[key] = None
            if key not in expected_regions:
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
            try:
                record, _ = _fx_region(graph, key)
            except (ConsistencyError, AttributeError, LookupError, TypeError, ValueError) as exc:
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD") from exc
            if record != expected_regions[key]:
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
            observed[key] = record

        self._finalizing.verify = verify
        try:
            yield
            # Fully packaged artifacts need no backend call. A lowering must be complete.
            if (require_lowering and not observed) or (observed and observed != expected_regions):
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
        finally:
            del self._finalizing.verify

    def restore(self, regions, matches, nodes=None, slots=(), serialized_regions=None):
        self.nodes, self.slots = nodes or {}, list(slots)
        self.regions, self.matches = regions, matches
        self.serialized_regions = dict(serialized_regions or {})
        self.slot_regions = {}

    def attach(self, stack, resources=None):
        from vllm.compilation.backends import VllmBackend

        original = VllmBackend.__call__
        self.regions.clear()
        self.serialized_regions.clear()
        self.matches.clear()
        self.nodes, self.slots = {}, []
        self.slot_regions = {}

        self.live_calls = 0
        self.shadow_finalize_calls = 0

        def traced(backend, graph, *args, **kw):
            if resources is not None:
                resources.track_graph(graph)
            verify = getattr(self._finalizing, "verify", None)
            if verify is not None:
                verify(graph)
                return original(backend, graph, *args, **kw)

            self.live_calls += 1
            key = str(len(self.regions))
            first_slot = len(self.slots)
            record, matches = _fx_region(
                graph, key, trace=self.nodes.setdefault(key, []), slots=self.slots
            )
            for slot in self.slots[first_slot:]:
                self.slot_regions.setdefault(slot, set()).add(key)
            self.regions[key] = record
            self.matches.update(matches)
            result = original(backend, graph, *args, **kw)
            # vLLM may lower in place or serialize a replacement graph. Keep
            # the pre-lowering witness and fingerprint the actual reload input.
            serialized_graph = getattr(result, "graph_module", graph)
            if hasattr(serialized_graph, "graph"):
                self.serialized_regions[key], _ = _fx_region(serialized_graph, key)
            return result

        stack.patch(VllmBackend, "__call__", traced)

    def __call__(self):
        regions = self.regions.copy()
        if not regions:
            model = self.runner.get_model()
            for i, module in enumerate(chain((model,), model.modules())):
                if i == 0 or (
                    module is not model
                    and any(
                        hasattr(module, k)
                        for k in (
                            "_compiled_callable",
                            "_compiled_bytecode",
                            "compiled_codes",
                            "aot_compiled_fn",
                            "_aot_compilation_path",
                        )
                    )
                ):
                    regions[str(i)] = _boot_region(module, i)
        return dict(regions=regions, compilations=len(self.regions), fusion_matches=dict(self.matches))


def _compilation_mode(mode):
    # FULL_DECODE_ONLY must treat an unresolved native mode as potentially compiled.
    return "VLLM_COMPILE" if mode is None else str(int(mode))


class CompilerInvalidationError(ConsistencyError):
    """Native compilation could not be invalidated safely."""


def _restore_attributes(owner, attrs):
    for name, value in attrs.items():
        if value is _MISSING:
            if name in vars(owner):
                delattr(owner, name)
        else:
            setattr(owner, name, value)
    if any(vars(owner).get(k, _MISSING) is not v for k, v in attrs.items()):
        raise RecoveryRequired("attribute restoration failed")


_TRITON_WRAP = "torch._higher_order_ops.triton_kernel_wrap"


def _triton_value(value, *, metadata=False):
    cls = type(value)
    if cls in (int, float, bool, str, bytes, type(None)):
        return (cls.__name__, value)
    if metadata:
        fx = cls.__module__ == "torch.fx.immutable_collections"
        if cls in (tuple, list) or (fx and isinstance(value, list)):
            kind = "tuple" if cls is tuple else "list"
            return (kind, tuple(_triton_value(v, metadata=True) for v in value))
        if (cls is dict or (fx and isinstance(value, dict))) and all(type(k) is str for k in value):
            return ("dict", tuple((k, _triton_value(value[k], metadata=True)) for k in sorted(value)))
    elif cls.__name__ in ("FakeTensor", "Tensor", "Parameter", "TensorBox"):
        ndim = getattr(value, "ndim", None)
        if type(ndim) in (int, type(None)):
            def layout(dims):
                return tuple(d if type(d) is int else "sym" for d in dims)

            shape = layout(value.shape)
            strides = layout(value.stride())
            return ("tensor", str(value.dtype), ndim, shape, strides, str(value.device))
    elif cls.__name__ in ("SymInt", "SymFloat", "SymBool") or cls.__module__.startswith("sympy."):
        # generate_ttir maps every symbolic scalar argument to the constant 2.
        return ("sym", cls.__name__)
    raise TypeError("unsafe Triton signature")


def _mutation_key(kernel, kwargs, metadata):
    jit = kernel
    if hasattr(kernel, "configs"):
        jit = kernel.fn
        if kernel.configs:
            kwargs = {**kwargs, **kernel.configs[0].kwargs}
    src, fingerprint = getattr(jit, "src", None), getattr(jit, "hash", None)
    if any(type(field) not in (str, bytes, int, type(None)) for field in (src, fingerprint)):
        raise TypeError("unsafe Triton identity")
    if not all(type(k) is str for k in kwargs):
        raise TypeError("unsafe Triton argument name")
    args = tuple((k, _triton_value(kwargs[k])) for k in sorted(kwargs))
    code = digest(Semantic()(jit.fn.__code__))
    return id(jit), src, fingerprint, code, args, _triton_value(metadata, metadata=True)


def _guard_triton(stack, wrap, cache):
    original = getattr(wrap, "identify_mutated_tensors", None)
    if callable(original):

        def identify(kernel, kwargs, tma_descriptor_metadata):
            try:
                key = _mutation_key(kernel, kwargs, tma_descriptor_metadata)
            except Exception:
                # Unknown symbolic values must go through PyTorch's analysis.
                return original(kernel, kwargs, tma_descriptor_metadata)
            if key not in cache:
                result = original(kernel, kwargs, tma_descriptor_metadata)
                if len(cache) >= 256:
                    cache.pop(next(iter(cache)))
                cache[key] = tuple(result)
            return list(cache[key])

        stack.patch(wrap, "identify_mutated_tensors", identify)

    # PyTorch assigns len(table), which can overwrite a resident bank after
    # out-of-order eviction. Fill holes under the same lock during compilation.
    side = getattr(wrap, "kernel_side_table", None)
    table = getattr(side, "constant_args", None)
    if (
        isinstance(table, dict)
        and any(i not in table for i in range(len(table)))
        and callable(getattr(side, "add_constant_args", None))
        and hasattr(side, "lock")
    ):
        next_id = 0

        def add_constant_args(args):
            nonlocal next_id
            with side.lock:
                while next_id in table:
                    next_id += 1
                table[next_id] = args
                return next_id

        stack.patch(side, "add_constant_args", add_constant_args)


_ACL_GRAPH_MODULE = "npugraph_ex._acl_concrete_graph.acl_graph"


def _acl_symbol_tables():
    module = sys.modules.get(_ACL_GRAPH_MODULE)
    if module is None:
        return
    symbols = getattr(module, "_GLOBAL_SYM_EXPR_2_NODE_MAP", None)
    if isinstance(symbols, dict):
        yield symbols, False
    yield vars(module), True


def _prune_npu_patterns():
    for name, module in tuple(sys.modules.items()):
        if not name.startswith("npugraph_ex.") or "pattern" not in name or module is None:
            continue
        for item in tuple(vars(module).values()):
            if getattr(item, "__module__", None) != name:
                continue
            candidates = vars(item).values() if isinstance(item, type) else (item,)
            for fn in candidates:
                if isinstance(fn, (staticmethod, classmethod)):
                    fn = fn.__func__
                clear = getattr(fn, "cache_clear", None)
                if callable(clear):
                    clear()


def _prune_transient_compiler_caches():
    """Discard tracing metadata without importing optional backends or resetting Dynamo."""
    _prune_npu_patterns()
    fake = sys.modules.get("torch._subclasses.fake_tensor")
    matcher = sys.modules.get("torch._inductor.pattern_matcher")
    utils = sys.modules.get("torch._dynamo.utils")
    tls = getattr(sys.modules.get("torch._dynamo.eval_frame"), "DynamoTLS", None)
    frames = getattr(tls, "traced_frame_infos", None)
    if isinstance(frames, list):
        frames.clear()
    metrics = getattr(utils, "compilation_time_metrics", None)
    if isinstance(metrics, dict):
        metrics.clear()
    shapes = sys.modules.get("torch.fx.experimental.symbolic_shapes")
    shape_env = getattr(shapes, "ShapeEnv", None)
    if shape_env is not None:
        # Method LRU keys retain the whole ShapeEnv and its fake tensor graph.
        for method in vars(shape_env).values():
            clear = getattr(method, "cache_clear", None)
            if callable(clear):
                clear()
    mode = getattr(fake, "FakeTensorMode", None)
    printer = getattr(matcher, "PatternPrettyPrinter", None)
    for clear in (
        getattr(getattr(mode, "cache", None), "clear", None),
        getattr(getattr(printer, "run", None), "cache_clear", None),
        getattr(getattr(matcher, "_seen_patterns", None), "clear", None),
        getattr(utils, "clear_compilation_metrics", None),
    ):
        if callable(clear):
            clear()


def _detach_cleanup_hooks(table, key):
    """Retire Dynamo's weakref cleanup before removing the same global ourselves."""
    manager = getattr(sys.modules.get("torch._dynamo.utils"), "CleanupManager", None)
    values = getattr(getattr(manager, "instance", None), "values", {})
    # Keep the list (even when empty). CleanupManager._remove_id indexes it
    # when the owning code object is eventually collected.
    for hooks in tuple(values.values()):
        for index in reversed(range(len(hooks))):
            hook = hooks[index]
            if getattr(hook, "scope", None) is table and getattr(hook, "name", None) == key:
                del hooks[index]
                if hasattr(manager, "count"):
                    manager.count -= 1


def _guard_npu_fx_compiler(stack):
    """Scope vllm-ascend's per-compile class patch to the compiler policy."""
    module = "npugraph_ex.npu_fx_compiler"
    name = "_get_compiled_gm"
    owner = getattr(sys.modules.get(module), "_NpuFxCompiler", None)
    if owner is not None:
        # Preserve the raw descriptor, including inherited methods.
        stack.callback(_restore_attributes, owner, {name: vars(owner).get(name, _MISSING)})
        return

    def restore_late_import():
        cls = getattr(sys.modules.get(module), "_NpuFxCompiler", None)
        if cls is None:
            return
        # On first use the backend may import npugraph_ex and patch it in
        # the same call. Walk just the vendor wrappers back to the first method.
        current = vars(cls).get(name)
        original = current
        seen = set()
        while (
            isinstance(original, FunctionType) and original.__code__.co_name == "patched_get_compiled_gm"
        ):
            if original in seen:
                raise RecoveryRequired("cyclic NPU FX compiler wrapper")
            seen.add(original)
            previous = getattr(original, "__wrapped__", None)
            if previous is None:
                bindings = zip(original.__code__.co_freevars, original.__closure__ or (), strict=True)
                candidates = [cell.cell_contents for key, cell in bindings if "get_compiled_gm" in key]
                if not candidates:
                    candidates = [
                        cell.cell_contents
                        for cell in original.__closure__ or ()
                        if callable(cell.cell_contents)
                    ]
                if len(candidates) != 1:
                    raise RecoveryRequired("cannot restore newly loaded NPU FX compiler")
                previous = candidates[0]
            if not callable(previous) or previous is original:
                raise RecoveryRequired("invalid NPU FX compiler wrapper")
            original = previous
        if original is not current:
            setattr(cls, name, original)

    stack.callback(restore_late_import)


def _cycle_classes():
    """Only inspect compiler types already loaded in this worker."""
    return {
        name: cls
        for module, name in (
            ("torch.fx.experimental.symbolic_shapes", "ShapeEnv"),
            ("torch._subclasses.fake_tensor", "FakeTensorMode"),
        )
        if isinstance(cls := getattr(sys.modules.get(module), name, None), type)
    }


def _cycle_types():
    return tuple(_cycle_classes().values())


def _cycle_objects():
    types_ = _cycle_types()
    if types_:
        # Inspect actual types. Proxies can forward isinstance to a dead or
        # unrelated referent and cannot themselves be weakly referenced.
        for obj in gc.get_objects():
            if issubclass(type(obj), types_):
                yield obj


def _cycle_members(retired):
    """Identify the specific cache -> fake -> mode -> env cycle, never arbitrary referrers."""
    members = {}
    internal = {}
    fake_type = getattr(sys.modules.get("torch._subclasses.fake_tensor"), "FakeTensor", ())
    for ref, caches in retired:
        owner = ref()
        if owner is None:
            continue
        members[id(owner)] = owner
        internal[id(vars(owner))] = vars(owner)
        for name, identity in caches.items():
            cache = vars(owner).get(name)
            if id(cache) != identity or type(cache) not in (dict, list):
                continue
            members[id(cache)] = cache
            for fake in cache.values() if type(cache) is dict else cache:
                if not isinstance(fake, fake_type):
                    continue
                members[id(fake)] = fake
                internal[id(vars(fake))] = vars(fake)
                # Storage byte length may own a separate C++ symbolic node.
                try:
                    dims = (*fake.shape, *fake.stride(), fake.untyped_storage().nbytes())
                except (RuntimeError, AttributeError, TypeError):
                    return {}, {}  # Unsupported layout, ownership cannot be established.
                for dim in dims:
                    if type(dim).__name__ == "SymInt":
                        internal[id(dim.node)] = dim.node
    return members, internal


def _exclusive_cycle(members, internal):
    # Inspect the entire set before changing any owner. A retained FX node,
    # foreign mode, or another bank's cache vetoes retirement of the group.
    if any(
        r is not members and id(r) not in internal and id(r) not in members
        for r in gc.get_referrers(*members.values())
    ):
        return False
    # CPython fast locals and C extensions need not show up in get_referrers.
    # Count only known inbound edges plus members, the loop local and getrefcount.
    edges = Counter(
        id(x)
        for source in chain(internal.values(), members.values())
        for x in gc.get_referents(source)
        if id(x) in members
    )
    for obj in members.values():
        if sys.getrefcount(obj) != edges[id(obj)] + 3:
            return False
    return True


def _break_compiler_cycles(refs, owners):
    retired = []
    for token, record in refs.items():
        owners[token] -= 1
        if not owners[token]:
            del owners[token]
            retired.append(record)
    members, internal = _cycle_members(retired)
    if not members or not _exclusive_cycle(members, internal):
        return
    for ref, caches in retired:
        owner = ref()
        if owner is None:
            continue
        for name, identity in caches.items():
            value = vars(owner).get(name)
            if id(value) == identity and type(value) in (list, dict):
                setattr(owner, name, type(value)())


class CompileResources:
    """Keys created inside one exclusive Dynamo compile window.

    The hook owns the first reference. A staged bank takes another before
    restore can run (prewarm deliberately restores the serving wrappers).
    """

    def __init__(self, wrappers, dynamo, owners):
        self.owners = owners
        self.refs = 1
        self.entries = []
        self.finalizers = []
        self.prior_finalizers = set(weakref.finalize._registry)
        self._prior_cycle_ids = {id(obj) for obj in _cycle_objects()}
        self._cycle_refs = {}
        self._acl_prior = {
            id(table): {key: id(value) for key, value in table.items()}
            for table, _ in _acl_symbol_tables()
        }
        namespaces = {}
        for wrapper in wrappers:
            ns = getattr(getattr(wrapper, "forward", None), "__globals__", None)
            if isinstance(ns, dict):
                namespaces[id(ns)] = ns
        self.before = [(ns, set(ns), True) for ns in namespaces.values()]
        self.before.append((linecache.cache, set(linecache.cache), False))
        guards = getattr(getattr(dynamo, "guards", None), "_CLOSURE_VARS", None)
        if isinstance(guards, dict):
            self.before.append((guards, set(guards), False))
        side = getattr(sys.modules.get(_TRITON_WRAP), "kernel_side_table", None)
        constants = getattr(side, "constant_args", None)
        if isinstance(constants, dict):
            self.before.append((constants, set(constants), False))
        self.diagnostics = []
        for table in (
            getattr(dynamo.utils, "compilation_time_metrics", None),
            getattr(getattr(dynamo, "funcname_cache", None), "cache", None),
        ):
            if isinstance(table, dict):
                self.diagnostics.append(
                    (
                        table,
                        {k: (id(v), len(v)) if isinstance(v, list) else None for k, v in table.items()},
                    )
                )

    def track_graph(self, graph):
        """Claim only tracing state reached through this backend's FX metadata."""
        classes = _cycle_classes()
        if not classes:
            return

        def claim(obj, kind, names):
            if not isinstance(obj, classes.get(kind, ())):
                return
            token = ("fx_cache", id(obj))
            if token in self._cycle_refs:
                return
            # A pre-existing mode belongs to boot or an external caller unless
            # another resident compile already journaled it.
            if id(obj) in self._prior_cycle_ids and token not in self.owners:
                return
            self.owners[token] += 1
            self._cycle_refs[token] = (weakref.ref(obj), {
                name: id(vars(obj)[name]) for name in names if name in vars(obj)
            })

        for node in graph.graph.nodes:
            meta = getattr(node, "meta", {})
            for key in ("val", "example_value"):
                value = meta.get(key)
                mode = getattr(value, "fake_mode", None)
                claim(mode, "FakeTensorMode", ("dispatch_cache", "_dispatch_cache"))
                env = getattr(mode, "shape_env", None)
                if env is None and type(value).__name__ in ("SymInt", "SymFloat", "SymBool"):
                    env = value.node.shape_env
                claim(env, "ShapeEnv", ("tracked_fakes", "fake_tensor_cache"))

    def finish(self, wrappers):
        self._prior_cycle_ids.clear()
        # Guards and fake-tensor eviction callbacks can outlive their bank.
        registry = weakref.finalize._registry
        for fin in registry.keys() - self.prior_finalizers:
            callback = getattr(registry.get(fin), "func", None)
            if not isinstance(callback, partial):
                continue
            method = callback.func
            owner = type(getattr(method, "__self__", None))
            if (
                isinstance(method, MethodType)
                and method.__name__ == "invalidate"
                and owner.__name__ == "CheckFunctionManager"
                and owner.__module__.startswith("torch._dynamo")
            ) or (
                getattr(method, "__name__", "") == "evict_fake_tensor_cache_key"
                and getattr(method, "__module__", "").startswith("torch._subclasses")
            ):
                self.finalizers.append(fin)
        self.prior_finalizers.clear()
        # Diagnostic caches are never needed to execute a resident snapshot.
        for table, prior in self.diagnostics:
            for key in table.keys() - prior.keys():
                table.pop(key, None)
            for key, size in prior.items():
                if size and id(table.get(key)) == size[0]:
                    del table[key][size[1] :]
        self.diagnostics.clear()
        # New bytecode can also load an older bank's generated function.
        # Only keys already in the ownership journal are eligible for sharing.
        pending = []
        for wrapper in wrappers:
            for name in ("_compiled_bytecode", "_compiled_callable", "compiled_codes"):
                value = vars(wrapper).get(name)
                for item in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(item, (FunctionType, MethodType)):
                        item = item.__code__
                    if isinstance(item, CodeType):
                        pending.append(item)
        referenced = set()
        while pending:
            code = pending.pop()
            referenced.update(code.co_names)
            referenced.add(code.co_filename)
            pending.extend(c for c in code.co_consts if isinstance(c, CodeType))
        for table, prior, namespace in self.before:
            added = table.keys() - prior
            for key in added | (referenced & table.keys()):
                token = (id(table), key, id(table[key]))
                if key in prior and token not in self.owners:
                    continue  # Boot or externally owned.
                if namespace and not (
                    isinstance(key, str)
                    and key.startswith(("__compiled_fn_", "__builtins_dict___", "__resume_at_"))
                ):
                    continue
                self.entries.append((table, token))
                self.owners[token] += 1
        self.before.clear()
        # The backend may first import acl_graph during compilation. Its
        # temporary sN proxies pin the same graph as the symbolic node map.
        for table, namespace in _acl_symbol_tables():
            prior = self._acl_prior.get(id(table), {})
            for key, value in table.items():
                if prior.get(key) == id(value):
                    continue
                if namespace and not (
                    isinstance(key, str)
                    and re.fullmatch(r"s[0-9]+", key)
                    and type(value).__name__ == "Proxy"
                ):
                    continue
                token = (id(table), key, id(table[key]))
                self.entries.append((table, token))
                self.owners[token] += 1
        self._acl_prior.clear()
        _prune_transient_compiler_caches()

    def attach(self, bank):
        if self not in bank.release_hooks:
            self.refs += 1
            bank.release_hooks.append(self)

    def __call__(self):
        self.refs -= 1
        if self.refs:
            return
        for fin in self.finalizers:
            fin.detach()
        self.finalizers.clear()
        for table, token in self.entries:
            self.owners[token] -= 1
            if not self.owners[token]:
                del self.owners[token]
                _, key, identity = token
                if key in table and id(table[key]) == identity:
                    _detach_cleanup_hooks(table, key)
                    table.pop(key, None)
        self.entries.clear()
        _break_compiler_cycles(self._cycle_refs, self.owners)
        self._cycle_refs.clear()
        _prune_transient_compiler_caches()
        gc.collect()


def _detach_bytecode_hook(wrapper, dynamo, undo):
    """Remove the old registration before reset, restoring its exact slot on abort."""
    name = "_bytecode_hook_handle"
    old = vars(wrapper).get(name, _MISSING)
    registry = getattr(getattr(dynamo, "convert_frame", None), "_bytecode_hooks", None)
    if old is not _MISSING and old is not None:
        registry_ref = getattr(old, "hooks_dict_ref", None)
        if callable(registry_ref):
            registry = registry_ref()
        if not isinstance(registry, dict) or not hasattr(old, "id"):
            raise CompilerInvalidationError("cannot journal Dynamo bytecode hook")
        order = tuple(registry)
        callback = registry.get(old.id, _MISSING)

    def restore():
        current = vars(wrapper).get(name)
        if current is not None and current is not old:
            current.remove()
        if old is not _MISSING and old is not None and callback is not _MISSING:
            registry[old.id] = callback
            for key in order:
                if key in registry:
                    registry[key] = registry.pop(key)
        _restore_attributes(wrapper, {name: old})

    undo.callback(restore)
    if old is not _MISSING and old is not None:
        old.remove()


class NativeCompilerCacheHook:
    """Invalidate a wrapper tree. The observer must fingerprint actual lowered IR, never source."""

    def __init__(self, runner, observe, lowered_ops, *, opaque_ops=()):
        self.opaque_ops = tuple(opaque_ops)
        self.runner, self.observe, self.ops = runner, observe, lowered_ops
        self.config = runner.vllm_config.compilation_config
        root = self.config.cache_dir or os.getenv(VLLM_CACHE_ROOT) or tempfile.gettempdir()
        self.root = Path(root).expanduser().resolve()
        if self.root == Path.cwd():
            self.root = Path(tempfile.gettempdir()) / "hybridrsi-compile"
        self.epoch = 0
        self.last_invalidation = None
        self._undo = ExitStack()
        self._policy_undo = None
        self.shadow_hits = 0
        self.shadow_sha = ""
        self.expected_units = 0
        self._loader_guard = None
        self._loading_thread = None
        self._load_budget = 0
        self._last_targets = []
        self._boot_aot_allow = {}
        self._disabled_aot = set()
        self._versions = []
        self._key_owners = Counter()
        self._mutation_cache = {}
        self._resources = self._unbanked = None
        self.cache_context = {}
        self.build_cache = None
        self.capacity = 2
        self.rank_key = ()
        self.invalidate_ms = self.recompile_ms = 0.0

    def fingerprint_regions(self):
        return self.observe()["regions"].copy()

    def target_hits(self, symbols):
        counters = self.observe().get("device_markers", {})
        return min((counters.get(s, 0) for s in symbols), default=0)

    def detect_lowered_ops(self, symbols):
        return [op for op in self.ops if any(op in s for s in symbols)]

    def invalidate_regions(
        self, affected_modules, affected_symbols, *, clean=False, after_reset=None, sealed=None
    ):
        import torch
        from vllm.compilation.wrapper import reset_compile_wrapper
        from vllm.config import set_current_vllm_config

        started = monotonic_ns()
        model = self.runner.get_model()
        self.mode = _compilation_mode(self.config.mode)
        draft = getattr(getattr(self.runner, "speculator", None), "model", None)
        wrappers, targets = reset_targets(model, draft)
        if self.mode != "0" and not wrappers:
            raise CompilerInvalidationError(
                f"mode={self.mode}: no TorchCompileWithNoGuardsWrapper found for invalidation"
            )
        keys = WRAPPER_STATE_FIELDS
        self.saved = [
            (
                m,
                {
                    k: (v.copy() if isinstance(v, (dict, list, set)) else v)
                    for k in keys
                    for v in [vars(m).get(k, _MISSING)]
                },
            )
            for m in targets
        ]
        for m, attrs in self.saved:
            self._boot_aot_allow.setdefault(id(m), (m, attrs["_allow_aot_compile"]))
        self.prior_dir = vars(self.config).get("cache_dir", _MISSING)
        self.prior_local_dir = vars(self.config).get("local_cache_dir", _MISSING)
        key = cache_key(
            affected_modules, [self.mode, affected_symbols, clean, self.cache_context], self.rank_key
        )
        cache_dir = str(self.root / "vahs-content-v1" / key)
        if isinstance(self.observe, ScopedVllmBackendObserver):
            if self.build_cache is None:
                self.build_cache = BuildCache(self.capacity)
            cache_dir = str(self.build_cache.begin(key))
        local_dir = str(Path(cache_dir) / "private")
        inductor_dir = str(Path(local_dir) / "inductor")
        overrides = compiler_overrides(cache_dir, local_dir, inductor_dir)
        self._last_targets = targets
        self._undo = ExitStack()
        self._undo.callback(setattr, self, "epoch", self.epoch)
        wrap = sys.modules.get(_TRITON_WRAP)
        if wrap is None and hasattr(torch, "__path__"):
            try:
                from torch._higher_order_ops import triton_kernel_wrap as wrap
            except ImportError:
                pass
        resources = CompileResources(wrappers, torch._dynamo, self._key_owners)
        self._resources = resources
        self._policy_undo = self._undo.enter_context(HookStack())
        try:
            _guard_npu_fx_compiler(self._policy_undo)
            if isinstance(self.observe, ScopedVllmBackendObserver):
                prior = (
                    self.observe.regions.copy(),
                    self.observe.matches.copy(),
                    self.observe.nodes,
                    self.observe.slots,
                    self.observe.serialized_regions.copy(),
                )
                self._undo.callback(self.observe.restore, *prior)
                self.observe.attach(self._policy_undo, resources)
            self.restore_envs = _patch_vllm_envs(overrides)
            self._policy_undo.callback(self.restore_envs)
            self._undo.callback(setattr, self, "last_invalidation", self.last_invalidation)
            self._policy_undo.callback(
                _restore_attributes,
                self.config,
                {"cache_dir": self.prior_dir, "local_cache_dir": self.prior_local_dir},
            )
            for module, attrs in self.saved:
                self._undo.callback(_restore_attributes, module, attrs)
            triton_hooks = self._policy_undo.enter_context(HookStack())
            with set_current_vllm_config(self.runner.vllm_config):
                _guard_triton(triton_hooks, wrap, self._mutation_cache)
                for module in targets:
                    module._allow_aot_compile = False
                for wrapper in wrappers:
                    wrapper._allow_aot_compile = False
                    _detach_bytecode_hook(wrapper, torch._dynamo, self._undo)
                    reset_compile_wrapper(wrapper)
                    wrapper._allow_aot_compile = False
                # The last reset clears both cache directories and resets vLLM counters.
                self._policy_undo.callback(_patch_vllm_envs(overrides))
                self.config.cache_dir = cache_dir
                self.config.local_cache_dir = local_dir
                for m in targets:
                    m._allow_aot_compile = False
                    m.aot_compiled_fn = None
                    m.was_aot_compile_fn_loaded_from_disk = False
                    m._aot_compilation_path = m._aot_cache_dir = None
                torch._dynamo.reset()
                if after_reset is not None:
                    after_reset()
                self.counters = torch._dynamo.utils.counters
                self.before = self._counts()
                self.authorized = None
                self.shadow_sha = ""
                self.shadow_hits = 0
                self.expected_units = 0
                self.guard_loaders(self._policy_undo)
                load = getattr(getattr(torch, "compiler", None), "load_compiled_function", None)
                self.aot_loaded_before = self._loaded()
                if sealed:
                    import io
                    from vllm.compilation.decorators import maybe_use_cudagraph_partition_wrapper

                    manifest, payload = sealed
                    if (
                        len(wrappers) != 1
                        or manifest["expected_load_units"] != 1
                        or manifest["clean_flag"] is not clean
                        or manifest["compilation_mode"] != self.mode
                        or hashlib.sha256(payload).hexdigest() != manifest["artifact_sha256"]
                    ):
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                    from .artifact_store import finalize_policy

                    fx = manifest["fx"]
                    require_lowering = finalize_policy(fx, manifest)
                    self.observe.restore(
                        fx["regions"].copy(),
                        Counter(fx["matches"]),
                        fx["nodes"],
                        fx["slots"],
                        serialized_regions=fx.get("serialized_regions"),
                    )
                    self.observe.slot_regions = {int(k): set(v) for k, v in fx["slot_regions"].items()}
                    self.shadow_sha = manifest["artifact_sha256"]
                    self.shadow_fx = manifest["canonical_fx_digest"]
                    wrapper = wrappers[0]
                    from threading import get_ident

                    if not callable(load):
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                    self._load_budget = 1
                    self._loading_thread = get_ident()
                    try:
                        self.authorized = load(io.BytesIO(payload), f_globals=wrapper.forward.__globals__)
                        if self._load_budget != 0:
                            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                        if hasattr(self.authorized, "disable_guard_check"):
                            self.authorized.disable_guard_check()
                        compiled_fn = self.authorized._artifacts.compiled_fn
                        with (
                            maybe_use_cudagraph_partition_wrapper(wrapper.vllm_config),
                            self.observe.shadow_finalize(
                                fx["serialized_regions"],
                                require_lowering=require_lowering,
                            ),
                        ):
                            compiled_fn.finalize_loading(wrapper.vllm_config)
                    finally:
                        self._loading_thread = None
                        self._load_budget = 0
                    if not callable(self.authorized) or wrapper.aot_compiled_fn is not None:
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                    self.expected_units = manifest["expected_load_units"]
                    self.shadow_hits += 1
                    self.authorized_owner = wrapper
                    invoked = []

                    def canary(*args, **kwargs):
                        invoked.append(True)
                        return self.authorized(*args, **kwargs)

                    wrapper.aot_compiled_fn = canary
                middle = monotonic_ns()
                self.runner._dummy_run(32)
                torch.npu.synchronize()
                if sealed:
                    if not invoked or wrapper.aot_compiled_fn is not canary:
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                    wrapper.aot_compiled_fn = self.authorized
                delta = self.assert_no_aot_bypass(targets)
            triton_hooks.close()
        except BaseException:
            try:
                resources.finish(wrappers)
            finally:
                self.restore()
            raise
        resources.finish(wrappers)
        self.invalidate_ms = (middle - started) / 1e6
        self.recompile_ms = (monotonic_ns() - middle) / 1e6
        self.epoch += 1
        self.last_invalidation = {
            "aot_artifacts_loaded_delta": delta,
            "verified_shadow_aot_loaded_delta": self.shadow_hits,
            "shadow_finalize_calls": self.observe.shadow_finalize_calls if sealed else 0,
            "boot_aot_loaded_delta": 0,
            "unattributed_aot_loaded_delta": delta - self.shadow_hits,
            "shadow_artifact_sha256": self.shadow_sha,
            "wrappers_reset_count": len(wrappers),
            "aot_compile_disabled_count": len(targets),
            "cache_dir": self.config.cache_dir,
            "cache_key": key,
            "invalidate_ms": self.invalidate_ms,
            "recompile_ms": self.recompile_ms,
        }
        return self.last_invalidation.copy()

    def guard_loaders(self, stack):
        from vllm.compilation.counter import compilation_counter

        import torch

        compiler = getattr(torch, "compiler", None)
        if not callable(getattr(compiler, "load_compiled_function", None)) and not hasattr(
            compilation_counter, "num_aot_artifacts_loaded"
        ):
            raise CompilerInvalidationError("missing AOT load telemetry")
        guard = [0]
        self._loader_guard = guard
        stack.callback(setattr, self, "_loader_guard", None)

        def guarded(original, name):
            from threading import get_ident

            def block(*args, **kwargs):
                if (
                    name == "load_compiled_function"
                    and getattr(self, "_loading_thread", None) == get_ident()
                    and self._load_budget == 1
                ):
                    self._load_budget = 0
                    return original(*args, **kwargs)
                guard[0] += 1
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")

            return block

        for module, name in (
            (compiler, "load_compiled_function"),
            (getattr(torch, "_inductor", None), "aoti_load_package"),
        ):
            if callable(getattr(module, name, None)):
                stack.patch(module, name, guarded(getattr(module, name), name))

    def _loaded(self):
        from vllm.compilation.counter import compilation_counter

        value = getattr(compilation_counter, "num_aot_artifacts_loaded", None)
        if value is None and self._loader_guard is not None:
            return self._loader_guard[0]
        if type(value) is not int or value < 0:
            raise CompilerInvalidationError("missing AOT load telemetry")
        return value

    def check_trial_loads(self, before):
        from vllm.compilation.counter import compilation_counter

        if getattr(compilation_counter, "num_aot_artifacts_loaded", None) is not None and self._loaded() != before:
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")

    def assert_no_aot_bypass(self, targets=None) -> int:
        delta = self._loaded() - self.aot_loaded_before
        allowed = getattr(self, "authorized", None)
        if (
            delta
            or (self._loader_guard and self._loader_guard[0])
            or (
                allowed is not None
                and (
                    self._counts() != self.before
                    or self.observe.live_calls
                    or digest(self.observe.regions) != self.shadow_fx
                )
            )
            or any(
                getattr(m, "_allow_aot_compile", False) is not False
                or getattr(m, "was_aot_compile_fn_loaded_from_disk", False) is True
                or getattr(m, "aot_compiled_fn", None)
                is not (allowed if m is getattr(self, "authorized_owner", None) else None)
                for m in (self._last_targets if targets is None else targets)
            )
        ):
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD", server_untouched=False)
        return delta + getattr(self, "shadow_hits", 0)

    def has_snapshot(self, version):
        return version in self._versions

    def _counts(self):
        return self.counters.get("stats", {}).get("unique_graphs", 0), sum(
            self.counters.get("graph_break", {}).values()
        )

    def verify_recompiled(self, before_fingerprints):
        after = self.observe()
        graphs, breaks = (b - a if b >= a else b for a, b in zip(self.before, self._counts()))
        mode = _compilation_mode(self.config.mode)
        scoped = isinstance(self.observe, ScopedVllmBackendObserver)
        same = comparable(before_fingerprints, after["regions"]) if scoped else True
        unexpected = self._loaded() - self.aot_loaded_before
        boot = min(
            max(unexpected, 0),
            sum(
                getattr(m, "was_aot_compile_fn_loaded_from_disk", False) is True
                for m in self._last_targets
            ),
        )
        w = CompilerWitness(
            self.mode,
            mode,
            self.mode == mode,
            self.epoch,
            digest(before_fingerprints),
            digest(after["regions"]),
            graphs,
            breaks,
            self.observe.live_calls if self.shadow_hits else after.get("compilations", 0),
            after.get("cache_hit", False),
            after.get("piecewise_subgraphs", 0),
            after.get("fusion_matches", {}),
            aot_artifacts_loaded_delta=unexpected + self.shadow_hits,
            boot_aot_loaded_delta=boot,
            unattributed_aot_loaded_delta=unexpected - boot,
            verified_shadow_aot_loaded_delta=self.shadow_hits,
            expected_shadow_units=self.expected_units,
            shadow_artifact_sha256=self.shadow_sha,
            compiler_source="verified_shadow" if self.shadow_hits else "fresh_compile",
            wrappers_reset_count=self.last_invalidation["wrappers_reset_count"],
            before_domain="fx_ir" if same else "incomparable",
            region_domain="fx_ir",
            region_nodes=self.observe.nodes.copy() if scoped else {},
            marker_slots=tuple(self.observe.slots) if scoped else (),
            aot_compile_disabled_count=self.last_invalidation["aot_compile_disabled_count"],
        )
        return bool(
            before_fingerprints
            and after["regions"]
            and same
            and before_fingerprints != after["regions"]
            and (
                not scoped
                or all(
                    any(before_fingerprints.get(k) != after["regions"][k] for k in keys)
                    for keys in self.observe.slot_regions.values()
                )
            )
            and w.production_compatible
            and w.aot_artifacts_loaded_delta == self.shadow_hits
            and not w.compile_cache_hit
            and (
                not isinstance(self.observe, ScopedVllmBackendObserver)
                or self.shadow_hits
                or w.backend_compilations_delta > 0
            )
            and not breaks
        ), w

    def close_policy(self):
        if getattr(self, "_policy_undo", None):
            self._policy_undo.close()
        self._policy_undo = None

    def attach_resources(self, bank):
        if self._resources is not None:
            self._resources.attach(bank)

    def restore(self):
        self.authorized = self.authorized_owner = None
        self._undo.close()
        if self._resources is not None:
            self._resources()
            self._resources = None
        if self.build_cache:
            self.build_cache.finish(False)
        self.restore_envs = None
        self._policy_undo = None
        self.saved = []
        _prune_transient_compiler_caches()

    def aot_policy_clean(self, at_base):
        # A per-transaction snapshot can already contain the hot override.
        if at_base and (self._versions or self._disabled_aot):
            return False
        return all(
            vars(module).get("_allow_aot_compile", _MISSING)
            is (False if key in self._disabled_aot else boot)
            for key, (module, boot) in self._boot_aot_allow.items()
        )

    def restore_boot_policy(self):
        if self._versions:
            raise RecoveryRequired("committed compiler history remains at Base")
        for key in self._disabled_aot:
            module, boot = self._boot_aot_allow[key]
            _restore_attributes(module, {"_allow_aot_compile": boot})
        self._disabled_aot.clear()

    def commit(self, version, rollback_of=None):
        # Preserve the canary's callable and cleared stale AOT handle. Only an
        # abort may rewind wrapper state. Only Base may load boot artifacts.
        self.authorized = self.authorized_owner = None
        self.close_policy()
        if self.build_cache:
            self.build_cache.finish(True)
        self.restore_envs = None
        self._disabled_aot.update(map(id, self._last_targets))
        if rollback_of is None:
            self._versions = [*self._versions[-(getattr(self, "capacity", 2)-1):], version]
        else:
            self._versions = [] if version == "Base" else [version]
            if version == "Base":
                self.restore_boot_policy()
        self._undo = ExitStack()
        self.saved = []
        if self._unbanked is not None:
            self._unbanked()
            self._unbanked = None
        if self._resources is not None:
            if self._resources.refs == 1:
                # A standalone hook has no graph pool to own the live executable.
                self._unbanked = self._resources
            else:
                self._resources()
            self._resources = None
        _prune_transient_compiler_caches()

    def complete_policy(self, version, *, resident_versions=None, restored=False):
        """Reconcile AOT permissions only after the committed bank set is final."""
        if version == "Base":
            self._versions.clear()
            self.restore_boot_policy()
        elif resident_versions is not None:
            self._versions = list(resident_versions)
            if restored:
                self._disabled_aot.update(self._boot_aot_allow)
