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
from itertools import chain
from contextlib import ExitStack
from importlib import import_module
from time import monotonic_ns
from pathlib import Path
from typing import Callable, Any
import os
import re
from types import CodeType
import tempfile
import hashlib
from collections import Counter, deque


def _norm_consumers(items):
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
            elif re.search(r"(?:^|[. '])(?:npu_)?quantize(?:$|[. '])", target):
                ends.add("quantize")
            elif re.search(
                r"(?:^|[. '])(view|_unsafe_view|reshape|transpose|contiguous)(?:$|[. '])", target
            ):
                todo.append((user, depth + 1))
            else:
                return set()
    return ends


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
        ends = _norm_consumers(items)
        add = group == "add_rmsnorm_quant"
        if ends == ({"quantize"} if add else {"rotary"}):
            matches[group + "_norms"] += 1
            matches["fusible_" + group + "_edges"] += 1
        elif ends == {"output"} or (not add and ends == {"quantize"}):
            matches[group + "_boundaries"] += 1
        else:
            matches["unclassified_norms"] += 1
    if trace is not None:
        trace.extend(lines)
    return digest(lines), matches


def validate_w8a8_fusions(counts):
    if (
        counts.get("unclassified_norms", 0)
        or counts.get("add_rmsnorm_quant_boundaries", 0) > 1
        or counts.get("qknorm_rope_boundaries", 0) > 2
    ):
        raise ConsistencyError("unclassified or excess W8A8 norm boundaries")
    for group in ("add_rmsnorm_quant", "qknorm_rope"):
        total = counts.get(group + "_norms", 0)
        if total <= 0 or total != counts.get("fusible_" + group + "_edges", 0):
            raise ConsistencyError("unproved W8A8 fusion boundary: " + group)


def _boot_region(module, i):
    parts = []
    for name in ("_compiled_callable", "_compiled_bytecode", "compiled_codes", "aot_compiled_fn"):
        item = getattr(module, name, None)
        for obj in item if isinstance(item, (list, tuple)) else (item,):
            if obj is None:
                continue
            code = obj if isinstance(obj, (CodeType, bytes)) else getattr(obj, "__code__", None)
            if code is None:
                code = getattr(getattr(obj, "__call__", None), "__code__", None)
            if isinstance(code, (CodeType, bytes)):
                parts.append((name, digest(Semantic()(code))))
    path = getattr(module, "_aot_compilation_path", None)
    has_aot = (
        getattr(module, "was_aot_compile_fn_loaded_from_disk", False) is not False
        or getattr(module, "aot_compiled_fn", None) is not None
    )
    if isinstance(path, (str, os.PathLike)) and path:
        try:
            with Path(path).open("rb") as f:
                has_aot = True  # Any failure after opening the artifact is fatal.
                parts.append(("aot", hashlib.file_digest(f, "sha256").hexdigest()))
        except (FileNotFoundError, IsADirectoryError) as exc:
            # vLLM can reserve a destination without ever saving an artifact.
            # Only an unused destination can fall back to fenced Base FX.
            if has_aot:
                raise ConsistencyError("unreadable boot AOT") from exc
        except OSError as exc:
            raise ConsistencyError("unreadable boot AOT") from exc
    return region("boot_aot" if has_aot else "boot_bytecode", i, digest(parts))


class ScopedVllmBackendObserver:
    def __init__(self, runner):
        self.runner = runner
        self.regions = {}
        self.matches = Counter()
        self.nodes, self.slots = {}, []
        self.slot_regions = {}
        self.live_calls = 0

    def restore(self, regions, matches, nodes=None, slots=()):
        self.nodes, self.slots = nodes or {}, list(slots)
        self.regions, self.matches = regions, matches
        self.slot_regions = {}

    def attach(self, stack):
        from vllm.compilation.backends import VllmBackend

        original = VllmBackend.__call__
        self.regions.clear()
        self.matches.clear()
        self.nodes, self.slots = {}, []
        self.slot_regions = {}

        self.live_calls = 0

        def traced(backend, graph, *args, **kw):
            self.live_calls += 1
            key = str(len(self.regions))
            first_slot = len(self.slots)
            implementations = []
            fingerprint, matches = _analyze_fx_graph(
                graph, trace=self.nodes.setdefault(key, []), slots=self.slots, implementations=implementations
            )
            for slot in self.slots[first_slot:]:
                self.slot_regions.setdefault(slot, set()).add(key)
            self.regions[key] = region("fx_ir", key, fingerprint)
            if implementations:
                self.regions[key]["implementation_sha256"] = digest(implementations)
            self.matches.update(matches)
            return original(backend, graph, *args, **kw)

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


_MISSING = object()


def _patch_vllm_envs(overrides: dict[str, tuple[str, Any]]) -> Callable[[], None]:
    """vLLM may already have cached typed values via module __getattr__."""
    cached = vars(import_module("vllm.envs"))
    saved = [
        (mapping, k, mapping.get(k, _MISSING)) for k in overrides for mapping in (os.environ, cached)
    ]

    def restore():
        for mapping, key, value in saved:
            if value is _MISSING:
                mapping.pop(key, None)
            else:
                mapping[key] = value
        for mapping, key, value in saved:
            actual = mapping.get(key, _MISSING)
            if actual != value if mapping is os.environ else actual is not value:
                raise RecoveryRequired(f"leaked compiler setting {key}")

    try:
        for key, (text, typed) in overrides.items():
            os.environ[key] = text
            cached[key] = typed
    except BaseException:
        restore()
        raise
    return restore


def _restore_attributes(owner, attrs):
    for name, value in attrs.items():
        if value is _MISSING:
            if name in vars(owner):
                delattr(owner, name)
        else:
            setattr(owner, name, value)
    if any(vars(owner).get(k, _MISSING) is not v for k, v in attrs.items()):
        raise RecoveryRequired("attribute restoration failed")


class NativeCompilerCacheHook:
    """Invalidate a wrapper tree. The observer must fingerprint actual lowered IR, never source."""

    def __init__(self, runner, observe, lowered_ops, *, opaque_ops=()):
        self.opaque_ops = tuple(opaque_ops)
        self.runner, self.observe, self.ops = runner, observe, lowered_ops
        self.config = runner.vllm_config.compilation_config
        root = self.config.cache_dir or os.getenv("VLLM_CACHE_ROOT") or tempfile.gettempdir()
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
        self._last_targets = []
        self._boot_aot_allow = {}
        self._disabled_aot = set()
        self._versions = []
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
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper, reset_compile_wrapper
        from vllm.config import set_current_vllm_config

        started = monotonic_ns()
        model = self.runner.get_model()
        self.mode = _compilation_mode(self.config.mode)
        # Snapshot the recursive walk before reset can mutate the tree. Include
        # the root even for custom walkers and reset shared wrappers only once.
        walk = getattr(model, "modules", None)
        children = walk() if callable(walk) else None
        try:
            iterator = iter(children)
        except TypeError:  # A plain mock may expose a non-iterable modules() result.
            iterator = iter(())
        modules = {id(m): m for m in chain((model,), iterator)}.values()
        draft = getattr(getattr(self.runner, "speculator", None), "model", None)
        if draft is not None and callable(getattr(type(draft), "modules", None)):
            modules = {id(m): m for m in chain(modules, (draft,), draft.modules())}.values()
        wrappers = [m for m in modules if isinstance(m, TorchCompileWithNoGuardsWrapper)]
        targets = list(wrappers)
        if not isinstance(model, TorchCompileWithNoGuardsWrapper) and hasattr(
            model, "_allow_aot_compile"
        ):
            targets.append(model)
        if self.mode != "0" and not wrappers:
            raise CompilerInvalidationError(
                f"mode={self.mode}: no TorchCompileWithNoGuardsWrapper found for invalidation"
            )
        keys = (
            "_compiled_callable",
            "_compiled_bytecode",
            "compiled_codes",
            "compiled",
            "first_compile",
            "_allow_aot_compile",
            "aot_compiled_fn",
            "was_aot_compile_fn_loaded_from_disk",
            "_aot_compilation_path",
            "_aot_cache_dir",
        )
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
        overrides = {
            "VLLM_DISABLE_COMPILE_CACHE": ("1", True),
            "VLLM_USE_AOT_COMPILE": ("0", False),
            "VLLM_USE_MEGA_AOT_ARTIFACT": ("0", False),
            "VLLM_CACHE_ROOT": (cache_dir, cache_dir),
            "ASCEND_CACHE_PATH": (local_dir, local_dir),
            "TORCHINDUCTOR_CACHE_DIR": (inductor_dir, inductor_dir),
        }
        self._last_targets = targets
        self._undo = ExitStack()
        self._undo.callback(setattr, self, "epoch", self.epoch)
        self._policy_undo = self._undo.enter_context(HookStack())
        try:
            if isinstance(self.observe, ScopedVllmBackendObserver):
                prior = (
                    self.observe.regions.copy(),
                    self.observe.matches.copy(),
                    self.observe.nodes,
                    self.observe.slots,
                )
                self._undo.callback(self.observe.restore, *prior)
                self.observe.attach(self._policy_undo)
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
            with set_current_vllm_config(self.runner.vllm_config):
                for module in targets:
                    module._allow_aot_compile = False
                for wrapper in wrappers:
                    wrapper._allow_aot_compile = False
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
                load = getattr(getattr(torch, "compiler", None), "load_compiled_function", None)
                self.guard_loaders(self._policy_undo)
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
                    fx = manifest["fx"]
                    self.observe.restore(
                        fx["regions"].copy(), Counter(fx["matches"]), fx["nodes"], fx["slots"]
                    )
                    self.observe.slot_regions = {int(k): set(v) for k, v in fx["slot_regions"].items()}
                    self.shadow_sha = manifest["artifact_sha256"]
                    self.shadow_fx = manifest["canonical_fx_digest"]
                    wrapper = wrappers[0]
                    from threading import get_ident

                    self._loading_thread = get_ident()
                    try:
                        self.authorized = load(io.BytesIO(payload), f_globals=wrapper.forward.__globals__)
                        with maybe_use_cudagraph_partition_wrapper(wrapper.vllm_config):
                            self.authorized._artifacts.compiled_fn.finalize_loading(wrapper.vllm_config)
                    finally:
                        self._loading_thread = None
                    if not callable(self.authorized):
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
        except BaseException:
            self.restore()
            raise
        self.invalidate_ms = (middle - started) / 1e6
        self.recompile_ms = (monotonic_ns() - middle) / 1e6
        self.epoch += 1
        self.last_invalidation = {
            "aot_artifacts_loaded_delta": delta,
            "verified_shadow_aot_loaded_delta": self.shadow_hits,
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
        if not callable(getattr(compiler, "load_compiled_function", None)):
            if hasattr(compilation_counter, "num_aot_artifacts_loaded"):
                return
            raise CompilerInvalidationError("missing AOT load telemetry")
        guard = [0]
        self._loader_guard = guard
        stack.callback(setattr, self, "_loader_guard", None)

        def guarded(original):
            from threading import get_ident

            def block(*args, **kwargs):
                if getattr(self, "_loading_thread", None) == get_ident():
                    return original(*args, **kwargs)
                guard[0] += 1
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")

            return block

        for module, name in (
            (compiler, "load_compiled_function"),
            (getattr(torch, "_inductor", None), "aoti_load_package"),
        ):
            if callable(getattr(module, name, None)):
                stack.patch(module, name, guarded(getattr(module, name)))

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

    def restore(self):
        self.authorized = self.authorized_owner = None
        self._undo.close()
        if self.build_cache:
            self.build_cache.finish(False)
        self.restore_envs = None
        self._policy_undo = None
        self.saved = []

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
