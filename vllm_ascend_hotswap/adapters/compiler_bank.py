"""A snapshot lives on its graph bank. There is no independent version cache."""

from dataclasses import dataclass, replace
from types import CellType, CodeType, FunctionType, MethodType, MemberDescriptorType
import dis
import marshal
from functools import partial
from collections import Counter
import copy
import sys
import os

from ..core.types import CompilerWitness, ConsistencyError, digest
from .compiler import _MISSING, _restore_attributes, ScopedVllmBackendObserver
from .fingerprint import Semantic
from .markers import validate_storage

FIELDS = (
    "_compiled_callable",
    "_compiled_bytecode",
    "compiled",
    "first_compile",
    "compiled_codes",
    "_allow_aot_compile",
    "aot_compiled_fn",
    "was_aot_compile_fn_loaded_from_disk",
    "_aot_compilation_path",
    "_aot_cache_dir",
)


def wrappers(runner):
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    root = runner.get_model()
    models = [root, getattr(getattr(runner, "speculator", None), "model", None)]
    tree = {
        id(m): m
        for model in models
        if model is not None
        for m in (model, *getattr(model, "modules", lambda: ())())
    }
    return tuple(
        m
        for m in tree.values()
        if isinstance(m, TorchCompileWithNoGuardsWrapper) or hasattr(m, "_allow_aot_compile")
    )


def state(modules):
    return tuple(
        {
            k: copy.copy(v) if isinstance(v, (list, dict, set)) else v
            for k in FIELDS
            for v in [vars(m).get(k, _MISSING)]
        }
        for m in modules
    )


def _global_names(code):
    names = {op.argval for op in dis.get_instructions(code)
             if op.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
    for const in code.co_consts:
        if isinstance(const, CodeType):
            names.update(_global_names(const))
    return names


def executable(rows):
    """Seal resident executables, including mutable Python inputs to their code.

    Unlike portable FX fingerprints, a bank can only be restored into its
    original process. Opaque handles and module owners must stay resident.
    """
    torch = sys.modules.get("torch")
    tensor = getattr(torch, "Tensor", ())
    module = getattr(getattr(torch, "nn", None), "Module", ())
    seen = {}

    def stamp(value):
        if value is _MISSING:
            return ["missing"]
        cls = type(value)
        if cls in (str, int, bool, type(None)):
            return [cls.__name__, value]
        if cls in (float, complex, bytes, CodeType):
            # Marshal v2 has no reference-count dependent sharing flags.
            return [cls.__name__, digest(marshal.dumps(value, 2).hex())]
        key = id(value)
        if key in seen:
            return ["ref", seen[key]]
        seen[key] = len(seen)
        kind = (cls.__module__, cls.__qualname__)
        resident = ["resident", kind, key]
        if isinstance(value, tensor):
            return [*resident, value.data_ptr(), list(value.shape), list(value.stride()), str(value.dtype)]
        if isinstance(value, (type, module)) or cls.__module__.startswith(("torch.", "torch_npu.")):
            return resident
        if isinstance(value, CellType):
            try:
                item = value.cell_contents
            except ValueError:
                return ["empty_cell"]
            return ["cell", stamp(item)]
        if isinstance(value, (tuple, list)):
            return [kind, [stamp(item) for item in value]]
        if isinstance(value, dict):
            return [kind, [(stamp(k), stamp(v)) for k, v in value.items()]]
        if isinstance(value, (set, frozenset)):
            return [kind, [stamp(item) for item in sorted(value, key=id)]]
        if isinstance(value, MethodType):
            return [*resident, stamp(value.__func__), stamp(value.__self__)]
        if isinstance(value, partial):
            return [*resident, stamp(value.func), stamp(value.args), stamp(value.keywords)]
        if isinstance(value, FunctionType):
            code = value.__code__
            # Dynamo wrappers inherit the user's __module__ via wraps. Their
            # defining globals contain process-wide caches reset by other jobs.
            namespace = value.__globals__
            owner = namespace.get("__name__", "")
            framework = owner.partition(".")[0] in ("torch", "torch_npu")
            bindings = [] if framework else [
                (name, stamp(namespace.get(name, _MISSING)))
                for name in sorted(_global_names(code))
            ]
            return [*resident, stamp(code), stamp(value.__defaults__), stamp(value.__kwdefaults__),
                    stamp(value.__closure__), bindings]
        call = getattr(cls, "__call__", None)
        if isinstance(call, FunctionType):
            # Seal inputs actually read by the implementation. Runtime
            # bookkeeping (for example, call logs) can change on every replay.
            fields = getattr(value, "__dict__", {})
            inputs = []
            for name in sorted(set(call.__code__.co_names)):
                if name in fields:
                    inputs.append((name, stamp(fields[name])))
                elif name == "__dict__":
                    inputs.append((name, stamp(fields)))
                else:
                    field = vars(cls).get(name)
                    if isinstance(field, MemberDescriptorType):
                        inputs.append((name, stamp(getattr(value, name, _MISSING))))
            return [*resident, stamp(call), inputs]
        return resident

    return digest([stamp(row) for row in rows])


def configuration(worker):
    cfg = worker.cfg
    mc, pc, cc = cfg.model_config, cfg.parallel_config, cfg.compilation_config

    def fields(obj, names):
        return {k: Semantic()(getattr(obj, k, None)) for k in names}

    return dict(
        model=fields(mc, ("model", "dtype", "quantization", "enforce_eager")),
        model_config=digest(mc.hf_config.to_dict()),
        parallel=fields(
            pc,
            (
                "tensor_parallel_size",
                "data_parallel_size",
                "enable_expert_parallel",
                "pipeline_parallel_size",
            ),
        ),
        compile=fields(
            cc, ("mode", "backend", "cudagraph_mode", "custom_ops", "pass_config", "backend_config")
        ),
        extra=Semantic()(getattr(cfg, "additional_config", None)),
        descriptors=worker.caps.descriptors,
        abi=sys.implementation.cache_tag,
        cann=os.getenv("VAHS_CANN_VERSION", os.getenv("ASCEND_TOOLKIT_HOME", "")),
        versions={
            name: str(getattr(sys.modules.get(name), "__version__", None))
            for name in ("torch", "torch_npu", "vllm", "vllm_ascend", "triton")
        },
        schema="vahs_witness::mark_slot(int slot_id) -> ()",
    )


def ownership(worker, bank):
    pointers = digest([p.data_ptr() for _, p in worker.model.named_parameters()])
    if pointers != worker.identity.param_pointers_digest or worker.runner.get_model() is not worker.model:
        raise ConsistencyError("model or weight address drift")
    matrix = bank.symbol_bucket_markers
    validate_storage((matrix, bank.symbol_bucket_tags))
    return digest(
        [
            worker.identity,
            id(worker.model),
            id(bank.manager),
            id(bank.manager.pool),
            id(bank.params),
            bank.descriptor_graphs,
            bank.symbol_bucket_tags,
            {s: {k: [id(v), v.data_ptr()] for k, v in row.items()} for s, row in matrix.items()},
        ]
    )


@dataclass(frozen=True)
class CompilerSnapshot:
    version: str
    parent_version: str
    incarnation: object
    compiler_epoch: int
    code_sha256: str
    config_sha256: str
    artifact_sha256: str
    owners: tuple
    attributes: tuple
    regions: dict
    matches: dict
    marker_slots: tuple
    ownership: str
    seal: str = ""

    def checksum(self):
        return digest(
            [
                self.version,
                self.parent_version,
                self.incarnation,
                self.compiler_epoch,
                self.code_sha256,
                self.config_sha256,
                self.artifact_sha256,
                self.owners,
                self.regions,
                self.matches,
                self.marker_slots,
                self.ownership,
            ]
        )


class CompilerSnapshotBank:
    def __init__(self, pool):
        self.pool = pool

    @property
    def max_banks(self):
        return self.pool.max_banks

    def inventory(self):
        return {k for k, b in self.pool.committed_banks.items() if b.compiler_snapshot is not None}

    def reserve(self, version):
        # Staging owns a separate slot. Keep both the baseline and the serving
        # parent intact through every negative vote, including failed prewarms.
        self.pool.eviction_candidate(version, prewarm=True)

    def save(self, worker, bank, code, parent, regions=None):
        hook = worker.hook
        modules = wrappers(worker.runner)
        rows = state(modules)
        if not modules or not any(
            row[k] is not _MISSING and row[k] is not None
            for row in rows
            for k in ("_compiled_bytecode", "_compiled_callable", "aot_compiled_fn", "compiled_codes")
        ):
            raise ConsistencyError("missing executable wrapper state")
        obs = hook.observe()
        snap = CompilerSnapshot(
            bank.version,
            parent,
            worker.identity,
            hook.epoch,
            code,
            digest(configuration(worker)),
            executable(rows),
            tuple((id(m), id(type(m))) for m in modules),
            rows,
            copy.deepcopy(regions or obs["regions"]),
            dict(obs.get("fusion_matches", {})),
            tuple(getattr(hook.observe, "slots", ())),
            ownership(worker, bank),
        )
        bank.compiler_snapshot = replace(snap, seal=snap.checksum())

    def validate(self, worker, bank, code):
        snap = bank.compiler_snapshot
        modules = wrappers(worker.runner)
        if (
            not snap
            or snap.version != bank.version
            or snap.incarnation != worker.identity
            or snap.seal != snap.checksum()
            or snap.code_sha256 != code
            or snap.config_sha256 != digest(configuration(worker))
            or snap.ownership != ownership(worker, bank)
            or bank.manager.graphs.keys() != bank.descriptors.keys()
            or any(bank.manager.graphs[key] is not lease.graph for key, lease in bank.descriptors.items())
            or snap.owners != tuple((id(m), id(type(m))) for m in modules)
            or snap.artifact_sha256 != executable(snap.attributes)
        ):
            raise ConsistencyError("compiler snapshot mismatch")
        return snap, modules

    def restore(self, worker, bank, code):
        snap, modules = self.validate(worker, bank, code)
        hook = worker.hook
        before = hook.fingerprint_regions()
        for module, attrs in zip(modules, snap.attributes, strict=True):
            _restore_attributes(
                module,
                {k: copy.copy(v) if isinstance(v, (list, dict, set)) else v for k, v in attrs.items()},
            )
        if executable(state(modules)) != snap.artifact_sha256:
            raise ConsistencyError("restored wrapper digest mismatch")
        if isinstance(hook.observe, ScopedVllmBackendObserver):
            hook.observe.restore(snap.regions.copy(), Counter(snap.matches), slots=snap.marker_slots)
        hook.epoch += 1
        hook.invalidate_ms = hook.recompile_ms = 0.0
        mode = str(int(hook.config.mode))
        return CompilerWitness(
            mode,
            mode,
            True,
            hook.epoch,
            digest(before),
            digest(snap.regions),
            compiler_source="snapshot_restore",
            executable_sha256=snap.artifact_sha256,
            fx_fusion_pass_matches=snap.matches,
            marker_slots=snap.marker_slots,
            before_domain="fx_ir",
            region_domain="fx_ir",
        )
