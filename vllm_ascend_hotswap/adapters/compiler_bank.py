"""A snapshot lives on its graph bank. There is no independent version cache."""

from dataclasses import dataclass, replace
from types import CodeType, FunctionType, MethodType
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


def executable(rows):
    semantic = Semantic()

    def stamp(value):
        if value is _MISSING:
            return ["missing"]
        if isinstance(value, (tuple, list)):
            return [stamp(v) for v in value]
        if isinstance(value, dict):
            return [(stamp(k), stamp(v)) for k, v in value.items()]
        if isinstance(value, (FunctionType, MethodType, partial)):
            # Keep the resident callable identity guard as well as hashing
            # defaults, closure cells and referenced globals (including cycles).
            return [id(value), semantic(value)]
        if value is None or isinstance(value, (int, float, str, bool, bytes, CodeType, set)):
            return semantic(value)
        code = getattr(value, "__code__", None)
        return [id(value), Semantic()(code)]

    return digest([{k: stamp(v) for k, v in row.items()} for row in rows])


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
