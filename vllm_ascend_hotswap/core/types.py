"""Immutable wire types shared by coordinators, workers and observers."""

from dataclasses import dataclass, field, asdict, fields, is_dataclass
from enum import Enum, IntEnum
import hashlib
import json
from typing import Any, Literal


class HotSwapTier(IntEnum):
    L1_HOT_FAST = 1
    L2_HOT_GRAPH = 2

    L3_RUNTIME_RECONFIG = 3

    L4_GENERATION_SWAP = 4

    REJECT = 5


class Verdict(str, Enum):
    """Transaction terminal lattice (#7 Axiom 1). Bare ok=True is NEVER a valid acceptance verdict."""

    PREWARMED = "PREWARMED"
    HOT_VERIFIED = "HOT_VERIFIED"
    RECOMPILED_VERIFIED = "RECOMPILED_VERIFIED"
    GENERATION_VERIFIED = "GENERATION_VERIFIED"
    UNREACHABLE = "UNREACHABLE"
    UNVERIFIED = "UNVERIFIED"
    RESTORE_VERIFIED = "RESTORE_VERIFIED"
    REJECTED = "REJECTED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"


class StateCompatibility(str, Enum):
    """Cache/state compatibility across version switch (#7 Class E). Default is INCOMPATIBLE."""

    IDENTICAL = "identical"
    REBUILDABLE = "rebuildable"
    INCOMPATIBLE = "incompatible"


class BankState(str, Enum):
    """Explicit graph bank lifecycle (#7 BUG-05/06). Only ACTIVE/VALIDATED/PREWARMED are reusable."""

    BUILDING = "building"
    PREWARMED = "prewarmed"
    VALIDATED = "validated"
    ACTIVE = "active"
    RETIRED = "retired"
    ABORTED = "aborted"
    POISONED = "poisoned"


@dataclass(frozen=True)
class TxEnvelope:
    """Fencing & ordering envelope carried on EVERY adapter primitive call (Class C)."""

    controller_term: int
    tx_id: str
    base_epoch: int
    target_epoch: int
    participant_set_digest: str
    manifest_digest: str
    cmd_seq: int


@dataclass(frozen=True)
class LogicalState:
    """Invariant across a valid worker restart on the same committed head (BUG-07 HSB-N36)."""

    version: str
    manifest_digest: str
    model_ref: str
    config_sha256: str
    dtype: str
    tp_size: int
    dp_size: int
    pp_size: int
    ep_enabled: bool
    nparam: int
    weight_content_digest: str
    scheduler_limits: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhysicalIncarnation:
    """Composite per-process identity (BUG-07, BUG-11 & HSB v3.1 rank_key()).
    MUST STRICTLY CHANGE on confirm_restart(). Replaces global PID uniqueness so
    multi-node containers sharing PID 42 work cleanly.
    """

    rank: int
    global_rank: int
    tp_rank: int
    dp_rank: int
    pp_rank: int
    ep_rank: int
    node_uuid: str
    container_ns: str
    pid: int
    proc_start_time: str
    worker_uuid: str
    device_uuid: str
    param_pointers_digest: str
    incarnation_epoch: int

    def process_key(self) -> tuple[str, str, int, str]:
        return (self.node_uuid, self.container_ns, self.pid, self.proc_start_time)

    def to_hsb_worker(self) -> dict[str, str | int]:
        """Exact 9-key dict required by hotswap-bench/hsb/observer.py:rank_key()."""
        return {
            "host_id": self.node_uuid,
            "process_epoch": f"{self.pid}:{self.proc_start_time}:{self.incarnation_epoch}",
            "worker_id": self.worker_uuid,
            "device_uuid": self.device_uuid,
            "global_rank": self.global_rank,
            "tp_rank": self.tp_rank,
            "dp_rank": self.dp_rank,
            "pp_rank": self.pp_rank,
            "ep_rank": self.ep_rank,
        }


def strict_rpc_ok(reply: Any) -> bool:
    """Fixes BUG-09 (HSB-N08): bool({'ok': False}) is True in Python!
    Only literal True or {'ok': True} without error evaluates truthy.
    """
    if reply is True:
        return True
    if isinstance(reply, dict):
        return reply.get("ok") is True and not reply.get("error")
    return False


@dataclass(frozen=True)
class MemorySnapshot:
    """Strict separation of HBM/device vs host RSS/VMA (#6 Schema 3/5, #7 Axiom 6)."""

    device_mb: float = 0.0
    allocated_mb: float = 0.0
    reserved_mb: float = 0.0
    allocator_segments: int = 0
    inactive_split_bytes: int = 0
    num_alloc_retries: int = 0
    num_ooms: int = 0
    rss_kib: int = 0
    maps_count: int = 0
    fd_count: int = 0


@dataclass(frozen=True)
class PhaseTimings:
    """Disjoint switch timing breakdown (#6 Section 1.1 & Schema 3/4, HSB gates.phase_times)."""

    drain_ms: float = 0.0
    compile_ms: float = 0.0
    invalidate_ms: float = 0.0
    recompile_ms: float = 0.0
    capture_ms: float = 0.0
    activate_ms: float = 0.0
    verify_ms: float = 0.0
    commit_ms: float = 0.0
    rollback_ms: float = 0.0
    clean_recapture_ms: float = 0.0
    clean_verify_ms: float = 0.0
    recovery_ms: float = 0.0
    pause_to_resume_ms: float = 0.0
    wall_ms: float = 0.0
    # Nested in verify_ms / clean_verify_ms. Never add this to the phase sum.
    witness_ms: float = 0.0

    @property
    def switch_ms(self) -> float:
        """Diagnostic only. The rollback SLA includes the entire witness window."""
        return self.wall_ms - self.witness_ms

    @property
    def phase_sum_valid(self) -> bool:
        total = (
            self.drain_ms
            + self.compile_ms
            + self.invalidate_ms
            + self.recompile_ms
            + self.capture_ms
            + self.activate_ms
            + self.verify_ms
            + self.commit_ms
            + self.rollback_ms
            + self.clean_recapture_ms
            + self.clean_verify_ms
            + self.recovery_ms
        )
        return (
            all(t >= 0 for t in vars(self).values())
            and self.witness_ms <= min(self.wall_ms, self.verify_ms + self.clean_verify_ms + 1e-6)
            and total <= self.wall_ms * 1.01 + 1e-6
        )


@dataclass(frozen=True)
class CompilerWitness:
    """Compiler, Dynamo, and FX fusion telemetry (#6 Schema 2/4, #7 BUG-08 & Class B)."""

    compilation_mode_before: str
    compilation_mode_after: str
    production_compatible: bool
    compiler_epoch: int
    compiler_artifact_digest_before: str | None
    compiler_artifact_digest_after: str | None
    dynamo_unique_graphs_delta: int = 0
    dynamo_graph_breaks_delta: int = 0
    backend_compilations_delta: int = 0
    compile_cache_hit: bool = False
    piecewise_subgraphs: int = 0
    fx_fusion_pass_matches: dict[str, int] = field(default_factory=dict)
    aot_artifacts_loaded_delta: int = 0
    wrappers_reset_count: int = 0
    aot_compile_disabled_count: int = 0
    compiler_source: str = "fresh_compile"
    region_domain: str = ""
    before_domain: str = ""
    region_nodes: dict[str, list] = field(default_factory=dict)
    executable_sha256: str = ""
    marker_slots: tuple[int, ...] = ()
    boot_aot_loaded_delta: int = 0
    verified_shadow_aot_loaded_delta: int = 0
    unattributed_aot_loaded_delta: int = 0
    expected_shadow_units: int = 0
    shadow_artifact_sha256: str = ""


@dataclass(frozen=True)
class ModulePatch:
    module_name: str
    rel_path: str
    original_source: str
    new_source: str


@dataclass(frozen=True)
class NativeArtifactRef:
    name: str
    path: str
    sha256: str
    abi_tag: str
    target_symbol: str


@dataclass(frozen=True)
class PatchIntent:
    base_version: str
    modules: tuple[ModulePatch, ...] = ()
    slots: dict[str, str] = field(default_factory=dict)
    launch_updates: dict[str, Any] = field(default_factory=dict)
    env_updates: dict[str, str | None] = field(default_factory=dict)
    native_artifacts: tuple[NativeArtifactRef, ...] = ()
    requested_tier: HotSwapTier | None = None
    requested_recapture: bool | None = None
    state_compatibility: StateCompatibility = StateCompatibility.INCOMPATIBLE
    target_buckets: tuple[int, ...] | None = None
    expected_ranks: frozenset[int] | None = None
    strict_no_downgrade: bool = True
    recapture_clean_graph: bool = False
    parent_native_artifacts: tuple[NativeArtifactRef, ...] = ()


@dataclass(frozen=True)
class PlanResult:
    required_tier: HotSwapTier
    requested_tier: HotSwapTier | None
    effective_tier: HotSwapTier
    recapture_decode_graph: bool
    requires_compiler_invalidation: bool
    requires_full_drain: bool
    state_compatibility: StateCompatibility
    affected_slots: tuple[str, ...]
    affected_symbols: tuple[str, ...]
    affected_buckets: tuple[int, ...] | None
    deleted_members: tuple[str, ...]
    compiled_ops_detected: tuple[str, ...]
    escaped_references: tuple[str, ...] = ()
    downgrade_blocked: bool = False
    reasons: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    launch_updates: dict[str, Any] = field(default_factory=dict)
    rollback: bool = False
    min_replays: int = 2
    captured_buckets: tuple[int, ...] = ()
    active_buckets: tuple[int, ...] = ()
    excluded_buckets: tuple[int, ...] = ()
    executable_targets: tuple[str, ...] = ()
    auxiliary_symbols: tuple[str, ...] = ()
    dependencies: dict[str, list[str]] = field(default_factory=dict)
    descriptors: dict[str, list[int]] = field(default_factory=dict)
    excluded_descriptors: tuple[str, ...] = ()
    draft_targets: tuple[str, ...] = ()
    recapture_clean_graph: bool = False


@dataclass(frozen=True)
class AdapterCapabilities:
    engine_kind: str
    graph_mode: str
    compilation_mode: str
    enforce_eager: bool
    captured_buckets: tuple[int, ...]
    supports_selective_recapture: bool = False
    supports_online_shadow_prepare: bool = False
    supports_isolated_device_shadow: bool = False
    supports_compiler_invalidation: bool = False
    supports_l4_generation_swap: bool = False
    opaque_ops: tuple[str, ...] = ()
    compiled_lowered_ops: tuple[str, ...] = ()
    max_banks: int = 2
    eviction_policy: Literal["deferred_on_commit"] = "deferred_on_commit"
    evict_on_rollback: bool = True
    descriptors: dict[str, list[int]] = field(default_factory=dict)
    draft_classes: tuple[str, ...] = ()
    prefix_cache: bool = False

    def __post_init__(self):
        if (
            type(self.max_banks) is not int
            or self.max_banks not in (2, 3)
            or self.evict_on_rollback is not True
            or self.eviction_policy != "deferred_on_commit"
        ):
            raise ValueError("need two or three banks with rollback eviction")


@dataclass(frozen=True)
class PauseReceipt:
    tx_id: str
    fence_token: str
    drained_requests: int
    running_after_drain: int
    waiting_after_drain: int
    pause_started_ns: int
    drain_ms: float


@dataclass(frozen=True)
class ExecutionUnitWitness:
    """1-to-1 compliant with hotswap-bench/hsb/gates.py:execution() & Lab.emit_execution().
    All artifact digests MUST be bare 64-char lowercase hex (`^[a-f0-9]{64}$`, NO `sha256:` prefix).
    """

    rank: int
    dp_rank: int
    worker: dict[str, str | int]
    installed_artifact: str
    expected_artifact: str
    graph_artifact: str | None
    graph_map_digest: str | None
    request_id: str | None
    capture_hits: int
    infer_hits: int
    candidate_hits: int
    graph_replays: int
    snapshot_replays: int | None
    decode_python_calls_delta: int
    device_marker_delta: int
    other_markers_delta: int = 0
    dispatched_buckets: tuple[int, ...] = ()
    batch_id: str | None = None
    batch: int | None = None


@dataclass(frozen=True)
class RankWitness:
    rank: int
    dp_rank: int
    version: str
    pending_tx: str | None
    incarnation: PhysicalIncarnation
    logical_state: LogicalState
    capture_call_counts: dict[str, int]
    infer_call_counts: dict[str, int]
    eager_call_counts: dict[str, int]
    stream_state_unknown: bool
    device_markers: dict[str, int]
    graph_replays: int
    decode_python_calls: int
    dynamo_graph_breaks_delta: int
    active_bank_count: int
    bank_states: dict[str, str]
    graph_map: dict[str, int]
    compiler_witness: CompilerWitness | None = None
    memory: MemorySnapshot = field(default_factory=MemorySnapshot)
    execution_unit: ExecutionUnitWitness | None = None
    bucket_markers: dict[str, int] = field(default_factory=dict)
    runtime_readback: dict[str, Any] | None = None
    markerless: bool = False
    code_fingerprint: str = ""
    base_graph_map: dict[str, int] = field(default_factory=dict)
    symbol_bucket_markers: dict[str, dict[str, int]] = field(default_factory=dict)
    symbol_bucket_tags: dict[str, dict[str, int]] = field(default_factory=dict)
    prefill_calls: int = 0
    descriptor_graphs: dict[str, int] = field(default_factory=dict)
    decode_shapes: tuple[tuple[int, ...], ...] = ()
    excluded_probe_calls: dict[str, int] = field(default_factory=dict)
    step_ms: tuple[float, ...] = ()
    bucket_replays: dict[str, int] = field(default_factory=dict)
    capture_hits: dict[str, int] = field(default_factory=dict)
    removed_symbols: tuple[str, ...] = ()
    dynamo_unique_graphs_delta: int = 0


@dataclass(frozen=True)
class RankReceipt:
    rank: int
    dp_rank: int
    op: str
    tx_id: str | None
    controller_term: int
    version: str
    pending_tx: str | None
    prepared_version: str | None
    incarnation: PhysicalIncarnation
    logical_state: LogicalState
    strategy: str | None = None
    recaptured_buckets: tuple[int, ...] = ()
    resident_banks: dict[str, str] = field(default_factory=dict)
    staged_bank_state: str | None = None
    evicted_bank: str | None = None
    graph_map: dict[str, int] = field(default_factory=dict)
    compiler_witness: CompilerWitness | None = None
    memory: MemorySnapshot = field(default_factory=MemorySnapshot)
    capabilities: AdapterCapabilities | None = None
    server_untouched: bool = True
    needs_cold_restart: bool = False
    error: str | None = None
    fatal: bool = False
    worker_ms: float = 0.0
    invalidate_ms: float = 0.0
    recompile_ms: float = 0.0
    post_apply_witness: RankWitness | None = None
    capture_profile_ms: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeOutcome:
    probe_id: str
    batch_size: int
    token_ids: tuple[tuple[int, ...], ...]
    output_digest: str
    expected_digest: str | None
    parity_ok: bool
    latency_ms: float

    nonfinite_count: int = 0
    max_abs_logit_diff: float | None = None
    p99_abs_logprob_diff: float | None = None
    mean_kl: float | None = None
    top20: tuple = ()
    expected_top20: tuple = ()
    topk_mismatch: int = 0
    step_ms: tuple[float, ...] = ()
    step_count: int = 0
    spec_proposed_tokens: int | None = None
    spec_accepted_tokens: int | None = None
    spec_accept_rate: float | None = None
    timing_source: str = ""
    excluded_descriptor: str = ""
    decode_shape: tuple[int, ...] = ()


@dataclass(frozen=True)
class WitnessReport:
    tx_id: str
    stage: Literal[
        "arm",
        "post_apply",
        "active",
        "restored",
        "restart",
        "trial_open",
        "trial_start",
        "trial_stop",
        "trial_check",
    ]
    expected_version: str
    effective_tier: HotSwapTier
    timestamp_ns: int
    ranks: tuple[RankWitness, ...]
    probes: tuple[ProbeOutcome, ...] = ()

    verdict: Verdict = Verdict.UNVERIFIED
    dispatch_verified: bool = False
    device_execution_verified: bool = False
    semantic_effect_verified: bool = False
    candidate_accuracy_passed: bool = False
    restore_accuracy_passed: bool = False
    production_compatible: bool = True
    zero_infer_ranks: tuple[int, ...] = ()
    eager_fallback_ranks: tuple[int, ...] = ()
    compiled_bypass_detected: bool = False
    ok: bool = False
    clean_graph_verified: bool = False
    plan_b_ir_equivalent: bool | None = None
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class TxReceipt:
    tx_id: str
    verdict: Verdict
    version: str
    epoch: int
    effective_tier: HotSwapTier
    phase_timings: PhaseTimings
    witness: WitnessReport | None
    reasons: tuple[str, ...] = ()
    staged_version: str | None = None
    capture_profile_ms: tuple[dict[str, Any], ...] = ()

    @property
    def is_verified(self):
        return (
            self.verdict
            in (Verdict.HOT_VERIFIED, Verdict.RECOMPILED_VERIFIED, Verdict.GENERATION_VERIFIED)
            and self.witness is not None
            and self.witness.ok is True
        )


class HotSwapError(RuntimeError): ...


class ConsistencyError(HotSwapError):
    def __init__(self, message, *, server_untouched=False, needs_cold_restart=False, report=None):
        super().__init__(message)
        self.server_untouched = server_untouched
        self.needs_cold_restart = needs_cold_restart
        self.report = report


class TierDowngradeError(ConsistencyError): ...


class CompiledOpBypassError(ConsistencyError): ...


class WitnessRejectedError(ConsistencyError): ...


class IdentityNotRefreshedError(ConsistencyError): ...


class FencedError(HotSwapError): ...


class RecoveryRequired(HotSwapError): ...


def to_wire(value):
    """Only msgpack primitives cross the default V1 executor boundary."""
    if isinstance(value, TxReceipt):
        return {
            **{f.name: to_wire(getattr(value, f.name)) for f in fields(value)},
            "is_verified": value.is_verified,
            "elapsed_ms": value.phase_timings.wall_ms,
            "switch_ms": value.phase_timings.switch_ms,
        }
    if isinstance(value, PhaseTimings):
        return {**vars(value), "switch_ms": value.switch_ms}
    if isinstance(value, Enum):
        return to_wire(value.value)
    if is_dataclass(value):
        return {f.name: to_wire(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): to_wire(v) for k, v in value.items()}
    if isinstance(value, frozenset):
        value = sorted(value)
    if isinstance(value, (tuple, list)):
        return [to_wire(v) for v in value]
    if value is None or type(value) in (str, int, bool, float):
        return value
    raise TypeError(f"unsupported RPC value {type(value).__name__}")


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda obj: sorted(obj) if isinstance(obj, frozenset) else asdict(obj),
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def parse_intent(data):
    data = dict(data)
    data["modules"] = tuple(ModulePatch(**item) for item in data.get("modules", ()))
    data["parent_native_artifacts"] = tuple(
        NativeArtifactRef(**item) for item in data.get("parent_native_artifacts", ())
    )
    data["native_artifacts"] = tuple(
        NativeArtifactRef(**item) for item in data.get("native_artifacts", ())
    )
    if data.get("requested_tier") is not None and not isinstance(data["requested_tier"], str):
        data["requested_tier"] = HotSwapTier(data["requested_tier"])
    if "state_compatibility" in data:
        data["state_compatibility"] = StateCompatibility(data["state_compatibility"])
    if data.get("expected_ranks") is not None:
        data["expected_ranks"] = frozenset(data["expected_ranks"])
    if data.get("target_buckets") is not None:
        data["target_buckets"] = tuple(data["target_buckets"])
    return PatchIntent(**data)
