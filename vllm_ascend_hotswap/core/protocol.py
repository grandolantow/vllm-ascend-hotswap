"""Engine boundary. Only CPU compilation may be performed before pause."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence, get_args, runtime_checkable

from .types import (
    CompilerWitness,
    FencedError,
    PauseReceipt,
    PlanResult,
    RankReceipt,
    TxEnvelope,
    WitnessReport,
    digest,
)

TargetedTransition = Literal["activate", "commit", "clean"]
TransitionOp = Literal["inspect", TargetedTransition, "abort"]
GraphWitnessStage = Literal["arm", "post_apply", "active", "restored", "restart"]
ShadowJobAction = Literal["prepare_next", "cancel_prepare", "prepare_status", "preflight"]
TrialOp = Literal["trial_open", "trial_start", "trial_stop", "trial_check"]
WitnessStage = Literal[GraphWitnessStage, TrialOp]

WITNESS_STAGES = frozenset(get_args(GraphWitnessStage))
TRIAL_OPS = frozenset(get_args(TrialOp))
WITNESS_OPS = WITNESS_STAGES | TRIAL_OPS
TARGETED_TRANSITIONS = frozenset(get_args(TargetedTransition))


@runtime_checkable
class EngineAdapter(Protocol):
    @property
    def ranks(self) -> frozenset[int]:
        """Immutable expected rank set for this replica group (e.g., {0} or {0, 1})."""
        ...

    async def pause(self, envelope: TxEnvelope, *, drain_timeout_s: float = 30.0) -> PauseReceipt:
        """1. Fence admission and drain in-flight requests/steps to a quiescent boundary.
        When plan.requires_full_drain=True (speculative/MTP/GDN/KV/L3), MUST verify
        running == waiting == 0 before returning.
        """
        ...

    async def prepare(
        self,
        envelope: TxEnvelope,
        base_version: str,
        target_manifest: dict[str, Any],
        plan: PlanResult,
    ) -> list[RankReceipt]:
        """2. Zero-collective, side-effect-isolated staging & unanimous strategy vote.
        Validates controller_term, active_tx guard (BUG-10), base_version, and tier floor (BUG-03).
        Stages Python/Triton/AscendC compilation & re-homed bindings WITHOUT mutating live tables,
        and returns per-rank strategy ('hot_fast'|'reuse'|'recapture'|'recompile_and_recapture'|
        'runtime_reconfig'|'generation_swap'), exact affected_buckets, and committed bank inventory.
        Safe to invoke BEFORE pause() when AdapterCapabilities.supports_online_shadow_prepare=True.
        """
        ...

    async def materialize(
        self,
        envelope: TxEnvelope,
        base_version: str,
        target_manifest: dict[str, Any],
        plan: PlanResult,
    ) -> list[RankReceipt]:
        """3. Collective/device artifact build — called ONLY after unanimous prepare() vote.
        - L1: no-op or lightweight staged slot table verification.
        - L2: capture plan.affected_buckets into staged_banks[tx_id] (BUILDING -> VALIDATED);
              if plan.requires_compiler_invalidation, run CompilerCacheHook invalidation + recompile first.
        - L3: weight-resident envelope/backend/CaMem rebuild into staged generation.
        - L4: spawn standby generation / verify WeightTensorDescriptor VMM compatibility & probe.
        Sets RankReceipt.fatal=True if collective/device capture fails mid-way.
        NEVER mutates committed_banks or active runner outside pause() unless isolated_device_shadow=True.
        """
        ...

    async def transition(
        self,
        envelope: TxEnvelope,
        op: TransitionOp,
        base_version: str,
        target_version: str | None = None,
        *,
        replace: bool = False,
        preserve_prewarm: bool = False,
    ) -> list[RankReceipt]:
        """4. Atomic per-rank state machine transition / inspection:
        - 'inspect': read-only identity, LogicalState, PhysicalIncarnation, banks, memory, caps.
                     With replace=True, permits newly booted workers (incarnation change checked by tx.py).
        - 'activate': atomically flip live dispatch table + active graph bank + flush transient KV/GDN
                      (strict_rpc_ok enforced for BUG-09). Keeps prior generation pinned for instant rollback.
        - 'commit': promote staged_banks[tx_id] VALIDATED -> ACTIVE inside committed_banks, execute
                    deferred LRU eviction (max_banks) releasing unshared leases, clear active_tx_id & restorers.
        - 'abort': restore base live table + base graph bank, flush transient caches, clear active_tx_id.
                   If preserve_prewarm=False: mark staged bank ABORTED and synchronously destroy/release
                   all unshared graphs & private pool (BUG-05/06) WITHOUT evicting existing committed banks!
                   If preserve_prewarm=True (explicit prewarm only): promote staged bank to PREWARMED.
        """
        ...

    async def witness(
        self,
        envelope: TxEnvelope,
        stage: WitnessStage,
        expected_version: str,
        plan: PlanResult,
        *,
        probes: Sequence[dict[str, Any]] | None = (),
    ) -> WitnessReport:
        """5. Collect independent per-rank telemetry (MemorySnapshot, CompilerWitness, split counters,
        device markers, graph replays, decode_python_calls) and execute bounded canary probes inside
        the fenced window, flushing transient canary cache state before returning.
        """
        ...

    async def resume(self, envelope: TxEnvelope) -> None:
        """6. Close admission fencing after commit, verified abort or canceled preparation.
        Ranks that never received a partial pause must close the transaction without unlocking.
        """
        ...


EngineHotSwapAdapter = EngineAdapter


@runtime_checkable
class ShadowPreparableAdapter(Protocol):
    async def shadow_prepare(
        self, envelope: TxEnvelope, base_version: str, target_manifest: dict[str, Any], plan: PlanResult
    ) -> list[RankReceipt]: ...
    async def seal_shadow(self, envelope: TxEnvelope, base_version: str) -> list[RankReceipt]: ...
    async def discard_shadow(self, tx_id: str) -> None: ...

    async def background(
        self, action: ShadowJobAction, request: dict[str, Any]
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class TrialAdapter(Protocol):
    async def trial_control(
        self, envelope: TxEnvelope, op: TrialOp, expected_version: str, plan: PlanResult
    ) -> WitnessReport: ...
    async def strip_trial(self, tx_id: str) -> None: ...
    async def scheduler_evidence(self) -> dict[int, dict[str, Any]]: ...
    async def run_serialized_expiry(self, abort_fn: Callable[[], Awaitable[None]]) -> None: ...


@runtime_checkable
class ProbeDefaultsProvider(Protocol):
    @property
    def default_probes(self) -> Sequence[dict[str, Any]]: ...


class AdapterCompat:
    """Optional operations on pre-protocol adapters, including partial test doubles."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.trial = adapter if isinstance(adapter, TrialAdapter) else None
        self.shadow = adapter if isinstance(adapter, ShadowPreparableAdapter) else None

    @property
    def background(self):
        if self.shadow is not None:
            return self.shadow.background
        return getattr(self.adapter, "background", None)

    def fused(self, caps):
        return caps.supports_fused_post_apply_witness or getattr(self.adapter, "fuse_witness", False)

    def defaults(self):
        if isinstance(self.adapter, ProbeDefaultsProvider):
            return self.adapter.default_probes
        return getattr(self.adapter, "probes", ())

    @property
    def trial_control(self):
        if self.trial is not None:
            return self.trial.trial_control
        return getattr(self.adapter, "trial_control", None)

    @property
    def strip_trial(self):
        if self.trial is not None:
            return self.trial.strip_trial
        return getattr(self.adapter, "strip_trial", None)

    @property
    def scheduler_evidence(self):
        if self.trial is not None:
            return self.trial.scheduler_evidence
        return getattr(self.adapter, "scheduler_evidence", None)

    def scheduler_schema(self):
        schema = getattr(self.adapter, "scheduler_evidence_schema", None)
        if schema:
            return schema()
        return (
            ("max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens", "pid"),
            ("c4_ok", "c8_err", "num_requests", "scheduled_tokens"),
        )

    async def expire(self, abort_fn):
        if self.trial is not None:
            return await self.trial.run_serialized_expiry(abort_fn)
        guard = getattr(self.adapter, "run_serialized_expiry", None)
        if guard:
            return await guard(abort_fn)
        gate = getattr(self.adapter, "gate", None)
        if gate is None:
            await abort_fn()
            return
        # Deprecated gate-only adapters. A superseded timer must not reopen admission.
        async with gate.serial:
            try:
                if await abort_fn() is False:
                    return
            except BaseException:
                gate.failed = True
            gate.open.set()


@runtime_checkable
class CompilerCacheHook(Protocol):
    def fingerprint_regions(self) -> dict[str, dict[str, Any]]: ...
    def detect_lowered_ops(self, symbols: Sequence[str]) -> list[str]: ...
    def invalidate_regions(
        self,
        affected_modules: Sequence[str],
        affected_symbols: Sequence[str],
        *,
        clean: bool = False,
        after_reset: Callable[[], None] | None = None,
        sealed: Sequence[Any] | None = None,
    ) -> dict[str, Any]: ...
    def verify_recompiled(self, before_fingerprints: dict[str, Any]) -> tuple[bool, CompilerWitness]: ...
    def restore(self) -> None: ...
    def commit(self, version: str, evict: str | None = None) -> None: ...
    def close_policy(self) -> None: ...
    def assert_no_aot_bypass(self) -> None: ...


@dataclass(frozen=True)
class WeightTensorDescriptor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    nz_format: int
    storage_offset: int
    slab_base: int
    slab_length: int
    weight_epoch: int
    stride: tuple[int, ...] = ()
    content_digest: str = ""
    quant_group: int | None = None
    scale_layout: str | None = None

    def compatible(self, other):
        return vars(self) | {"slab_base": other.slab_base} == vars(other)


class GenerationSwapHook(Protocol):
    def stage_generation(self, manifest: dict, weights: Sequence[WeightTensorDescriptor]): ...
    def activate_generation(self, generation): ...
    def retire_generation(self, generation): ...


class CommandFence:
    """Reject delayed commands even after another transaction has taken ownership."""

    def __init__(self, ranks, epoch=0):
        self.participants = digest(sorted((0, r) for r in ranks))
        self.epoch = epoch
        self.term = -1
        self.seq = 0
        self.tx = None
        self.paused = None
        self.closed = set()
        self.trial = None

    def check(self, env, op, *, replace=False):
        if env.participant_set_digest != self.participants or env.controller_term < self.term:
            raise FencedError("stale controller or participant change")
        if env.tx_id in self.closed or env.cmd_seq <= 0:
            raise FencedError("completed transaction or invalid sequence")
        if env.target_epoch != env.base_epoch + 1:
            raise FencedError("invalid epoch")
        if (
            op == "trial_open"
            and self.trial
            or op in ("trial_start", "trial_stop", "trial_check")
            and self.trial != env.tx_id
        ):
            raise FencedError("invalid trial transition")
        if self.trial and not replace and (env.tx_id != self.trial or env.controller_term != self.term):
            raise FencedError("trial owned by another command")
        if self.tx == env.tx_id and (env.cmd_seq <= self.seq or self.manifest != env.manifest_digest):
            raise FencedError("out-of-order command or manifest change")
        if self.paused and self.paused != env.tx_id and not replace:
            raise FencedError("transaction_already_pending")
        if (
            env.base_epoch != self.epoch
            and not (op == "resume" and self.epoch == env.target_epoch)
            and not replace
        ):
            raise FencedError("stale epoch")
        # A pause can reach only part of a collective. Closing the transaction
        # on an unpaused rank prevents a delayed pause from taking ownership.
        closing_unpaused = op == "resume" and self.paused is None and env.base_epoch == self.epoch
        if (
            op not in ("inspect", "pause", "shadow_prepare", "restart")
            and self.paused != env.tx_id
            and not closing_unpaused
        ):
            raise FencedError("admission not fenced")
        self.term, self.seq, self.tx = env.controller_term, env.cmd_seq, env.tx_id
        self.manifest = env.manifest_digest
        if op == "pause" or replace:
            self.paused = env.tx_id
        if replace:
            self.trial = None
            self.epoch = env.base_epoch
        if op == "commit":
            self.epoch = env.target_epoch
        if op in ("trial_open", "trial_start", "trial_stop"):
            self.trial, self.paused = env.tx_id, None
        if op == "resume":
            self.trial = None
            self.paused = None
            if self.epoch == env.target_epoch:
                self.closed.clear()
            self.closed.add(env.tx_id)


@runtime_checkable
class NativeArtifactVerifier(Protocol):
    def verify_static(self, ref): ...
    def load(self, meta): ...
