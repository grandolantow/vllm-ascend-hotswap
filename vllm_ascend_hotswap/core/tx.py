"""Durable two-phase coordinator. A missing acknowledgement is never an abort vote."""

import asyncio
import json
from dataclasses import dataclass, field, replace
from threading import get_ident
from time import monotonic_ns, time_ns
from uuid import uuid4

from .ledger import LedgerError, TxLedger
from .protocol import TRIAL_OPS, AdapterCompat
from .recovery import RestorationMode, abort_mode, verify_restart_identity, verify_restoration
from .tiering import plan_patch, reverse_intent
from .trial import TrialLifecycle
from .types import (
    AdapterCapabilities,
    CompiledOpBypassError,
    ConsistencyError,
    FencedError,
    HotSwapTier,
    PhaseTimings,
    PlanResult,
    RecoveryRequired,
    TxEnvelope,
    TxReceipt,
    Verdict,
    WitnessReport,
    canonical,
    digest,
    parse_intent,
    strict_rpc_ok,
    to_wire,
)
from .witness import WitnessGate, index_ranks


@dataclass
class TxContext:
    env: TxEnvelope
    base: str
    kind: str = "inspect"
    plan: PlanResult | None = None
    caps: AdapterCapabilities | None = None
    body: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    probes: tuple = ()
    restore: tuple = ()
    start: int = 0
    pause: int | None = None
    timings: dict = field(default_factory=dict)
    shadow: bool = False
    prepared: bool = False
    staging: bool = False
    materialized: bool = False
    decided: bool = False
    arm: WitnessReport | None = None
    votes: list = field(default_factory=list)

    @property
    def target(self):
        return self.env.manifest_digest

    @property
    def tx(self):
        return self.env.tx_id


class HotSwapTransactionController(TrialLifecycle):
    def __init__(
        self, adapter, db_path=":memory:", *, base_version="Base", timeout=90, max_events_rows=2000
    ):
        self._in_flight_tx = None
        self.next_key = None
        self.adapter, self.timeout = adapter, timeout
        self.ranks = frozenset(adapter.ranks)
        self.participants = digest(sorted((0, r) for r in self.ranks))
        self.lock = asyncio.Lock()

        self.base_version = base_version
        self.ledger = TxLedger(db_path, base_version=base_version, max_events_rows=max_events_rows)
        if self.pending:
            self._fence_admission()
        self.compat = AdapterCompat(adapter)
        bind = getattr(adapter, "set_admission_guard", None)
        if bind is not None:
            self._ledger_thread = get_ident()
            try:
                self._ledger_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._ledger_loop = None
            bind(self._check_admission_fence)

    def _verify_admission(self):
        self.ledger.check_term()
        if self._unresolved_pending():
            raise RecoveryRequired("unresolved transaction")

    def _check_admission_fence(self):
        """Check ownership on SQLite's thread, including for synchronous clients."""
        try:
            if get_ident() != self._ledger_thread:
                loop = self._ledger_loop
                if loop is None or not loop.is_running():
                    raise RecoveryRequired("controller unavailable")

                async def check():
                    self._verify_admission()

                return asyncio.run_coroutine_threadsafe(check(), loop).result(self.timeout)
            self._verify_admission()
        except (LedgerError, TimeoutError, RuntimeError) as exc:
            self._fence_admission()
            raise RecoveryRequired("controller fenced") from exc

    def close(self):
        self._forget()
        self.ledger.close()

    @property
    def env(self):
        """Last envelope for legacy diagnostics only. RPCs always use their own context."""
        return self._last_env

    @env.setter
    def env(self, value):
        self._last_env = value

    def _start(self, target, **kwargs):
        env = TxEnvelope(self.term, uuid4().hex, self.epoch, self.epoch + 1, self.participants, target, 0)
        ctx = TxContext(env, self.head, **kwargs)
        self._last_env = env
        return ctx

    @property
    def head(self):
        return self.ledger.head

    @property
    def epoch(self):
        return self.ledger.epoch

    @property
    def db(self):
        return self.ledger.db

    @property
    def term(self):
        return self.ledger.term

    @property
    def pending(self):
        return self.ledger.pending

    @property
    def max_events_rows(self):
        return self.ledger.max_events_rows

    def _meta(self, key):
        return self.ledger.get_meta(key)

    def _set(self, key, value):
        return self.ledger.set_meta(key, value)

    def _identities(self):
        return self.ledger.saved_identities()

    def _check_term(self):
        try:
            self.ledger.check_term()
        except (FencedError, RecoveryRequired):
            self._fence_admission()
            raise

    def _reclaim_database(self):
        return self.ledger.reclaim()

    def version(self, key):
        return self.ledger.version(key)

    async def _call(self, ctx, method, *args, **kwargs):
        self._check_term()
        ctx.env = replace(ctx.env, cmd_seq=ctx.env.cmd_seq + 1)
        self._last_env = ctx.env
        reply = await asyncio.wait_for(method(ctx.env, *args, **kwargs), self.timeout)
        self._check_term()
        if isinstance(reply, (dict, bool)) and not strict_rpc_ok(reply):
            raise ConsistencyError("negative utility acknowledgement")
        return reply

    def _rows(self, ctx, rows, op, version):
        if len(rows) != len(self.ranks):
            raise RecoveryRequired("missing worker receipt")
        if any(row.fatal for row in rows):
            detail = next((row.error for row in rows if row.fatal and row.error), "")
            raise RecoveryRequired(f"fatal worker error: {detail}" if detail else "fatal worker error")
        if any("AOT_TIER2_STALE_RELOAD" in (row.error or "") for row in rows):
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD", server_untouched=False)
        if any(row.error for row in rows):
            raise ConsistencyError(
                next(row.error for row in rows if row.error),
                needs_cold_restart=any(r.needs_cold_restart for r in rows),
                server_untouched=all(r.server_untouched for r in rows),
            )
        indexed = index_ranks(rows, self.ranks)
        for r in rows:
            if (
                r.controller_term != self.term
                or r.op != op
                or r.tx_id != ctx.env.tx_id
                or r.version != version
                or r.logical_state.version != version
                or r.logical_state.manifest_digest != version
            ):
                raise ConsistencyError("invalid " + op + " receipt")
            if op in ("abort", "commit", "inspect") and r.pending_tx is not None:
                raise ConsistencyError("uncleared transaction")
            if op in ("prepare", "materialize", "activate") and (
                r.pending_tx != ctx.env.tx_id or r.prepared_version != ctx.env.manifest_digest
            ):
                raise ConsistencyError("wrong staged transaction")
        return indexed

    def _compare(self, rows, restart=False, expected_version=None):
        current = {r.rank: r.incarnation for r in rows}
        saved = self._identities()
        if restart:
            verify_restart_identity(saved, current)
        elif saved != current:
            raise FencedError("worker incarnation changed")
        version = self.head if expected_version is None else expected_version
        if self.ledger.logical_state(version) != canonical({r.rank: r.logical_state for r in rows}):
            raise ConsistencyError("logical state changed")

    async def inspect(self):
        async with self.lock:
            return await self._inspect()

    async def _inspect(self):
        if self.pending:
            raise RecoveryRequired("pending decision requires restart")
        ctx = self._start(self.head)
        rows = await self._call(ctx, self.adapter.transition, "inspect", self.head)
        self._rows(ctx, rows, "inspect", self.head)
        if self._identities():
            self._compare(rows)
            self._check_term()
        else:
            self.ledger.bootstrap(ctx.tx, rows)
        return rows

    async def bootstrap(self):
        async with self.lock:
            return await self._inspect()

    def _with_parents(self, intent):
        base = self.head
        parents = {}
        cursor = base
        while intent.native_artifacts and (prior := self.version(cursor)):
            prev = parse_intent(prior["intent"])
            for ref in prev.native_artifacts:
                parents.setdefault(ref.target_symbol, ref)
            cursor = prev.base_version
        intent = replace(
            intent,
            parent_native_artifacts=tuple(
                parents[r.target_symbol] for r in intent.native_artifacts if r.target_symbol in parents
            ),
        )
        return intent

    async def prepare_next(self, intent):
        async with self.lock:
            self._check_term()
            if self.recovery_required or intent.base_version != self.head:
                raise ConsistencyError("shadow parent unavailable")
            if not self._identities():
                await self._inspect()
            key = digest(intent)
            if self.next_key and self.next_key != key:
                raise ConsistencyError("shadow busy")
            self.next_key = key
            try:
                return await self._jobs("prepare_next", intent=to_wire(self._with_parents(intent)))
            except BaseException:
                await self._cancel_prepare()
                raise

    async def _jobs(self, action, **kwargs):
        self._check_term()
        background = self.compat.background
        if not background:
            raise ConsistencyError("background preparation unsupported")
        rows = await asyncio.wait_for(
            background(action, dict(term=self.term, epoch=self.epoch, **kwargs)), self.timeout
        )
        self._check_term()
        saved = self._identities()
        if (
            len(rows) != len(self.ranks)
            or {r["rank"] for r in rows} != self.ranks
            or any(r["incarnation"] != digest(saved[r["rank"]]) for r in rows)
        ):
            raise ConsistencyError("invalid shadow ranks")
        if any(r.get("error") and "state" not in r for r in rows):
            raise ConsistencyError(str(rows))
        return rows

    async def cancel_prepare(self):
        async with self.lock:
            return await self._cancel_prepare()

    async def _cancel_prepare(self):
        try:
            return await self._jobs("cancel_prepare")
        finally:
            self.next_key = None

    async def prepare_status(self):
        if not self._identities():
            await self.bootstrap()
        return await self._jobs("prepare_status")

    async def apply(self, intent, *, probes=(), restore_probes=()):
        return await self._run(intent, "apply", probes, restore_probes)

    async def prewarm(self, intent):
        return await self._run(intent, "prewarm", (), ())

    async def rollback(self, *, probes=(), restore_probes=()):
        body = self.version(self.head)
        if not body:
            raise ConsistencyError("no parent")
        previous = parse_intent(body["intent"])
        intent = reverse_intent(self.head, body)
        return await self._run(intent, "rollback", probes, restore_probes, previous.base_version)

    async def _witness(self, stage, version, plan, probes=(), *, ctx):
        if stage in TRIAL_OPS and self.compat.trial_control:
            w = await self._call(ctx, self.compat.trial_control, stage, version, plan)
        else:
            w = await self._call(ctx, self.adapter.witness, stage, version, plan, probes=probes)
        if (
            w.stage != stage
            or w.tx_id != ctx.env.tx_id
            or w.expected_version != version
            or w.effective_tier != plan.effective_tier
        ):
            raise ConsistencyError("wrong witness window")
        index_ranks(w.ranks, self.ranks)
        if any(r.version != version or r.logical_state.version != version for r in w.ranks):
            raise ConsistencyError("wrong witness version")
        return w

    def _vote(self, rows, plan, ctx=None):
        target = ctx.target if ctx else self.env.manifest_digest
        votes = {(r.strategy, r.recaptured_buckets, tuple(r.resident_banks.items())) for r in rows}
        if len(votes) != 1:
            raise ConsistencyError("non-unanimous prepare vote")
        strategy, buckets, _ = next(iter(votes))
        valid = {
            1: {"hot_fast"},
            2: {"reuse", "recapture", "recompile_and_recapture"},
            3: {"runtime_reconfig"},
            4: {"generation_swap"},
        }
        if plan.effective_tier == 3 and target in rows[0].resident_banks:
            valid[3].add("reuse")
        if plan.effective_tier == 3 and plan.requires_compiler_invalidation:
            valid[3].add("recompile_and_recapture")
        if (
            strategy not in valid[plan.effective_tier]
            or buckets != (() if strategy == "reuse" else plan.affected_buckets or ())
            or (
                plan.requires_compiler_invalidation
                and strategy not in ("recompile_and_recapture", "reuse")
            )
        ):
            raise ConsistencyError("strategy or bucket disagreement")
        return votes

    async def _run(self, intent, kind, probes, restore_probes, target=None, *, ttl=None, request_id=None):
        async with self.lock:
            ctx = None
            try:
                ctx = await self._preflight(intent, kind, probes, restore_probes, target, ttl, request_id)
                if not isinstance(ctx, TxContext):
                    return ctx  # idempotent stage replay or rejected plan
                await self._pause_and_arm(ctx)
                material = await self._stage_and_materialize(ctx)
                return await self._complete(ctx, material, ttl)
            except BaseException as exc:
                self._in_flight_tx = None
                if ctx is not None:
                    await self._recover_failure(ctx, exc)
                raise
            finally:
                self._in_flight_tx = None

    async def _preflight(self, intent, kind, probes, restore_probes, target, ttl, request_id):
        start = monotonic_ns()
        probes = tuple(probes)
        self._check_term()
        request = digest([intent, probes, restore_probes, ttl]) if kind == "stage" else None
        if request_id and (prior := self._record(request_id)):
            if (
                prior.get("state") != "VERIFIED_TRIAL"
                or not self.trial
                or self.trial.tx != request_id
                or prior["request"] != request
                or not prior.get("stage_receipt")
                or self.recovery_required
            ):
                raise ConsistencyError("trial request conflict or unresolved")
            return prior["stage_receipt"]
        if self.trial:
            raise ConsistencyError("trial already pending")
        rows = await self._inspect()
        prepared = self.next_key is not None and self.next_key == digest(intent)
        if prepared:
            ready = await self.prepare_status()
            if any(r["state"] != "READY" for r in ready):
                raise ConsistencyError("shadow not ready: " + str(ready))
        base = self.head
        caps = rows[0].capabilities
        if any(r.capabilities != caps for r in rows):
            raise ConsistencyError("capabilities differ across ranks")
        if kind != "rollback":
            intent = self._with_parents(intent)
        body = json.loads(
            canonical(
                {"intent": intent, "slots": {**self.version(base).get("slots", {}), **intent.slots}}
            )
        )
        target = target or digest(body)

        ctx = self._start(
            target,
            kind=kind,
            body=body,
            caps=caps,
            probes=probes,
            restore=restore_probes,
            start=start,
            prepared=prepared,
        )
        if request_id:
            ctx.env = replace(ctx.env, tx_id=request_id)
            self._last_env = ctx.env
        tx = ctx.tx
        try:
            if not (
                intent.slots
                or intent.modules
                or intent.launch_updates
                or intent.env_updates
                or intent.native_artifacts
                or (kind == "rollback" and intent.parent_native_artifacts)
            ):
                raise ConsistencyError("empty patch")
            if intent.base_version != base or intent.expected_ranks not in (None, self.ranks):
                raise ConsistencyError("base or participant mismatch")
            rollback_of = self.version(base) if kind == "rollback" else None
            plan = plan_patch(intent, caps, rollback_of=rollback_of)
            if plan.recapture_clean_graph and (
                kind not in ("apply", "stage")
                or not plan.recapture_decode_graph
                or any(
                    any(key != base and state != "prewarmed" for key, state in r.resident_banks.items())
                    or r.resident_banks.get(target) not in (None, "prewarmed")
                    for r in rows
                )
            ):
                raise ConsistencyError(
                    "clean recapture requires a single incumbent pool and a fresh graph"
                )
            if (
                (kind == "stage" and plan.effective_tier >= 4)
                or plan.effective_tier == HotSwapTier.REJECT
                or (plan.effective_tier == 4 and not caps.supports_l4_generation_swap)
                or (kind == "prewarm" and plan.effective_tier != 2)
            ):
                raise ConsistencyError("unsupported tier")
        except (ConsistencyError, ValueError, SyntaxError, KeyError) as exc:
            return TxReceipt(
                tx,
                Verdict.REJECTED,
                base,
                self.epoch,
                HotSwapTier.REJECT,
                PhaseTimings(),
                None,
                (str(exc),),
            )
        if kind == "stage" and not prepared and self.compat.background:
            await self._jobs("preflight", intent=to_wire(intent))
        manifest = dict(
            body,
            kind=kind,
            prepared=prepared,
            version=target,
            restore=self.version(target) if kind == "rollback" else None,
            rollback_of=rollback_of,
        )

        ctx.plan, ctx.manifest = plan, manifest
        # Admission may still serve the incumbent until the adapter pauses.
        self._in_flight_tx = tx
        self.ledger.begin(tx, kind, target, manifest, request)
        ctx.shadow = prepared or (
            caps.supports_online_shadow_prepare
            and plan.effective_tier <= 2
            and kind in ("apply", "stage")
        )
        if prepared:
            self.next_key = None

        return ctx

    async def _active_witness(self, ctx, plan):
        begin = monotonic_ns()
        result = await self._witness("active", ctx.target, plan, ctx.probes, ctx=ctx)
        ctx.timings["witness_ms"] = ctx.timings.get("witness_ms", 0.0) + (monotonic_ns() - begin) / 1e6
        return result

    async def _timed(self, ctx, name, method, *args, **kw):
        start = monotonic_ns()
        result = await self._call(ctx, method, *args, **kw)
        ctx.timings[name] = (monotonic_ns() - start) / 1e6
        return result

    async def _pause_and_verify_drain(self, ctx):
        fence = await self._timed(ctx, "drain_ms", self.adapter.pause)
        if (
            fence.tx_id != ctx.tx
            or not fence.fence_token
            or fence.running_after_drain
            or fence.waiting_after_drain
        ):
            raise RecoveryRequired("not drained")

    async def _pause_and_arm(self, ctx):
        if ctx.shadow:
            ctx.votes = await self._timed(
                ctx, "compile_ms", self.adapter.shadow_prepare, ctx.base, ctx.manifest, ctx.plan
            )
            self._rows(ctx, ctx.votes, "prepare", ctx.base)
            self._vote(ctx.votes, ctx.plan, ctx)
        ctx.pause = monotonic_ns()
        await self._pause_and_verify_drain(ctx)
        current = await self._call(ctx, self.adapter.transition, "inspect", ctx.base)
        self._rows(ctx, current, "inspect", ctx.base)
        self._compare(current)
        ctx.arm = await self._witness("arm", ctx.base, ctx.plan, ctx=ctx)
        self._compare(ctx.arm.ranks)
        if any(r.pending_tx for r in ctx.arm.ranks):
            raise RecoveryRequired("arm identity mismatch")
        ctx.staging = True

    def _normalize_lazy_stock_adoption(self, ctx, sealed):
        base, plan, votes, arm = ctx.base, ctx.plan, ctx.votes, ctx.arm
        # Lazy stock adoption registers the exact already-serving Base
        # under pause. No new graph or dispatch change is permitted.
        initial = index_ranks(arm.ranks, self.ranks)
        if (
            plan.recapture_decode_graph
            and base == self.base_version
            and all(not v.resident_banks for v in votes)
            and all(
                r.resident_banks == initial[r.rank].bank_states == {base: "active"}
                and r.graph_map == initial[r.rank].graph_map
                for r in sealed
            )
        ):
            votes = [replace(r, resident_banks={base: "active"}) for r in votes]

        return votes

    async def _stage_and_materialize(self, ctx):
        base, manifest, plan, phase = ctx.base, ctx.manifest, ctx.plan, ctx.timings
        if ctx.shadow:
            sealed = await self._call(ctx, self.adapter.seal_shadow, base)
            self._rows(ctx, sealed, "materialize", base)
            self._compare(sealed)
            ctx.votes = self._normalize_lazy_stock_adoption(ctx, sealed)
            if self._vote(sealed, plan, ctx) != self._vote(ctx.votes, plan, ctx):
                raise ConsistencyError("shadow vote changed")
        else:
            ctx.votes = await self._timed(ctx, "compile_ms", self.adapter.prepare, base, manifest, plan)
        votes = ctx.votes
        self._rows(ctx, votes, "prepare", base)
        self._compare(votes)
        vote = self._vote(votes, plan, ctx)
        # Even a failed RPC may already have built on some ranks.
        ctx.materialized = True
        material = await self._timed(ctx, "capture_ms", self.adapter.materialize, base, manifest, plan)
        self._rows(ctx, material, "materialize", base)
        self._compare(material)
        slowest = max(material, key=lambda r: r.invalidate_ms + r.recompile_ms)
        for key in ("invalidate_ms", "recompile_ms"):
            phase[key] = getattr(slowest, key)
            phase["capture_ms"] -= phase[key]
        if phase["capture_ms"] < 0 or min(phase.values()) < 0:
            raise ConsistencyError("contradictory worker timings")
        if self._vote(material, plan, ctx) != vote:
            raise ConsistencyError("capture disagrees with vote")

        return material

    async def _activate_and_verify(self, ctx):
        kind, base, target, tx = ctx.kind, ctx.base, ctx.target, ctx.tx
        plan, arm, phase, probes = ctx.plan, ctx.arm, ctx.timings, ctx.probes
        marked = None
        activated = await self._timed(
            ctx,
            "rollback_ms" if kind == "rollback" else "activate_ms",
            self.adapter.transition,
            "activate",
            base,
            target,
        )
        activated = self._rows(ctx, activated, "activate", target)
        verify = monotonic_ns()
        if self.compat.fused(ctx.caps):
            ranks = tuple(r.post_apply_witness for r in activated.values())
            if any(
                r is None
                or r.rank != receipt.rank
                or r.pending_tx != tx
                or r.logical_state != receipt.logical_state
                or r.incarnation != receipt.incarnation
                or r.version != target
                for r, receipt in zip(ranks, activated.values())
            ):
                raise ConsistencyError("missing or inconsistent activation witness")
            post = WitnessReport(tx, "post_apply", target, plan.effective_tier, time_ns(), ranks)
        else:
            post = await self._witness("post_apply", target, plan, ctx=ctx)
        defaults = probes or self.compat.defaults()
        minimum = max((p.get("min_replays", 2) for p in defaults), default=2)
        if minimum > plan.min_replays:
            plan = replace(plan, min_replays=minimum)
        active = await self._active_witness(ctx, plan)
        report = WitnessGate(self.ranks).evaluate(plan, arm, post, active)
        for r in report.ranks:
            if (r.incarnation, r.logical_state) != (
                activated[r.rank].incarnation,
                activated[r.rank].logical_state,
            ):
                raise ConsistencyError("activation/witness mismatch")
        phase["verify_ms"] = (monotonic_ns() - verify) / 1e6
        if plan.recapture_clean_graph:
            marked = report
            clean = await self._timed(
                ctx, "clean_recapture_ms", self.adapter.transition, "clean", base, target
            )
            self._rows(ctx, clean, "clean", target)
            start_clean = monotonic_ns()
            clean_post = await self._witness("post_apply", target, plan, ctx=ctx)
            served = await self._active_witness(ctx, plan)
            report = WitnessGate(self.ranks).evaluate_clean(plan, arm, report, clean_post, served)
            phase["clean_verify_ms"] = (monotonic_ns() - start_clean) / 1e6

        if kind == "rollback" and self.ledger.logical_state(target) != canonical(
            {r.rank: r.logical_state for r in report.ranks}
        ):
            raise ConsistencyError("rollback logical identity mismatch")
        ctx.plan = plan
        return report, marked

    async def _complete(self, ctx, material, ttl):
        if ctx.kind == "prewarm":
            done = await self._call(
                ctx, self.adapter.transition, "abort", ctx.base, preserve_prewarm=True
            )
            self._rows(ctx, done, "abort", ctx.base)
            self._compare(done)
            report, verdict = None, Verdict.PREWARMED
            ctx.decided = True
        else:
            report, marked = await self._activate_and_verify(ctx)
            verdict = report.verdict
            ctx.decided = True
            if ctx.kind == "stage":
                return await self._open_trial(ctx, report, ttl, marked)
            start = monotonic_ns()
            await self._commit_verified(ctx, report, marked=marked)
            ctx.timings["commit_ms"] = (monotonic_ns() - start) / 1e6
        staged = ctx.target if not report else None
        await self._finish_and_resume(
            ctx,
            "committed" if report else "prewarmed",
            dict(verdict=verdict.value, version=self.head, staged_version=staged),
        )
        self._reclaim_database()
        end = monotonic_ns()
        timings = PhaseTimings(
            **ctx.timings, pause_to_resume_ms=(end - ctx.pause) / 1e6, wall_ms=(end - ctx.start) / 1e6
        )
        return TxReceipt(
            ctx.tx,
            verdict,
            self.head,
            self.epoch,
            ctx.plan.effective_tier,
            timings,
            report,
            staged_version=staged,
            capture_profile_ms=tuple(r.capture_profile_ms for r in material),
        )

    async def _finish_and_resume(self, ctx, phase, detail, **trial):
        self._in_flight_tx = None
        try:
            self.ledger.finish(ctx.tx, phase, detail, keep_pending=True, **trial)
            await self._call(ctx, self.adapter.resume)
            self.ledger.clear_pending(ctx.tx, **trial)
        except BaseException:
            self._fence_admission()
            raise
        self._release_admission()

    async def _discard_shadow(self, ctx):
        await asyncio.wait_for(self.adapter.discard_shadow(ctx.tx), self.timeout)

    async def _recover_failure(self, ctx, exc):
        uncertain = isinstance(
            exc,
            (
                TimeoutError,
                asyncio.TimeoutError,
                ConnectionError,
                OSError,
                EOFError,
                RecoveryRequired,
                FencedError,
                asyncio.CancelledError,
                LedgerError,
            ),
        )
        if uncertain:
            self._fence_admission()
        if ctx.prepared and not ctx.materialized:
            try:
                await self._cancel_prepare()
            except BaseException as failure:
                self._fence_admission()
                raise RecoveryRequired("shadow cleanup uncertain") from failure
        try:
            if not ctx.staging:
                if uncertain:
                    raise exc
                if ctx.shadow:
                    await self._discard_shadow(ctx)
                trial = dict(state="REJECTED", decision="abort") if ctx.kind == "stage" else {}
                if ctx.shadow or ctx.pause is not None:
                    await self._finish_and_resume(ctx, "aborted_before_staging", str(exc), **trial)
                else:
                    self.ledger.finish(ctx.tx, "aborted_before_staging", str(exc), **trial)
            else:
                if ctx.shadow:
                    try:
                        await self._discard_shadow(ctx)
                    except Exception:
                        # A confirmed worker abort also clears shadows.
                        if uncertain or ctx.decided:
                            raise
                if ctx.decided or ctx.arm is None or uncertain:
                    raise exc
                report = getattr(exc, "report", None)
                self.ledger.event(
                    ctx.tx,
                    "decide_abort",
                    dict(error=str(exc), probes=to_wire(report.probes) if report else []),
                )
                rst = await self._abort_and_verify_restore(ctx, abort_mode(ctx, self.ranks))
                trial = (
                    dict(state="RESTORED", decision="abort", restored=rst) if ctx.kind == "stage" else {}
                )
                await self._finish_and_resume(ctx, "aborted", rst, **trial)
            self._reclaim_database()
        except BaseException as failure:
            self._fence_admission()
            self.ledger.event(ctx.tx, "recovery_required", str(failure))
            raise RecoveryRequired(str(failure)) from failure

    async def _abort_and_verify_restore(self, ctx, mode):
        rows = await self._call(ctx, self.adapter.transition, "abort", ctx.base)
        self._rows(ctx, rows, "abort", ctx.base)
        self._compare(rows)
        probes = None if mode == RestorationMode.UNTOUCHED else ctx.restore
        rst = await self._witness("restored", ctx.base, ctx.plan, probes, ctx=ctx)
        mismatches = verify_restoration(
            ctx.arm.ranks, rst, mode, probes=probes, numeric=ctx.plan.recapture_decode_graph
        )
        if mismatches:
            reasons = [m.message for m in mismatches]
            self.ledger.event(ctx.tx, "abort_verify_failed", dict(reasons=reasons, witness=rst))
            label = (
                "trial restore failed" if mode == RestorationMode.TRIAL_ABORT else "rollback not clean"
            )
            raise RecoveryRequired(label + ": " + "; ".join(reasons))
        if mode == RestorationMode.TRIAL_ABORT:
            return replace(rst, verdict=Verdict.RESTORE_VERIFIED, ok=True)
        return rst

    async def _commit_verified(self, ctx, report, evidence=None, marked=None):
        base, target, plan = ctx.base, ctx.target, ctx.plan
        self.ledger.decide_commit(ctx.env, ctx.body, report, ctx.kind, evidence, marked)
        done = await self._call(ctx, self.adapter.transition, "commit", base, target)
        self._rows(ctx, done, "commit", target)
        self.next_key = None
        self._compare(done)
        if plan.recapture_decode_graph:
            proved = {r.rank: r.graph_map for r in report.ranks}
            if any(r.graph_map != proved[r.rank] for r in done):
                raise RecoveryRequired("served graph changed after verification")

    async def confirm_restart(self, *, probes=(), reset_to_base=True):
        async with self.lock:
            pending = self.pending
            if self.trial or not pending:
                raise ConsistencyError("no pending transaction")
            ctx = self._start(self.head)
            rows = await self._call(
                ctx, self.adapter.transition, "inspect", self.head, self.head, replace=True
            )
            index_ranks(rows, self.ranks)
            recovery_version = self.head
            if (
                reset_to_base
                and self.head != self.base_version
                and all(r.version == self.base_version for r in rows)
            ):
                recovery_version = self.base_version
            self._compare(rows, restart=True, expected_version=recovery_version)
            self._rows(ctx, rows, "inspect", recovery_version)
            by_rank = {r.rank: r for r in rows}
            reset = recovery_version != self.head
            epoch = self.epoch + int(reset)
            if reset:
                # Replacement inspect installs base_epoch in each worker's command
                # fence. Adopt the new epoch before probing and releasing admission.
                ctx = self._start(recovery_version)
                ctx.env = replace(ctx.env, base_epoch=epoch, target_epoch=epoch + 1)
                rows = await self._call(
                    ctx,
                    self.adapter.transition,
                    "inspect",
                    recovery_version,
                    recovery_version,
                    replace=True,
                )
                self._rows(ctx, rows, "inspect", recovery_version)
                if any(
                    r.incarnation != by_rank[r.rank].incarnation
                    or r.logical_state != by_rank[r.rank].logical_state
                    for r in rows
                ):
                    raise RecoveryRequired("worker changed during restart")
            from .types import PatchIntent, StateCompatibility

            plan = plan_patch(
                PatchIntent(recovery_version, state_compatibility=StateCompatibility.IDENTICAL),
                rows[0].capabilities,
            )
            probes = tuple(probes)

            w = await self._witness("restart", recovery_version, plan, probes, ctx=ctx)
            mismatches = verify_restoration(
                tuple(by_rank.values()),
                w,
                RestorationMode.RESTART,
                probes=probes,
                saved=self._identities(),
            )
            if mismatches:
                raise RecoveryRequired(
                    "invalid restart canary: " + "; ".join(m.message for m in mismatches)
                )
            # Resume before advancing saved identities or clearing the durable fence.
            try:
                await self._call(ctx, self.adapter.resume)
            except BaseException as exc:
                self.ledger.event(ctx.tx, "restart_resume_failed", str(exc))
                raise RecoveryRequired("restart resume failed") from exc
            self.ledger.confirm_restart(pending[0], ctx.tx, rows, recovery_version, epoch, w)
            self._release_admission()
            self._reclaim_database()
            return w


class SyncHotSwapController:
    """Keep a single event loop and SQLite owner alive between synchronous calls."""

    def __init__(self, *args, **kwargs):
        from threading import Thread

        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self.loop.run_forever, daemon=True, name="vahs-controller")
        self.thread.start()

        async def start():
            controller = HotSwapTransactionController(*args, **kwargs)
            try:
                if not controller.pending:
                    await controller.bootstrap()
            except BaseException:
                controller.close()
                raise
            return controller

        try:
            self.controller = self._submit(start())
        except BaseException:
            self._shutdown()
            raise

    def _submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def __getattr__(self, key):
        async def lookup():
            return getattr(self.controller, key)

        value = self._submit(lookup())
        if not callable(value):
            return value

        async def invoke(*args, **kw):
            result = value(*args, **kw)
            return await result if asyncio.iscoroutine(result) else result

        return lambda *args, **kw: self._submit(invoke(*args, **kw))

    def _shutdown(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()

    def close(self):
        if self.loop.is_closed():
            return

        async def finish():
            async with self.controller.lock:
                timer = self.controller.timer
                self.controller.close()
            if timer:
                await asyncio.gather(timer, return_exceptions=True)

        try:
            self._submit(finish())
        finally:
            self._shutdown()
