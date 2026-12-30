"""Open decisions retain worker undo journals. Only this process owns the live trial."""

import asyncio
import math
from dataclasses import dataclass, replace
import json
from time import time, monotonic_ns
from .types import Verdict, ConsistencyError, RecoveryRequired, canonical, digest, to_wire, PhaseTimings
from .witness import index_ranks, recovery_coverage


@dataclass
class Trial:
    tx: str
    body: dict
    plan: object
    arm: object
    report: object
    restore: tuple
    deadline: float
    observation: object = None
    scheduler: object = None


def delta(after, before):
    if isinstance(after, dict):
        return {
            key: delta(
                after.get(key, {} if isinstance(before.get(key), dict) else 0),
                before.get(key, {} if isinstance(after.get(key), dict) else 0),
            )
            for key in after.keys() | before.keys()
        }
    if after < before:
        raise RecoveryRequired("observation counter regressed")
    return after - before


def identity(r):
    return digest(
        [
            r.logical_state,
            r.incarnation,
            r.graph_map,
            r.descriptor_graphs,
            r.bank_states,
            r.active_bank_count,
            r.compiler_witness,
            r.code_fingerprint,
            r.runtime_readback,
        ]
    )


class TrialLifecycle:
    trial = timer = None

    @property
    def recovery_required(self):
        return bool(
            self.pending
            and (
                not self.trial
                or self.pending != (self.trial.tx,)
                or int(self._meta("controller_term")) != self.term
            )
        )

    def _record(self, tx):
        row = self.db.execute("SELECT body FROM trials WHERE tx=?", (tx,)).fetchone()
        return json.loads(row[0]) if row else {}

    def _write_trial(self, tx, **changes):
        self._check_term()
        self.db.execute(
            "INSERT OR REPLACE INTO trials VALUES(?,?)", (tx, canonical(self._record(tx) | changes))
        )

    def status(self, tx_id=None, *, detail=False):
        self._check_term()
        old = dict(head=self.head, pending=bool(self.pending))
        if not detail and tx_id is None:
            return old
        tx = tx_id or (self.pending or (None,))[0]
        record = self._record(tx)
        failed = self.recovery_required
        return dict(
            **old,
            tx_id=tx,
            committed_version=self.head,
            serving_version=None if failed else self.env.manifest_digest if self.trial else self.head,
            epoch=self.epoch,
            controller_term=self.term,
            recovery_required=failed,
            state="RECOVERY_REQUIRED" if failed else record.get("state", "IDLE"),
            trial_open=bool(self.trial and not failed),
            record=record,
        )

    async def stage(self, intent, *, probes=(), restore_probes=(), ttl_s=600, tx_id=None):
        if type(ttl_s) not in (int, float) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ConsistencyError("invalid trial TTL")
        if tx_id is not None and (not isinstance(tx_id, str) or not tx_id or len(tx_id) > 128):
            raise ConsistencyError("invalid tx_id")
        return await self._run(
            intent, "stage", tuple(probes), tuple(restore_probes), ttl=ttl_s, request_id=tx_id
        )

    def _owner(self, tx):
        self._check_term()
        if not self.trial or self.trial.tx != tx or self.pending != (tx,) or self.env.tx_id != tx:
            raise ConsistencyError("wrong or closed trial")
        return self.trial

    async def _paused(self, tx):
        fence = await self._call(self.adapter.pause)
        if (
            fence.tx_id != tx
            or not fence.fence_token
            or fence.running_after_drain
            or fence.waiting_after_drain
        ):
            raise RecoveryRequired("trial not drained")

    async def _sample(self, t, op):
        rows = (await self._witness(op, self.env.manifest_digest, t.plan)).ranks
        original = index_ranks(t.report.ranks, self.ranks)
        if any(r.pending_tx != t.tx or identity(r) != identity(original[r.rank]) for r in rows):
            raise RecoveryRequired("trial serving identity drift")
        return index_ranks(rows, self.ranks)

    async def _open_trial(self, body, plan, arm, report, restore, ttl, start, pause, phase, marked=None):
        tx = self.env.tx_id
        t = Trial(tx, body, plan, arm, report, tuple(restore), time() + ttl)
        with self.db:
            self._write_trial(
                tx, state="MATERIALIZED", witness=report, deadline=t.deadline, marked=marked
            )
        await self._sample(t, "trial_open")
        end = monotonic_ns()
        receipt = to_wire(
            dict(
                tx_id=tx,
                state="VERIFIED_TRIAL",
                serving_version=self.env.manifest_digest,
                committed_version=self.head,
                epoch=self.epoch,
                deadline=t.deadline,
                witness=report,
                timings=PhaseTimings(
                    **phase, pause_to_resume_ms=(end - pause) / 1e6, wall_ms=(end - start) / 1e6
                ),
            )
        )
        with self.db:
            self._write_trial(tx, state="VERIFIED_TRIAL", stage_receipt=receipt)
            self._event("trial_open")
        self.trial = t
        self.timer = asyncio.create_task(self._expire(t))
        return receipt

    async def _expire(self, t):
        await asyncio.sleep(max(0, t.deadline - time()))
        gate = getattr(self.adapter, "gate", None)
        async with gate.serial if gate else asyncio.Lock():
            if self.trial is not t:
                return
            try:
                await self.abort(t.tx)
            except BaseException:
                if gate:
                    gate.failed = True
            finally:
                if gate:
                    gate.open.set()

    def _forget(self):
        if (
            self.timer
            and not self.timer.done()
            and self.timer is not asyncio.current_task(loop=self.timer.get_loop())
        ):
            self.timer.cancel()
        self.timer = self.trial = None

    async def observe_start(self, tx_id):
        return await self._observe(tx_id, True)

    async def observe_stop(self, tx_id):
        return await self._observe(tx_id, False)

    async def _observe(self, tx, start):
        async with self.lock:
            t = self._owner(tx)
            if start != (t.observation is None) or (start and time() >= t.deadline):
                raise ConsistencyError("invalid observation window")
            try:
                await self._paused(tx)
                scheduler = getattr(self.adapter, "scheduler_evidence", None)
                sample = await asyncio.wait_for(scheduler(), self.timeout) if scheduler else {}
                if start:
                    t.scheduler = sample
                    t.observation = await self._sample(t, "trial_start")
                    return dict(tx_id=tx, observing=True)
                rows = await self._sample(t, "trial_stop")
                evidence = []
                for k, r in rows.items():
                    b = t.observation[k]
                    first = t.scheduler.get(r.dp_rank, {})
                    last = sample.get(r.dp_rank, {})
                    limits = ("max_num_seqs", "max_num_batched_tokens", "max_num_scheduled_tokens")
                    if any(first.get(key) != last.get(key) for key in (*limits, "pid")):
                        raise RecoveryRequired("scheduler changed during observation")
                    counts = {
                        key: delta(last[key], first[key])
                        for key in first.keys() & last.keys()
                        if key in ("c4_ok", "c8_err", "num_requests", "scheduled_tokens")
                    }
                    evidence.append(
                        dict(
                            rank=k,
                            scheduler_before=first,
                            scheduler_after=last,
                            scheduler_delta=counts,
                            version=r.version,
                            code_fingerprint=r.code_fingerprint,
                            graph_map=r.graph_map,
                            scheduler=r.runtime_readback,
                            **{
                                key: delta(getattr(r, key), getattr(b, key))
                                for key in (
                                    "graph_replays",
                                    "bucket_replays",
                                    "symbol_bucket_markers",
                                    "infer_call_counts",
                                    "eager_call_counts",
                                    "decode_python_calls",
                                )
                            },
                        )
                    )
                t.observation = None
                return dict(tx_id=tx, observing=False, ranks=evidence)
            except BaseException as exc:
                await self._trial_failure(exc)

    async def _trial_failure(self, exc):
        self._forget()
        cleanup = getattr(self.adapter, "strip_trial", None)
        if cleanup:
            try:
                await asyncio.wait_for(cleanup(self.env.tx_id), self.timeout)
            except BaseException:
                pass  # lost cleanup ACK: keep durable fence
        with self.db:
            self._event("recovery_required", str(exc))
        raise RecoveryRequired(str(exc)) from exc

    async def commit(self, tx_id, *, evidence_ref):
        if not isinstance(evidence_ref, str) or not evidence_ref.strip():
            raise ConsistencyError("missing external evidence")
        return await self._decide(tx_id, "commit", evidence_ref)

    async def abort(self, tx_id):
        return await self._decide(tx_id, "abort", None)

    async def _decide(self, tx, decision, evidence):
        async with self.lock:
            self._check_term()
            record = self._record(tx)
            if record.get("receipt"):
                if record["receipt"].get("reason") == "TTL_EXPIRED" and decision == "commit":
                    return record["receipt"]
                if (decision, evidence) != (record["decision"], record["evidence_ref"]):
                    raise ConsistencyError("conflicting decision")
                return record["receipt"]
            t = self._owner(tx)
            commit = decision == "commit"
            if commit and t.observation is not None:
                raise ConsistencyError("trial observing")
            try:
                await self._paused(tx)
                if commit and time() < t.deadline:
                    await self._sample(t, "trial_check")
                expired = time() >= t.deadline
                if expired:
                    commit = False
                    evidence = None
                if commit:
                    await self._commit_verified(t.body, t.report, t.plan, "stage", evidence)
                else:
                    with self.db:
                        self._write_trial(tx, decision="abort", evidence_ref=None)
                    rows = await self._call(self.adapter.transition, "abort", self.head)
                    self._rows(rows, "abort", self.head)
                    self._compare(rows)
                    rst = await self._witness("restored", self.head, t.plan, t.restore)
                    before = index_ranks(t.arm.ranks, self.ranks)
                    if (
                        rst.restore_accuracy_passed is not True
                        or rst.verdict not in (Verdict.UNVERIFIED, Verdict.RESTORE_VERIFIED)
                        or not rst.production_compatible
                        or rst.rejection_reasons
                        or not recovery_coverage(
                            t.restore, rst.probes, numeric=t.plan.recapture_decode_graph
                        )
                        or any(
                            r.pending_tx is not None
                            or r.stream_state_unknown
                            or any(
                                getattr(r, k) != getattr(before[r.rank], k)
                                for k in (
                                    "incarnation",
                                    "logical_state",
                                    "graph_map",
                                    "descriptor_graphs",
                                    "bank_states",
                                    "compiler_witness",
                                )
                            )
                            for r in rst.ranks
                        )
                    ):
                        raise RecoveryRequired("trial restore failed")
                    # Adapters supply raw observations. Only the coordinator can
                    # attest restoration after checking the pre-stage identities.
                    rst = replace(rst, verdict=Verdict.RESTORE_VERIFIED, ok=True)
                await self._call(self.adapter.resume)
                state = "COMMITTED" if commit else "RESTORED"
                result = dict(
                    tx_id=tx,
                    state=state,
                    committed_version=self.head,
                    serving_version=self.head,
                    epoch=self.epoch,
                    evidence_ref=evidence,
                )
                if not commit:
                    result["restored"] = to_wire(rst)
                    if expired:
                        result["reason"] = "TTL_EXPIRED"
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    self._write_trial(tx, state=state, receipt=result)
                    self._event(state, result)
                    self.db.execute("DELETE FROM pending WHERE tx=?", (tx,))
                self._forget()
                self._reclaim_database()
                return result
            except BaseException as exc:
                await self._trial_failure(exc)
