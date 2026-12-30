"""Open decisions retain worker undo journals. Only this process owns the live trial."""

import asyncio
import math
from dataclasses import dataclass
from time import monotonic_ns, time

from .recovery import RestorationMode
from .types import ConsistencyError, FencedError, PhaseTimings, RecoveryRequired, digest, to_wire
from .witness import index_ranks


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
    context: object = None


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

    def _unresolved_pending(self):
        """After the term check, only a local operation or verified trial owns a live row."""
        pending = self.ledger.pending_operation()
        if pending is None:
            return False
        tx, kind = pending
        if kind == "resume_pending":
            return True
        if self.trial is not None:
            return kind != "stage" or tx != self.trial.tx
        return tx != self._in_flight_tx

    @property
    def recovery_required(self):
        try:
            self._check_term()
        except FencedError:
            return True
        unresolved = self._unresolved_pending()
        if unresolved and self.trial is not None:
            self._fence_admission()
        return unresolved

    def _record(self, tx):
        return self.ledger.record(tx)

    def _write_trial(self, tx, **changes):
        self.ledger.write_trial(tx, **changes)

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
            serving_version=None if failed else self.trial.context.target if self.trial else self.head,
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
        if not self.trial or self.trial.tx != tx or self.pending != (tx,) or self.trial.context.tx != tx:
            raise ConsistencyError("wrong or closed trial")
        return self.trial

    async def _paused(self, tx):
        await self._pause_and_verify_drain(self._owner(tx).context)

    async def _sample(self, t, op):
        rows = (await self._witness(op, t.context.target, t.plan, ctx=t.context)).ranks
        original = index_ranks(t.report.ranks, self.ranks)
        if any(r.pending_tx != t.tx or identity(r) != identity(original[r.rank]) for r in rows):
            raise RecoveryRequired("trial serving identity drift")
        return index_ranks(rows, self.ranks)

    def _fence_admission(self):
        fence = getattr(self.adapter, "fence_admission", None)
        if fence is not None:
            fence()

    def _release_admission(self, *, trial=False):
        self._check_term()
        release = getattr(self.adapter, "release_admission", None)
        if trial or release is None:
            release = getattr(self.adapter, "release_trial_admission", None) or release
        if release is not None:
            release()

    async def _open_trial(self, ctx, report, ttl, marked=None):
        tx = ctx.tx
        t = Trial(tx, ctx.body, ctx.plan, ctx.arm, report, tuple(ctx.restore), time() + ttl, context=ctx)
        self._write_trial(tx, state="MATERIALIZED", witness=report, deadline=t.deadline, marked=marked)
        try:
            await self._sample(t, "trial_open")
        except Exception as exc:
            raise RecoveryRequired(f"trial open failed: {exc}") from exc
        end = monotonic_ns()
        receipt = to_wire(
            dict(
                tx_id=tx,
                state="VERIFIED_TRIAL",
                serving_version=ctx.target,
                committed_version=self.head,
                epoch=self.epoch,
                deadline=t.deadline,
                witness=report,
                timings=PhaseTimings(
                    **ctx.timings,
                    pause_to_resume_ms=(end - ctx.pause) / 1e6,
                    wall_ms=(end - ctx.start) / 1e6,
                ),
            )
        )
        try:
            self.ledger.open_trial(tx, receipt)
        except Exception as exc:
            raise RecoveryRequired(f"trial persistence failed: {exc}") from exc
        self.trial = t
        self.timer = asyncio.create_task(self._expire(t))
        self._release_admission(trial=True)
        return receipt

    async def _expire(self, t):
        await asyncio.sleep(max(0, t.deadline - time()))

        async def do_abort():
            if self.trial is not t:
                return False
            await self.abort(t.tx)

        try:
            await self.compat.expire(do_abort)
        except Exception:
            # A failed decision retains pending. The adapter owns admission.
            if self.trial is t:
                self._fence_admission()
                self._forget()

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
                scheduler = self.compat.scheduler_evidence
                sample = await asyncio.wait_for(scheduler(), self.timeout) if scheduler else {}
                if start:
                    t.scheduler = sample
                    t.observation = await self._sample(t, "trial_start")
                    self._release_admission(trial=True)
                    return dict(tx_id=tx, observing=True)
                rows = await self._sample(t, "trial_stop")
                limits, counters = self.compat.scheduler_schema()
                evidence = []
                for k, r in rows.items():
                    b = t.observation[k]
                    first = t.scheduler.get(r.dp_rank, {})
                    last = sample.get(r.dp_rank, {})
                    if any(first.get(key) != last.get(key) for key in limits):
                        raise RecoveryRequired("scheduler changed during observation")
                    counts = {
                        key: delta(last[key], first[key])
                        for key in first.keys() & last.keys()
                        if key in counters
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
                self._release_admission(trial=True)
                return dict(tx_id=tx, observing=False, ranks=evidence)
            except BaseException as exc:
                await self._trial_failure(t, exc)

    async def _trial_failure(self, t, exc):
        self._fence_admission()
        self._forget()
        self._check_term()
        cleanup = self.compat.strip_trial
        if cleanup:
            try:
                await asyncio.wait_for(cleanup(t.tx), self.timeout)
            except BaseException:
                pass  # lost cleanup ACK: keep durable fence
        self.ledger.event(t.tx, "recovery_required", str(exc))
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
                    await self._commit_verified(t.context, t.report, evidence)
                else:
                    self._write_trial(tx, decision="abort", evidence_ref=None)
                    rst = await self._abort_and_verify_restore(t.context, RestorationMode.TRIAL_ABORT)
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
                await self._finish_and_resume(t.context, state, result, state=state, receipt=result)
                self._forget()
                self._reclaim_database()
                return result
            except BaseException as exc:
                await self._trial_failure(t, exc)
