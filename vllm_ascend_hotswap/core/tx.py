"""Durable two-phase coordinator. A missing acknowledgement is never an abort vote."""

import asyncio
from dataclasses import replace
import json
import sqlite3
from time import monotonic_ns, time, time_ns
from uuid import uuid4

from .trial import TrialLifecycle
from .graph_bank import _malloc_trim
from .tiering import plan_patch, reverse_intent
from .types import (
    to_wire,
    TxEnvelope,
    PhaseTimings,
    TxReceipt,
    WitnessReport,
    CompiledOpBypassError,
    HotSwapTier,
    Verdict,
    PhysicalIncarnation,
    ConsistencyError,
    FencedError,
    RecoveryRequired,
    canonical,
    digest,
    parse_intent,
    strict_rpc_ok,
)
from .witness import WitnessGate, index_ranks, fresh, parity

# Index the terminal flag so reclaim never reparses thousands of Top-20
# receipts on the timed rollback path. Existing two-column ledgers still work.
_TERMINAL = "json_extract(body, '$.state') IN ('COMMITTED','RESTORED','REJECTED','RESTARTED')"
_SCHEMA = f"""
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS trials(tx TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS terminal_trials ON trials(({_TERMINAL}));
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);  -- controller_term, current_epoch
CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS head(singleton INTEGER PRIMARY KEY CHECK(singleton=1), version TEXT NOT NULL, epoch INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS pending(singleton INTEGER PRIMARY KEY CHECK(singleton=1), tx TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, started_ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS logical_state(version TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS incarnation(rank INTEGER PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS witnesses(seq INTEGER PRIMARY KEY AUTOINCREMENT, tx TEXT NOT NULL, stage TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tx TEXT NOT NULL, phase TEXT NOT NULL, detail TEXT NOT NULL);
"""


class HotSwapTransactionController(TrialLifecycle):
    def __init__(
        self, adapter, db_path=":memory:", *, base_version="Base", timeout=90, max_events_rows=2000
    ):
        if type(max_events_rows) is not int or max_events_rows < 1:
            raise ValueError("invalid retention")
        self.max_events_rows = max_events_rows
        self.next_key = None
        self.adapter, self.timeout = adapter, timeout
        self.ranks = frozenset(adapter.ranks)
        self.participants = digest(sorted((0, r) for r in self.ranks))
        self.lock = asyncio.Lock()
        self.db = sqlite3.connect(db_path)
        self.db.executescript(_SCHEMA)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.term = int(self._meta("controller_term") or 0) + 1
            self._set("controller_term", self.term)
        self.base_version = base_version
        self.head, self.epoch = self.db.execute("SELECT version,epoch FROM head").fetchone() or (
            base_version,
            0,
        )

    def close(self):
        self._forget()
        self.db.close()

    def _reclaim_database(self):
        with self.db:
            for table in ("events", "witnesses"):
                self.db.execute(
                    f"DELETE FROM {table} WHERE seq <= (SELECT seq FROM {table} ORDER BY seq DESC LIMIT 1 OFFSET ?)",
                    (self.max_events_rows,),
                )
            # INSERT OR REPLACE gives each decision a fresh rowid. Only
            # completed decisions count toward the retention limit.
            self.db.execute(
                f"""DELETE FROM trials WHERE rowid IN (
                    SELECT rowid FROM trials
                    WHERE ({_TERMINAL}) = 1
                      AND tx NOT IN (SELECT tx FROM pending)
                    ORDER BY rowid DESC LIMIT -1 OFFSET ?
                )""",
                (self.max_events_rows,),
            )
        # Checkpoint only after the pending-row deletion has committed.
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        self.db.execute("PRAGMA shrink_memory")
        _malloc_trim()

    def _meta(self, key):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row and row[0]

    def _set(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, str(value)))

    @property
    def pending(self):
        return self.db.execute("SELECT tx FROM pending").fetchone()

    def _event(self, phase, detail=None):
        self.db.execute(
            "INSERT INTO events(ts,tx,phase,detail) VALUES(?,?,?,?)",
            (time(), self.env.tx_id, phase, canonical(detail)),
        )

    def _start(self, target):
        self.env = TxEnvelope(
            self.term, uuid4().hex, self.epoch, self.epoch + 1, self.participants, target, 0
        )

    def _check_term(self):
        if int(self._meta("controller_term")) != self.term:
            raise FencedError("stale controller term")

    async def _call(self, method, *args, **kwargs):
        self._check_term()
        self.env = replace(self.env, cmd_seq=self.env.cmd_seq + 1)
        reply = await asyncio.wait_for(method(self.env, *args, **kwargs), self.timeout)
        self._check_term()
        if isinstance(reply, (dict, bool)) and not strict_rpc_ok(reply):
            raise ConsistencyError("negative utility acknowledgement")
        return reply

    def _rows(self, rows, op, version):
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
                or r.tx_id != self.env.tx_id
                or r.version != version
                or r.logical_state.version != version
                or r.logical_state.manifest_digest != version
            ):
                raise ConsistencyError("invalid " + op + " receipt")
            if op in ("abort", "commit", "inspect") and r.pending_tx is not None:
                raise ConsistencyError("uncleared transaction")
            if op in ("prepare", "materialize", "activate") and (
                r.pending_tx != self.env.tx_id or r.prepared_version != self.env.manifest_digest
            ):
                raise ConsistencyError("wrong staged transaction")
        return indexed

    def _save(self, rows, *, head=None, epoch=None):
        head = self.head if head is None else head
        epoch = self.epoch if epoch is None else epoch
        self.db.execute("INSERT OR REPLACE INTO head VALUES(1,?,?)", (head, epoch))
        self._set("current_epoch", epoch)
        self.db.execute(
            "INSERT OR REPLACE INTO logical_state VALUES(?,?)",
            (head, canonical({r.rank: r.logical_state for r in rows})),
        )
        self.db.executemany(
            "INSERT OR REPLACE INTO incarnation VALUES(?,?)",
            [(r.rank, canonical(r.incarnation)) for r in rows],
        )

    def _identities(self):
        return {
            k: PhysicalIncarnation(**json.loads(v))
            for k, v in self.db.execute("SELECT rank,body FROM incarnation")
        }

    def _compare(self, rows, restart=False, expected_version=None):
        current = {r.rank: r.incarnation for r in rows}
        saved = self._identities()
        if restart:
            if current.keys() != saved.keys():
                raise RecoveryRequired("restart rank set changed")
            fresh(saved.values(), current.values())
            if any(p.incarnation_epoch != saved[k].incarnation_epoch + 1 for k, p in current.items()):
                raise RecoveryRequired("incarnation epoch not incremented")
        elif saved != current:
            raise FencedError("worker incarnation changed")
        version = self.head if expected_version is None else expected_version
        row = self.db.execute("SELECT body FROM logical_state WHERE version=?", (version,)).fetchone()
        if row is None or row[0] != canonical({r.rank: r.logical_state for r in rows}):
            raise ConsistencyError("logical state changed")

    async def inspect(self):
        async with self.lock:
            return await self._inspect()

    async def _inspect(self):
        if self.pending:
            raise RecoveryRequired("pending decision requires restart")
        self._start(self.head)
        rows = await self._call(self.adapter.transition, "inspect", self.head)
        self._rows(rows, "inspect", self.head)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_term()
            if self._identities():
                self._compare(rows)
            else:
                self._save(rows)
                self.db.execute("INSERT INTO versions VALUES(?,?)", (self.head, "{}"))
                self._event("bootstrap")

        return rows

    async def bootstrap(self):
        async with self.lock:
            return await self._inspect()

    def version(self, key):
        row = self.db.execute("SELECT body FROM versions WHERE id=?", (key,)).fetchone()
        if not row:
            raise ConsistencyError("unknown version")
        return json.loads(row[0])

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
        rows = await self.adapter.background(action, dict(term=self.term, epoch=self.epoch, **kwargs))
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

    async def _witness(self, stage, version, plan, probes=()):
        w = await self._call(self.adapter.witness, stage, version, plan, probes=probes)
        if (
            w.stage != stage
            or w.tx_id != self.env.tx_id
            or w.expected_version != version
            or w.effective_tier != plan.effective_tier
        ):
            raise ConsistencyError("wrong witness window")
        index_ranks(w.ranks, self.ranks)
        if any(r.version != version or r.logical_state.version != version for r in w.ranks):
            raise ConsistencyError("wrong witness version")
        return w

    def _vote(self, rows, plan):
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
        if plan.effective_tier == 3 and self.env.manifest_digest in rows[0].resident_banks:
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
            self._start(target)
            if request_id:
                self.env = replace(self.env, tx_id=request_id)
            tx = self.env.tx_id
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
                    or any(any(key != base and state != "prewarmed" for key,state in r.resident_banks.items())
                           or r.resident_banks.get(target) not in (None,"prewarmed") for r in rows)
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
            if kind == "stage" and not prepared and hasattr(self.adapter, "background"):
                await self._jobs("preflight", intent=to_wire(intent))
            manifest = dict(
                body,
                kind=kind,
                prepared=prepared,
                version=target,
                restore=self.version(target) if kind == "rollback" else None,
                rollback_of=rollback_of,
            )
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self._check_term()
                self.db.execute("INSERT INTO pending VALUES(1,?,?,?,?)", (tx, kind, target, time()))
                if kind == "stage":
                    self._write_trial(
                        tx,
                        state="PREPARING",
                        parent=base,
                        candidate=target,
                        epoch=self.epoch,
                        controller_term=self.term,
                        manifest_digest=digest(manifest),
                        request=request,
                    )
                self._event("begin", manifest)
            pause = None
            phase = {}
            arm = None
            staging = False
            materialized = False
            votes = ()
            decided = False
            shadow = prepared or (
                caps.supports_online_shadow_prepare
                and plan.effective_tier <= 2
                and kind in ("apply", "stage")
            )
            if prepared:
                self.next_key = None

            async def active_witness(plan):
                # Time the controller's actual active witness window, once per pass.
                # Concurrent ranks and batched probes must not be summed.
                begin = monotonic_ns()
                result = await self._witness("active", target, plan, probes)
                phase["witness_ms"] = phase.get("witness_ms", 0.0) + (monotonic_ns() - begin) / 1e6
                return result

            async def timed(name, method, *args, **kw):
                t = monotonic_ns()
                result = await self._call(method, *args, **kw)
                phase[name] = (monotonic_ns() - t) / 1e6
                return result

            try:
                if shadow:
                    votes = await timed("compile_ms", self.adapter.shadow_prepare, base, manifest, plan)
                    self._rows(votes, "prepare", base)
                    self._vote(votes, plan)
                pause = monotonic_ns()
                fence = await timed("drain_ms", self.adapter.pause)
                if (
                    fence.tx_id != tx
                    or not fence.fence_token
                    or fence.running_after_drain
                    or fence.waiting_after_drain
                ):
                    raise RecoveryRequired("not drained")
                current = await self._call(self.adapter.transition, "inspect", base)
                self._rows(current, "inspect", base)
                self._compare(current)
                arm = await self._witness("arm", base, plan)
                self._compare(arm.ranks)
                if any(r.pending_tx for r in arm.ranks):
                    raise RecoveryRequired("arm identity mismatch")
                staging = True
                if shadow:
                    sealed = await self._call(self.adapter.seal_shadow, base)
                    self._rows(sealed, "materialize", base)
                    self._compare(sealed)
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
                    if self._vote(sealed, plan) != self._vote(votes, plan):
                        raise ConsistencyError("shadow vote changed")
                if not shadow:
                    votes = await timed("compile_ms", self.adapter.prepare, base, manifest, plan)
                self._rows(votes, "prepare", base)
                self._compare(votes)
                vote = self._vote(votes, plan)
                # Even a failed RPC may already have built on some ranks.
                materialized = True
                material = await timed("capture_ms", self.adapter.materialize, base, manifest, plan)
                self._rows(material, "materialize", base)
                self._compare(material)
                slowest = max(material, key=lambda r: r.invalidate_ms + r.recompile_ms)
                for key in ("invalidate_ms", "recompile_ms"):
                    phase[key] = getattr(slowest, key)
                    phase["capture_ms"] -= phase[key]
                if phase["capture_ms"] < 0 or min(phase.values()) < 0:
                    raise ConsistencyError("contradictory worker timings")
                if self._vote(material, plan) != vote:
                    raise ConsistencyError("capture disagrees with vote")
                if kind == "prewarm":
                    done = await self._call(self.adapter.transition, "abort", base, preserve_prewarm=True)
                    self._rows(done, "abort", base)
                    self._compare(done)
                    report = None
                    verdict = Verdict.PREWARMED
                    decided = True
                else:
                    activated = await timed(
                        "rollback_ms" if kind == "rollback" else "activate_ms",
                        self.adapter.transition,
                        "activate",
                        base,
                        target,
                    )
                    activated = self._rows(activated, "activate", target)
                    verify = monotonic_ns()
                    if getattr(self.adapter, "fuse_witness", False):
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
                        post = WitnessReport(
                            tx, "post_apply", target, plan.effective_tier, time_ns(), ranks
                        )
                    else:
                        post = await self._witness("post_apply", target, plan)
                    defaults = probes or getattr(self.adapter, "probes", ())
                    minimum = max((p.get("min_replays", 2) for p in defaults), default=2)
                    if minimum > plan.min_replays:
                        plan = replace(plan, min_replays=minimum)
                    active = await active_witness(plan)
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
                        clean = await timed(
                            "clean_recapture_ms", self.adapter.transition, "clean", base, target
                        )
                        self._rows(clean, "clean", target)
                        start_clean = monotonic_ns()
                        clean_post = await self._witness("post_apply", target, plan)
                        served = await active_witness(plan)
                        report = WitnessGate(self.ranks).evaluate_clean(
                            plan, arm, report, clean_post, served
                        )
                        phase["clean_verify_ms"] = (monotonic_ns() - start_clean) / 1e6
                    if kind == "rollback":
                        (saved,) = self.db.execute(
                            "SELECT body FROM logical_state WHERE version=?", (target,)
                        ).fetchone()
                        if saved != canonical({r.rank: r.logical_state for r in report.ranks}):
                            raise ConsistencyError("rollback logical identity mismatch")
                    verdict = report.verdict
                    decided = True
                    if kind == "stage":
                        return await self._open_trial(
                            body,
                            plan,
                            arm,
                            report,
                            restore_probes,
                            ttl,
                            start,
                            pause,
                            phase,
                            marked if plan.recapture_clean_graph else None,
                        )
                    commit_start = monotonic_ns()
                    await self._commit_verified(
                        body, report, plan, kind, marked=marked if plan.recapture_clean_graph else None
                    )
                    phase["commit_ms"] = (monotonic_ns() - commit_start) / 1e6
                await self._call(self.adapter.resume)
                with self.db:
                    self._event(
                        "committed" if report else "prewarmed",
                        dict(
                            verdict=verdict.value,
                            version=self.head,
                            staged_version=target if not report else None,
                        ),
                    )
                    self.db.execute("DELETE FROM pending")
                self._reclaim_database()
                end = monotonic_ns()
                timings = PhaseTimings(
                    **phase, pause_to_resume_ms=(end - pause) / 1e6, wall_ms=(end - start) / 1e6
                )
                return TxReceipt(
                    tx,
                    verdict,
                    self.head,
                    self.epoch,
                    plan.effective_tier,
                    timings,
                    report,
                    staged_version=target if kind == "prewarm" else None,
                    capture_profile_ms=tuple(r.capture_profile_ms for r in material),
                )
            except BaseException as exc:
                uncertain = (
                    TimeoutError,
                    asyncio.TimeoutError,
                    ConnectionError,
                    OSError,
                    EOFError,
                    RecoveryRequired,
                    FencedError,
                    asyncio.CancelledError,
                    sqlite3.Error,
                )
                # A transport failure can hide a partial pause even before prepare.
                if prepared and not materialized:
                    try:
                        await self._cancel_prepare()
                    except BaseException as failure:
                        raise RecoveryRequired("shadow cleanup uncertain") from failure
                if not staging and isinstance(exc, uncertain):
                    with self.db:
                        self._event("recovery_required", str(exc))
                    raise RecoveryRequired(str(exc)) from exc
                if not staging:
                    try:
                        try:
                            if shadow:
                                await self.adapter.discard_shadow(tx)
                        finally:
                            if shadow or pause is not None:
                                await self._call(self.adapter.resume)
                    except BaseException as failure:
                        with self.db:
                            self._event("recovery_required", str(failure))
                        raise RecoveryRequired(str(failure)) from failure
                    with self.db:
                        self._event("aborted_before_staging", str(exc))
                        if kind == "stage":
                            self._write_trial(tx, state="REJECTED", decision="abort")
                        self.db.execute("DELETE FROM pending")
                    self._reclaim_database()
                    raise
                if shadow:
                    try:
                        await self.adapter.discard_shadow(tx)
                    except Exception as failure:
                        # A confirmed abort also clears worker-side shadows.
                        if isinstance(exc, uncertain) or decided:
                            raise RecoveryRequired(str(failure)) from failure
                if not decided and arm is not None and not isinstance(exc, uncertain):
                    try:
                        with self.db:
                            report = getattr(exc, "report", None)
                            self._event(
                                "decide_abort",
                                {"error": str(exc), "probes": to_wire(report.probes) if report else []},
                            )
                        restored = await self._call(self.adapter.transition, "abort", base)
                        self._rows(restored, "abort", base)
                        self._compare(restored)
                        untouched = (
                            not materialized
                            and not shadow
                            and len(votes) == len(self.ranks)
                            and {r.rank for r in votes} == set(self.ranks)
                            and any(r.error for r in votes)
                            and all(
                                r.server_untouched is True
                                and r.op == "prepare"
                                and r.tx_id == self.env.tx_id
                                and r.controller_term == self.term
                                and r.version == base
                                for r in votes
                            )
                        )
                        rst = await self._witness(
                            "restored", base, plan, None if untouched else restore_probes
                        )
                        old = index_ranks(arm.ranks, self.ranks)
                        reasons = []
                        if not untouched:
                            if not rst.probes:
                                reasons.append("missing restore probes")
                            for p in rst.probes:
                                if not parity((p,)):
                                    reasons.append(
                                        f"probe {p.probe_id} actual={p.output_digest} "
                                        f"expected={p.expected_digest}"
                                    )
                            if not rst.restore_accuracy_passed:
                                reasons.append("restore_accuracy_passed=False")
                        for r in rst.ranks:
                            for field in ("bank_states", "graph_map", "incarnation", "logical_state"):
                                actual, expected = getattr(r, field), getattr(old[r.rank], field)
                                if actual != expected:
                                    reasons.append(
                                        f"rank {r.rank} {field} actual={actual!r} expected={expected!r}"
                                    )
                            if r.pending_tx is not None:
                                reasons.append(f"rank {r.rank} pending_tx={r.pending_tx!r} expected=None")
                        if reasons:
                            with self.db:
                                self._event("abort_verify_failed", {"reasons": reasons, "witness": rst})
                            raise RecoveryRequired("rollback not clean: " + "; ".join(reasons))
                        await self._call(self.adapter.resume)
                        with self.db:
                            self._event("aborted", rst)
                            if kind == "stage":
                                self._write_trial(tx, state="RESTORED", decision="abort", restored=rst)
                            self.db.execute("DELETE FROM pending")
                        self._reclaim_database()
                    except BaseException as failure:
                        with self.db:
                            self._event("recovery_required", str(failure))
                        raise RecoveryRequired(str(failure)) from failure
                    raise
                with self.db:
                    self._event("recovery_required", str(exc))
                raise RecoveryRequired(str(exc)) from exc

    async def _commit_verified(self, body, report, plan, kind, evidence=None, marked=None):
        tx, target, base = self.env.tx_id, self.env.manifest_digest, self.head
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_term()
            self.head, self.epoch = target, self.env.target_epoch
            if kind != "rollback":
                self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?)", (target, canonical(body)))
            self._save(report.ranks)
            if kind == "stage":
                self._write_trial(tx, decision="commit", evidence_ref=evidence)
            if marked is not None:
                self.db.execute(
                    "INSERT INTO witnesses(tx,stage,body) VALUES(?,?,?)",
                    (tx, "marked", canonical(marked)),
                )
            self.db.execute(
                "INSERT INTO witnesses(tx,stage,body) VALUES(?,?,?)",
                (tx, "active", canonical(report)),
            )
            self._event("decide_commit")
        done = await self._call(self.adapter.transition, "commit", base, target)
        self._rows(done, "commit", target)
        self.next_key = None
        self._compare(done)
        if plan.recapture_decode_graph:
            proved = {r.rank: r.graph_map for r in report.ranks}
            if any(r.graph_map != proved[r.rank] for r in done):
                raise RecoveryRequired("served graph changed after verification")

    async def confirm_restart(self, *, probes=(), reset_to_base=True):
        async with self.lock:
            if self.trial or not self.pending:
                raise ConsistencyError("no pending transaction")
            self._start(self.head)
            rows = await self._call(
                self.adapter.transition, "inspect", self.head, self.head, replace=True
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
            self._rows(rows, "inspect", recovery_version)
            by_rank = {r.rank: r for r in rows}
            reset = recovery_version != self.head
            epoch = self.epoch + int(reset)
            if reset:
                # Replacement inspect installs base_epoch in each worker's command
                # fence. Adopt the new epoch before probing and releasing admission.
                self._start(recovery_version)
                self.env = replace(self.env, base_epoch=epoch, target_epoch=epoch + 1)
                rows = await self._call(
                    self.adapter.transition, "inspect", recovery_version, recovery_version, replace=True
                )
                self._rows(rows, "inspect", recovery_version)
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
            w = await self._witness("restart", recovery_version, plan, probes)
            if (
                not parity(w.probes)
                or (probes and len(w.probes) != len(probes))
                or any(
                    isinstance(request, dict)
                    and (
                        request.get("id", result.probe_id) != result.probe_id
                        or (
                            request.get("expected_digest")
                            and request["expected_digest"] != result.output_digest
                        )
                    )
                    for request, result in zip(probes, w.probes)
                )
                or any(
                    r.incarnation != by_rank[r.rank].incarnation
                    or r.pending_tx is not None
                    or r.logical_state != by_rank[r.rank].logical_state
                    for r in w.ranks
                )
            ):
                raise RecoveryRequired("invalid restart canary")
            # Resume workers BEFORE deleting pending / bumping saved incarnation so a
            # controller crash or resume failure never drops the fence or breaks retry.
            try:
                await self._call(self.adapter.resume)
            except BaseException as exc:
                with self.db:
                    self._event("restart_resume_failed", str(exc))
                raise RecoveryRequired("restart resume failed") from exc
            prior_head = self.head
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self._check_term()
                self._save(rows, head=recovery_version, epoch=epoch)
                if self._record(self.pending[0]):
                    self._write_trial(self.pending[0], state="RESTARTED", recovered_head=recovery_version)
                self._event(
                    "restart_confirmed",
                    {
                        "witness": w,
                        "prior_head": prior_head,
                        "recovered_head": recovery_version,
                        "reset_to_base": reset,
                    },
                )
                self.db.execute("DELETE FROM pending")
            self.head, self.epoch = recovery_version, epoch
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
