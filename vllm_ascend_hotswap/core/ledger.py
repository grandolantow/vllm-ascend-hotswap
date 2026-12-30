"""Durable transaction state. All ownership changes serialize on BEGIN IMMEDIATE."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from time import time

from .graph_bank import _malloc_trim
from .types import ConsistencyError, FencedError, PhysicalIncarnation, canonical, digest

LedgerError = sqlite3.Error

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


class TxLedger:
    def __init__(self, db_path=":memory:", *, base_version="Base", max_events_rows=2000):
        if type(max_events_rows) is not int or max_events_rows < 1:
            raise ValueError("invalid retention")
        self.max_events_rows = max_events_rows
        self._owned_tx = None
        self.db = sqlite3.connect(db_path)
        self.db.executescript(_SCHEMA)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.term = int(self.get_meta("controller_term") or 0) + 1
            self._put_meta("controller_term", self.term)
        self.head, self.epoch = self.db.execute("SELECT version,epoch FROM head").fetchone() or (
            base_version,
            0,
        )

    def close(self):
        self.db.close()

    @staticmethod
    def has_pending(path):
        path = Path(path)
        if not path.is_file() or not path.stat().st_size:
            return False
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return bool(db.execute("SELECT 1 FROM pending").fetchone())

    def check_term(self):
        if self.get_meta("controller_term") != str(self.term):
            raise FencedError("stale controller term")

    @contextmanager
    def atomic(self, tx=None, *, restart=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.check_term()
            if tx is not None and self.pending != (tx,):
                raise FencedError("pending transaction changed")
            # Opening an existing ledger acquires a term, not an in-flight decision.
            # Only verified restart may retire an inherited pending transaction.
            if tx is not None and not restart and self._owned_tx != tx:
                raise FencedError("pending transaction belongs to another term")
            yield

    def reclaim(self):
        with self.atomic():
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

    def get_meta(self, key):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row and row[0]

    def _put_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, str(value)))

    def pending_operation(self):
        return self.db.execute("SELECT tx, kind FROM pending").fetchone()

    @property
    def pending(self):
        return self.db.execute("SELECT tx FROM pending").fetchone()

    def _event(self, tx, phase, detail=None):
        self.db.execute(
            "INSERT INTO events(ts,tx,phase,detail) VALUES(?,?,?,?)",
            (time(), tx, phase, canonical(detail)),
        )

    def set_meta(self, key, value):
        with self.atomic():
            self._put_meta(key, value)

    def event(self, tx, phase, detail=None):
        with self.atomic():
            self._event(tx, phase, detail)

    def next_incarnation_epoch(self):
        return max((r.incarnation_epoch for r in self.saved_identities().values()), default=-1) + 1

    def _save(self, rows, *, head=None, epoch=None):
        head = self.head if head is None else head
        epoch = self.epoch if epoch is None else epoch
        self.db.execute("INSERT OR REPLACE INTO head VALUES(1,?,?)", (head, epoch))
        self._put_meta("current_epoch", epoch)
        self.db.execute(
            "INSERT OR REPLACE INTO logical_state VALUES(?,?)",
            (head, canonical({r.rank: r.logical_state for r in rows})),
        )
        self.db.executemany(
            "INSERT OR REPLACE INTO incarnation VALUES(?,?)",
            [(r.rank, canonical(r.incarnation)) for r in rows],
        )

    def saved_identities(self):
        return {
            k: PhysicalIncarnation(**json.loads(v))
            for k, v in self.db.execute("SELECT rank,body FROM incarnation")
        }

    def version(self, key):
        row = self.db.execute("SELECT body FROM versions WHERE id=?", (key,)).fetchone()
        if not row:
            raise ConsistencyError("unknown version")
        return json.loads(row[0])

    def record(self, tx):
        row = self.db.execute("SELECT body FROM trials WHERE tx=?", (tx,)).fetchone()
        return json.loads(row[0]) if row else {}

    def write_trial(self, tx, **changes):
        with self.atomic():
            self._put_trial(tx, **changes)

    def _put_trial(self, tx, **changes):
        self.db.execute(
            "INSERT OR REPLACE INTO trials VALUES(?,?)", (tx, canonical(self.record(tx) | changes))
        )

    def logical_state(self, version):
        row = self.db.execute("SELECT body FROM logical_state WHERE version=?", (version,)).fetchone()
        return row and row[0]

    def bootstrap(self, tx, rows):
        with self.atomic():
            self._save(rows)
            self.db.execute("INSERT INTO versions VALUES(?,?)", (self.head, "{}"))
            self._event(tx, "bootstrap")

    def begin(self, tx, kind, target, manifest, request=None):
        with self.atomic():
            self.db.execute("INSERT INTO pending VALUES(1,?,?,?,?)", (tx, kind, target, time()))
            if kind == "stage":
                self._put_trial(
                    tx,
                    state="PREPARING",
                    parent=self.head,
                    candidate=target,
                    epoch=self.epoch,
                    controller_term=self.term,
                    manifest_digest=digest(manifest),
                    request=request,
                )
            self._event(tx, "begin", manifest)
        self._owned_tx = tx

    def decide_commit(self, env, body, report, kind, evidence, marked):
        tx, target = env.tx_id, env.manifest_digest
        with self.atomic(tx):
            if env.controller_term != self.term:
                raise FencedError("stale decision envelope")
            if kind != "rollback":
                self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?)", (target, canonical(body)))
            self._save(report.ranks, head=target, epoch=env.target_epoch)
            if kind == "stage":
                self._put_trial(tx, decision="commit", evidence_ref=evidence)
            if marked is not None:
                self.db.execute(
                    "INSERT INTO witnesses(tx,stage,body) VALUES(?,?,?)",
                    (tx, "marked", canonical(marked)),
                )
            self.db.execute(
                "INSERT INTO witnesses(tx,stage,body) VALUES(?,?,?)",
                (tx, "active", canonical(report)),
            )
            self._event(tx, "decide_commit")

        self.head, self.epoch = target, env.target_epoch

    def _clear(self, tx):
        # pending has no term column. Match its owner against meta in the
        # same write transaction, including recovery by a replacement term.
        deleted = self.db.execute(
            """
            DELETE FROM pending WHERE tx=? AND
            (SELECT value FROM meta WHERE key='controller_term')=?
        """,
            (tx, str(self.term)),
        )
        if deleted.rowcount != 1:
            raise FencedError("pending ownership lost")

    def finish(self, tx, phase, detail, *, keep_pending=False, **trial):
        """Persist the decision before resume, withholding any replayable receipt until ACK."""
        with self.atomic(tx):
            self._event(tx, phase, detail)
            if keep_pending:
                self.db.execute("UPDATE pending SET kind='resume_pending' WHERE tx=?", (tx,))
                if trial:
                    self._put_trial(tx, **(trial | {"state": "RECOVERY_REQUIRED", "receipt": None}))
            else:
                if trial:
                    self._put_trial(tx, **trial)
                self._clear(tx)
        if not keep_pending:
            self._owned_tx = None

    def clear_pending(self, tx, **trial):
        """Publish the receipt and remove the fence in one term-checked transaction."""
        with self.atomic(tx):
            if self.db.execute("SELECT kind FROM pending WHERE tx=?", (tx,)).fetchone() != ("resume_pending",):
                raise FencedError("not awaiting resume")
            if trial:
                self._put_trial(tx, **trial)
            self._clear(tx)
        self._owned_tx = None

    def confirm_restart(self, tx, inspection_tx, rows, version, epoch, witness):
        with self.atomic(tx, restart=True):
            self._save(rows, head=version, epoch=epoch)
            if self.record(tx):
                self._put_trial(tx, state="RESTARTED", recovered_head=version)
            self._event(
                inspection_tx,
                "restart_confirmed",
                dict(
                    witness=witness,
                    prior_head=self.head,
                    recovered_head=version,
                    reset_to_base=version != self.head,
                ),
            )
            self._clear(tx)
        self._owned_tx = None
        self.head, self.epoch = version, epoch

    def open_trial(self, tx, receipt):
        with self.atomic(tx):
            self._put_trial(tx, state="VERIFIED_TRIAL", stage_receipt=receipt)
            self._event(tx, "trial_open")


def set_controller_meta(controller, key, value):
    """Also support older controller facades with only the pre-ledger API."""
    if hasattr(controller, "ledger"):
        controller.ledger.set_meta(key, value)
    else:
        with controller.db:
            controller._set(key, value)
