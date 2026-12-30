"""CPU regression tests for the durable coordinator boundary."""

import ast
import asyncio
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

if __package__:
    from . import test_v2 as fixtures
else:
    import test_v2 as fixtures

from vllm_ascend_hotswap.core import (
    ConsistencyError,
    EngineAdapter,
    EngineHotSwapAdapter,
    FencedError,
    IdentityNotRefreshedError,
    RecoveryRequired,
    TrialAdapter,
)
from vllm_ascend_hotswap.core.ledger import TxLedger
from vllm_ascend_hotswap.core.protocol import AdapterCompat
from vllm_ascend_hotswap.core.recovery import RestorationMode as Mode, abort_mode, verify_restoration

ROOT = Path(__file__).resolve().parents[1]


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger.sqlite"

    def open_ledger(self):
        ledger = TxLedger(self.path)
        self.addCleanup(ledger.close)
        return ledger

    def test_legacy_ledger(self):
        # Frozen pre-refactor tables. Do not construct these through the code under test.
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE trials(tx TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE head(singleton INTEGER PRIMARY KEY CHECK(singleton=1), version TEXT NOT NULL, epoch INTEGER NOT NULL);
                CREATE TABLE pending(singleton INTEGER PRIMARY KEY CHECK(singleton=1), tx TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, started_ts REAL NOT NULL);
                INSERT INTO meta VALUES('controller_term','7');
                INSERT INTO head VALUES(1,'parent',11);
                INSERT INTO trials VALUES('T','{"state": "MATERIALIZED"}');
                INSERT INTO pending VALUES(1,'T','stage','child',1.5);
            """)
            schema = db.execute("SELECT name,sql FROM sqlite_master WHERE type='table'").fetchall()
        self.assertTrue(TxLedger.has_pending(self.path))
        ledger = self.open_ledger()
        self.assertEqual((ledger.head, ledger.epoch, ledger.term), ("parent", 11, 8))
        with self.assertRaises(FencedError):
            ledger.finish("T", "aborted", {})
        self.assertEqual(ledger.record("T"), {"state": "MATERIALIZED"})
        self.assertEqual(
            ledger.db.execute("SELECT * FROM pending").fetchone(), (1, "T", "stage", "child", 1.5)
        )
        for name, sql in schema:
            self.assertEqual(
                ledger.db.execute("SELECT sql FROM sqlite_master WHERE name=?", (name,)).fetchone(),
                (sql,),
            )
        self.assertEqual(ledger.db.execute("PRAGMA synchronous").fetchone(), (2,))
        self.assertEqual(ledger.db.execute("PRAGMA journal_mode").fetchone(), ("wal",))

    def test_term_and_tx_are_both_required(self):
        stale = self.open_ledger()
        stale.begin("same", "apply", "a", {})
        stale.finish("same", "aborted", {})
        owner = self.open_ledger()
        owner.begin("same", "stage", "b", {})
        for writer, tx in ((stale, "same"), (owner, "other")):
            with self.assertRaises(FencedError):
                writer.finish(tx, "aborted", {}, state="RESTORED")
            self.assertTrue(TxLedger.has_pending(self.path))
            self.assertEqual(owner.record("same")["state"], "PREPARING")
        owner.finish("same", "aborted", {}, state="RESTORED")
        self.assertFalse(TxLedger.has_pending(self.path))

    def test_core_imports(self):
        for path in (ROOT / "vllm_ascend_hotswap/core").glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    modules = [m.name for m in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    self.assertIn(module.split(".")[0], sys.stdlib_module_names, (path, node.lineno))
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                """
import sys, importlib, pathlib
sys.path.insert(0,sys.argv[1])
for source in pathlib.Path(sys.argv[1],"vllm_ascend_hotswap","core").glob("*.py"):
    importlib.import_module("vllm_ascend_hotswap.core."+source.stem)
external = {n.split('.')[0] for n in sys.modules} - sys.stdlib_module_names - {"__main__","vllm_ascend_hotswap"}
assert not external, external
assert "vllm_ascend_hotswap.adapters" not in sys.modules
""",
                str(ROOT),
            ],
            check=True,
        )


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.f = fixtures.Transactions()
        self.f.setUp()
        self.addCleanup(self.f.stack.close)
        self.addCleanup(self.f.tx.close)
        self.tx, self.link = self.f.tx, self.f.link

    async def test_modes_and_canary_requirements(self):
        await self.tx.stage(self.f.intent)
        t = self.tx.trial
        before = t.arm.ranks
        report = replace(t.arm, stage="restored", probes=(), restore_accuracy_passed=False)
        self.assertFalse(verify_restoration(before, report, Mode.UNTOUCHED))
        self.assertIn("probes", {m.field for m in verify_restoration(before, report, Mode.ABORT)})
        report = replace(report, probes=t.report.probes, restore_accuracy_passed=True)
        self.assertFalse(verify_restoration(before, report, Mode.ABORT))
        self.assertFalse(verify_restoration(before, report, Mode.TRIAL_ABORT))
        drift = replace(report, ranks=(replace(before[0], stream_state_unknown=True),))
        self.assertTrue(verify_restoration(before, drift, Mode.TRIAL_ABORT))
        self.assertFalse(verify_restoration(before, drift, Mode.ABORT))
        old = before[0].incarnation
        with self.assertRaises(IdentityNotRefreshedError):
            verify_restoration(before, report, Mode.RESTART, saved={0: old})
        prior = replace(
            old, worker_uuid="previous", pid=old.pid + 1, incarnation_epoch=old.incarnation_epoch - 1
        )
        self.assertFalse(verify_restoration(before, report, Mode.RESTART, saved={0: prior}))
        with self.assertRaises(RecoveryRequired):
            verify_restoration(
                before,
                report,
                Mode.RESTART,
                saved={0: replace(prior, incarnation_epoch=old.incarnation_epoch)},
            )
        self.assertTrue(
            verify_restoration(before, report, Mode.RESTART, saved={0: prior}, probes=({"id": "wrong"},))
        )
        result = await self.tx.abort(t.tx)
        self.assertEqual(result["restored"]["verdict"], "RESTORE_VERIFIED")
        self.assertTrue(result["restored"]["ok"])

    async def test_untouched_requires_complete_non_shadow_rejection(self):
        ctx = self.tx._start("candidate")
        ctx.votes = [
            SimpleNamespace(
                rank=rank,
                op="prepare",
                tx_id=ctx.tx,
                controller_term=self.tx.term,
                version=ctx.base,
                error="reject",
                server_untouched=True,
            )
            for rank in range(2)
        ]
        self.assertEqual(abort_mode(ctx, {0, 1}), Mode.UNTOUCHED)
        self.assertEqual(abort_mode(ctx, {0, 1, 2}), Mode.ABORT)
        self.assertEqual(abort_mode(replace(ctx, shadow=True), {0, 1}), Mode.ABORT)
        self.assertEqual(abort_mode(replace(ctx, materialized=True), {0, 1}), Mode.ABORT)
        ctx.votes[1].server_untouched = False
        self.assertEqual(abort_mode(ctx, {0, 1}), Mode.ABORT)

    async def test_shadow_discard_is_bounded(self):
        self.f.w.caps = replace(self.f.w.caps, supports_online_shadow_prepare=True)
        self.link.shadow_prepare = AsyncMock(side_effect=ConsistencyError("rejected"))
        cancelled = asyncio.Event()

        async def hang(tx_id):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.link.discard_shadow = hang
        self.tx.timeout = 0.1
        with self.assertRaises(RecoveryRequired) as error:
            await asyncio.wait_for(self.tx.apply(self.f.intent), 2)
        self.assertIsInstance(error.exception.__cause__, TimeoutError)
        self.assertTrue(cancelled.is_set())
        self.assertTrue(self.tx.pending)

    async def test_adapter_owns_expiry(self):
        self.assertIs(EngineAdapter, EngineHotSwapAdapter)
        self.assertIsInstance(self.link, TrialAdapter)
        self.link.gate = object()  # cannot be accessed by the controller
        self.link.run_serialized_expiry = AsyncMock(wraps=self.link.run_serialized_expiry)
        await self.tx.stage(self.f.intent, ttl_s=0.01)
        timer = self.tx.timer
        await asyncio.wait_for(timer, 2)
        self.link.run_serialized_expiry.assert_awaited_once()
        self.assertIsNone(self.tx.pending)

    async def test_legacy_gate_failure(self):
        gate = SimpleNamespace(serial=asyncio.Lock(), open=asyncio.Event(), failed=False)

        async def fail():
            self.assertTrue(gate.serial.locked())
            raise RecoveryRequired("lost ack")

        await AdapterCompat(SimpleNamespace(gate=gate)).expire(fail)
        self.assertTrue(gate.failed and gate.open.is_set())
