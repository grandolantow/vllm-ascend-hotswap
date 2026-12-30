"""Independent acceptance audit fault injection, without an accelerator."""

import asyncio
from dataclasses import replace
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.v2_950dt_verify import generalized_cases as cases
from vllm_ascend_hotswap.adapters import compiler, numeric, shadow_worker
from vllm_ascend_hotswap.adapters.serial import VllmAscendHotSwapAdapter
from vllm_ascend_hotswap.core import (
    ConsistencyError,
    HotSwapTransactionController,
    RecoveryRequired,
    SyncHotSwapController,
)
from vllm_ascend_hotswap.core.recovery import RestorationMode, verify_restoration
from vllm_ascend_hotswap.core.types import FencedError, Verdict, to_wire

if __package__:
    from . import test_v2 as fixtures
else:
    import test_v2 as fixtures


class Recovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.f = fixtures.Transactions()
        self.f.setUp()
        self.addCleanup(self.f.stack.close)
        self.addCleanup(self.f.tx.close)

    async def test_both_abort_modes_fail_closed(self):
        await self.f.tx.stage(self.f.intent)
        trial = self.f.tx.trial
        report = replace(
            trial.arm, stage="restored", probes=trial.report.probes, restore_accuracy_passed=True
        )
        before = trial.arm.ranks
        for mode in (RestorationMode.ABORT, RestorationMode.TRIAL_ABORT):
            self.assertFalse(verify_restoration(before, report, mode, numeric=True))
            for field, bad in (
                (
                    "recovery_coverage",
                    replace(report, probes=tuple(p for p in report.probes if not p.top20)),
                ),
                (
                    "stream_state_unknown",
                    replace(report, ranks=(replace(before[0], stream_state_unknown=True),)),
                ),
                (
                    "descriptor_graphs",
                    replace(report, ranks=(replace(before[0], descriptor_graphs={"bad": 1}),)),
                ),
                (
                    "compiler_witness",
                    replace(report, ranks=(replace(before[0], compiler_witness=object()),)),
                ),
                ("production_compatible", replace(report, production_compatible=False)),
                ("production_compatible", replace(report, rejection_reasons=("bad",))),
                ("verdict", replace(report, verdict=Verdict.REJECTED)),
            ):
                with self.subTest(mode=mode, field=field):
                    reasons = verify_restoration(before, bad, mode, numeric=True)
                    self.assertIn(field, {m.field for m in reasons})
        await self.f.tx.abort(trial.tx)

    async def test_apply_abort_without_numeric_is_fenced(self):
        self.f.w.fault = "activate"
        probe = self.f.link.probe
        self.f.link.probe = lambda *args: [p for p in probe(*args) if not p.top20]
        with self.assertRaisesRegex(RecoveryRequired, "restore coverage"):
            await self.f.tx.apply(self.f.intent)
        self.assertTrue(self.f.tx.pending)
        self.assertNotIn("resume", self.f.link.ops)

    def serial_adapter(self, drift=None):
        adapter = VllmAscendHotSwapAdapter(None, {0}, generate=lambda req: "ok")
        adapter.probe = self.f.link.probe
        adapter.workers = self.f.link.workers

        def collect(route, op, env, *args, **kwargs):
            rows = self.f.link.rpc(env, op, *args, **kwargs)
            if op == drift:
                rows = [replace(rows[0], pending_tx="unrelated")]
            return to_wire(rows)

        adapter._collect = collect
        return adapter

    def serial(self, drift=None, *, path=":memory:"):
        adapter = self.serial_adapter(drift)
        tx = HotSwapTransactionController(adapter, path)
        self.addCleanup(tx.close)
        return tx, adapter

    async def test_infer_between_stage_begin_and_pause_does_not_latch_fence(self):
        tx, adapter = self.serial()
        entered, proceed = asyncio.Event(), asyncio.Event()
        pause = adapter.pause

        async def hold_pause(env, **kwargs):
            entered.set()
            await proceed.wait()
            return await pause(env, **kwargs)

        with patch.object(adapter, "pause", hold_pause):
            task = asyncio.create_task(tx.stage(self.f.intent, tx_id="live-stage"))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                self.assertEqual(tx.pending, ("live-stage",))
                self.assertEqual(adapter.infer({}), "ok")
                self.assertFalse(tx.recovery_required)
                self.assertFalse(adapter.fenced)
            finally:
                proceed.set()
                receipt = await task

        self.assertEqual(receipt["state"], "VERIFIED_TRIAL")
        self.assertFalse(tx.recovery_required)
        self.assertIsNone(tx._in_flight_tx)
        self.assertEqual(adapter.infer({}), "ok")
        await tx.observe_start(receipt["tx_id"])
        self.assertEqual(adapter.infer({}), "ok")
        await tx.abort(receipt["tx_id"])

    async def test_failed_stage_after_begin_cannot_keep_live_ownership(self):
        tx, adapter = self.serial()
        begin = tx.ledger.begin

        def fail_after_begin(*args):
            begin(*args)
            raise sqlite3.OperationalError("interrupted after begin")

        with patch.object(tx.ledger, "begin", fail_after_begin), self.assertRaises(sqlite3.OperationalError):
            await tx.stage(self.f.intent)
        self.assertIsNone(tx._in_flight_tx)
        self.assertTrue(tx.pending)
        self.assertTrue(tx.recovery_required)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_takeover_during_owned_stage_still_fences_before_pause(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "takeover.db"
        tx, adapter = self.serial(path=path)
        begin = tx.ledger.begin

        def takeover(*args):
            begin(*args)
            self.assertFalse(tx.recovery_required)
            _, inherited = self.serial(path=path)
            for link in (adapter, inherited):
                with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
                    link.infer({})
                self.assertTrue(link.fenced)
            self.assertTrue(tx.recovery_required)

        with patch.object(tx.ledger, "begin", takeover), self.assertRaises(FencedError):
            await tx.stage(self.f.intent)
        self.assertIsNone(tx._in_flight_tx)
        self.assertTrue(tx.pending)

    async def test_infer_detects_takeover_before_any_trial_control(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "trial.db"
        tx, adapter = self.serial(path=path)
        await tx.stage(self.f.intent)
        self.assertEqual(adapter.infer({}), "ok")
        adapter.generate = Mock()
        self.serial(path=path)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})
        self.assertTrue(adapter.fenced)
        adapter.generate.assert_not_called()

    async def test_http_detects_steady_state_takeover_before_downstream(self):
        from vllm_ascend_hotswap.adapters.control import (
            Admission, AdmissionMiddleware, AsyncVllmAscendHotSwapAdapter,
        )

        path = Path(self.enterContext(TemporaryDirectory())) / "http.db"
        gate = Admission()
        adapter = AsyncVllmAscendHotSwapAdapter(NS(engine_core=Mock(), parallel_config=self.f.pc), gate)
        tx = HotSwapTransactionController(adapter, path)
        self.addCleanup(tx.close)
        downstream, send = AsyncMock(), AsyncMock()
        app = AdmissionMiddleware(downstream, gate)
        scope = {"type": "http", "path": "/v1/completions"}
        await app(scope, None, send)
        downstream.assert_awaited_once()
        downstream.reset_mock()
        self.serial(path=path)
        await app(scope, None, send)
        downstream.assert_not_awaited()
        self.assertEqual(send.await_args_list[0].args[0]["status"], 503)
        self.assertEqual(send.await_args_list[1].args[0]["body"], b"RECOVERY_REQUIRED")
        self.assertTrue(gate.failed)
        self.assertEqual(gate.active, 0)

    async def test_sync_infer_checks_term_on_ledger_thread(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "sync.db"
        adapter = self.serial_adapter()
        tx = SyncHotSwapController(adapter, path)
        self.addCleanup(tx.close)
        self.assertEqual(adapter.infer({}), "ok")
        self.serial(path=path)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})
        self.assertTrue(adapter.fenced)

    async def check_stale_trial(self, decision):
        path = Path(self.enterContext(TemporaryDirectory())) / "trial.db"
        tx, adapter = self.serial(path=path)
        trial = (await tx.stage(self.f.intent))["tx_id"]
        self.assertEqual(adapter.infer({}), "ok")
        replacement, fresh = self.serial(path=path)
        self.assertTrue(replacement.recovery_required)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            fresh.infer({})
        ops = self.f.link.ops.copy()
        with self.assertRaises(FencedError):
            if decision == "commit":
                await tx.commit(trial, evidence_ref="gate")
            else:
                await tx.abort(trial)
        self.assertEqual(self.f.link.ops, ops)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})
        self.assertTrue(tx.recovery_required)

    async def test_stale_trial_commit_fences_before_pause(self):
        await self.check_stale_trial("commit")

    async def test_stale_trial_abort_fences_before_pause(self):
        await self.check_stale_trial("abort")

    async def test_inherited_http_trial_and_stale_local_status_fence_admission(self):
        from vllm_ascend_hotswap.adapters.control import Admission, AsyncVllmAscendHotSwapAdapter

        path = Path(self.enterContext(TemporaryDirectory())) / "trial.db"
        tx, adapter = self.serial(path=path)
        await tx.stage(self.f.intent)
        gate = Admission()
        http = AsyncVllmAscendHotSwapAdapter(NS(engine_core=Mock(), parallel_config=self.f.pc), gate)
        replacement = HotSwapTransactionController(http, path)
        self.addCleanup(replacement.close)
        self.assertTrue(gate.failed)
        self.assertTrue(tx.recovery_required)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    def test_wake_preserves_transaction_pause_and_trial_release_preserves_fence(self):
        adapter = self.serial_adapter()
        adapter.paused = True
        with patch.object(adapter, "utility"), patch.object(adapter, "_sleep_transition"):
            adapter.sleep()
            adapter.wake_up()
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})
        adapter.fence_admission()
        adapter.release_trial_admission()
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_sync_inherits_lost_resume_fence_until_verified_restart(self):
        await self.check_lost_resume_restart(sleep=False)

    async def test_sleep_wake_cannot_clear_inherited_resume_fence(self):
        await self.check_lost_resume_restart(sleep=True)

    async def check_lost_resume_restart(self, *, sleep):
        path = Path(self.enterContext(TemporaryDirectory())) / "resume.db"
        tx, adapter = self.serial(path=path)
        resume = adapter.resume

        async def lose_ack(env):
            await resume(env)
            raise ConnectionError("lost ACK")

        with patch.object(adapter, "resume", lose_ack), self.assertRaisesRegex(RecoveryRequired, "lost ACK"):
            await tx.apply(self.f.intent)
        self.assertEqual(tx.db.execute("SELECT kind FROM pending").fetchone(), ("resume_pending",))
        tx.close()

        self.f.runner.cudagraph_manager = fixtures.Manager()
        worker = self.f.worker(incarnation_epoch=1)
        worker.identity = replace(worker.identity, pid=self.f.w.identity.pid + 1)
        self.f.w = worker
        self.f.link.workers = [worker]
        self.f.link.ops.clear()
        fresh = self.serial_adapter()
        replacement = SyncHotSwapController(fresh, path)
        self.addCleanup(replacement.close)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            fresh.infer({})
        self.assertFalse(self.f.link.ops)
        if sleep:
            with patch.object(fresh, "utility"), patch.object(fresh, "_sleep_transition"):
                fresh.sleep()
                self.assertTrue(fresh.sleeping)
                fresh.wake_up()
            self.assertFalse(fresh.sleeping)
            self.assertTrue(fresh.fenced)
            self.assertTrue(replacement.pending)
            with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
                fresh.infer({})
        self.assertTrue(replacement.recovery_required)
        replacement.confirm_restart(probes=({"id": "p"},))
        self.assertFalse(replacement.pending)
        self.assertEqual(fresh.infer({}), "ok")

    async def test_resume_keeps_durable_pending_until_ack(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "tx.db"
        tx, adapter = self.serial(path=path)
        resume = adapter.resume
        reader = sqlite3.connect(path)
        self.addCleanup(reader.close)
        seen = []

        async def check(env):
            await resume(env)
            seen.append(reader.execute("SELECT tx,kind FROM pending").fetchone())
            self.assertTrue(tx.recovery_required)
            self.assertIsNone(tx._in_flight_tx)
            with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
                adapter.infer({})

        with patch.object(adapter, "resume", check):
            trial = (await tx.stage(self.f.intent))["tx_id"]
            await tx.commit(trial, evidence_ref="ok")
        self.assertEqual(seen, [(trial, "resume_pending")])
        self.assertIsNone(reader.execute("SELECT tx FROM pending").fetchone())
        self.assertEqual(adapter.infer({}), "ok")

    async def test_term_change_during_resume_fences_infer(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "tx.db"
        tx, adapter = self.serial(path=path)
        resume = adapter.resume
        replacement = sqlite3.connect(path)
        self.addCleanup(replacement.close)

        async def takeover(env):
            await resume(env)
            with replacement:
                replacement.execute("UPDATE meta SET value=value+1 WHERE key='controller_term'")

        with patch.object(adapter, "resume", takeover), self.assertRaises(FencedError):
            await tx.apply(self.f.intent)
        self.assertTrue(tx.pending)
        self.assertEqual(replacement.execute("SELECT kind FROM pending").fetchone(), ("resume_pending",))
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_clear_failure_does_not_publish_trial_receipt_or_open_infer(self):
        tx, adapter = self.serial()
        trial = (await tx.stage(self.f.intent))["tx_id"]
        with (
            patch.object(tx.ledger, "clear_pending", side_effect=sqlite3.OperationalError("disk full")),
            self.assertRaisesRegex(RecoveryRequired, "disk full"),
        ):
            await tx.abort(trial)
        self.assertEqual(tx.pending, (trial,))
        self.assertEqual(tx.ledger.record(trial)["state"], "RECOVERY_REQUIRED")
        self.assertIsNone(tx.ledger.record(trial)["receipt"])
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_trial_open_receipt_drift_fences_infer(self):
        tx, adapter = self.serial("trial_open")
        with self.assertRaisesRegex(RecoveryRequired, "identity drift"):
            await tx.stage(self.f.intent)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_trial_sqlite_failure_fences_infer(self):
        tx, adapter = self.serial()

        def fail(*args):
            with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
                adapter.infer({})
            raise sqlite3.OperationalError("disk full")

        with (
            patch.object(tx.ledger, "open_trial", fail),
            self.assertRaisesRegex(RecoveryRequired, "disk full"),
        ):
            await tx.stage(self.f.intent)
        self.assertTrue(tx.recovery_required)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def check_finish_failure(self, action):
        tx, adapter = self.serial()
        if action in ("commit", "trial_abort"):
            trial = (await tx.stage(self.f.intent))["tx_id"]
            decision = tx.commit(trial, evidence_ref="gate") if action == "commit" else tx.abort(trial)
        else:
            if action == "abort":
                self.f.w.fault = "activate"
            decision = tx.apply(self.f.intent)

        def fail(*args, **kwargs):
            with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
                adapter.infer({})
            raise sqlite3.OperationalError("finish failed")

        with patch.object(tx.ledger, "finish", fail), self.assertRaisesRegex(RecoveryRequired, "finish failed"):
            await decision
        self.assertTrue(tx.pending)
        self.assertTrue(tx.recovery_required)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})

    async def test_trial_commit_finish_failure(self):
        await self.check_finish_failure("commit")

    async def test_trial_abort_finish_failure(self):
        await self.check_finish_failure("trial_abort")

    async def test_apply_abort_finish_failure(self):
        await self.check_finish_failure("abort")

    async def test_apply_commit_finish_failure(self):
        await self.check_finish_failure("apply")

    async def test_trial_admission_only_after_verified_transitions(self):
        tx, adapter = self.serial("trial_stop")
        tx_id = (await tx.stage(self.f.intent))["tx_id"]
        self.assertEqual(adapter.infer({}), "ok")
        await tx.observe_start(tx_id)
        self.assertEqual(adapter.infer({}), "ok")
        with self.assertRaisesRegex(RecoveryRequired, "identity drift"):
            await tx.observe_stop(tx_id)
        with self.assertRaisesRegex(RecoveryRequired, "admission fenced"):
            adapter.infer({})


class Validation(unittest.TestCase):
    def test_dropped_top20_entries_are_validated(self):
        row = {i: NS(rank=i, logprob=-float(i)) for i in range(1, 21)}
        for token, lp in ((-1, -22), (False, -21), (21, float("nan")), (21, float("-inf")), (21, 0.1)):
            with self.assertRaises(ConsistencyError):
                numeric.ranked([NS(logprobs=[{token: NS(rank=21, logprob=lp), **row}])])
        for token, lp in ((-3, -20), (20, float("nan")), (20, 1), (20, -0.5)):
            tail = dict(row)
            del tail[20]
            tail[token] = NS(rank=20, logprob=lp)
            with self.assertRaises(ConsistencyError):
                numeric.ranked([NS(logprobs=[{21: NS(rank=1, logprob=-1), **tail}])])
        duplicate = NS(items=lambda: [(1, NS(rank=21, logprob=-22)), *row.items()])
        with self.assertRaises(ConsistencyError):
            numeric.ranked([NS(logprobs=[duplicate])])

    def test_cpu_device_initialization_takes_priority_over_context_retry(self):
        err = RuntimeError("aclInit 107001 Invalid device ID")
        self.assertTrue(shadow_worker.needs_context(err))
        for effect in (None, err):
            with (
                patch.object(shadow_worker, "_npu_initialized", return_value=True),
                patch.object(shadow_worker, "_compile_unit", side_effect=effect),
                self.assertRaisesRegex(RuntimeError, "CPU shadow opened device") as caught,
            ):
                shadow_worker.compile_unit({}, False)
            self.assertFalse(shadow_worker.needs_context(caught.exception))

    def test_triton_layout_and_symbolic_batch(self):
        class FakeTensor:
            dtype = "float16"
            ndim = 2

            def __init__(self, shape, strides, device="npu:0"):
                self.shape, self.strides, self.device = shape, strides, device

            def stride(self):
                return self.strides

        def key(shape=(4, 8), strides=(8, 1), device="npu:0"):
            return compiler._triton_value(FakeTensor(shape, strides, device))

        self.assertEqual(len({key(), key((8, 8)), key(strides=(1, 4)), key(device="npu:1")}), 4)
        self.assertEqual(key((object(), 8), (object(), 1)), key((object(), 8), (object(), 1)))
        self.assertNotEqual(key(), key((object(), 8)))

    def test_rotary_needs_two_distinct_norms_per_consumer(self):
        def analyze(groups, *, second_branch=1, separate_splits=False):
            nodes = []
            for count in groups:
                consumer = NS(target="rotary", args=(), users=[])
                for index in range(count):
                    if index == 0 or separate_splits:
                        split = NS(target="split", args=(), users=[])
                        nodes.append(split)
                    branch = NS(target="getitem", args=(split, second_branch if index == 1 else index), users=[])
                    nodes.append(branch)
                    norm = NS(target="npu_rms_norm", args=(branch,), users=[])
                    item = NS(target="getitem", args=(norm, 0), users=[consumer])
                    norm.users = [item]
                    consumer.args += (item,)
                    nodes.extend((norm, item))
                nodes.append(consumer)
            counts = compiler._analyze_fx_graph(NS(graph=NS(nodes=nodes)))[1]
            counts.update(add_rmsnorm_quant_norms=1, fusible_add_rmsnorm_quant_edges=1)
            return counts

        valid = analyze([2])
        compiler.validate_w8a8_fusions(valid)
        for bad in (
            analyze([2], second_branch=0),
            analyze([2], second_branch=2),
            analyze([2], separate_splits=True),
        ):
            with self.assertRaises(ConsistencyError):
                compiler.validate_w8a8_fusions(bad)
        for groups in ([1], [1, 1], [3], [2, 1]):
            with self.assertRaises(ConsistencyError):
                compiler.validate_w8a8_fusions(analyze(groups))
        with self.assertRaisesRegex(ConsistencyError, "baseline"):
            compiler.validate_w8a8_fusions(valid, analyze([2, 2]))

    def test_w8a8_respects_negation_boundaries_and_explicit_precision(self):
        for path in ("not_w8a8", "/models/no_w8a8/model", "not-W8A8", "mW8A8", "W8A8x"):
            self.assertFalse(compiler.is_w8a8(NS(), path))
        for precision in ("fp8", "deepseek_v4_fp8", "W4A16", "BF16", "fp16", "no_w8a8"):
            cfg = NS(model_config=NS(quantization=precision, model="Qwen-W8A8"))
            self.assertFalse(compiler.is_w8a8(cfg, "Qwen-W8A8"))
        self.assertFalse(compiler.is_w8a8(NS(quant_config={"precision": "FP8"}), "Qwen-W8A8"))
        mixed = {"proj.weight": "W8A8_STATIC", "norm.weight": "BF16"}
        self.assertTrue(compiler.is_w8a8(NS(quant_config={"quant_description": mixed})))

    def test_w8a8_uses_quantizer_metadata(self):
        for provider in ("ascend", "modelslim"):
            model = NS(model="arbitrary/path", quantization=provider)
            self.assertFalse(compiler.is_w8a8(NS(model_config=model)))
            for precision in ("BF16", "W4A16", "W8A8_STATIC"):
                quant = NS(quant_description={"layer.weight": precision})
                cfg = NS(model_config=model, quant_config=quant)
                self.assertEqual(compiler.is_w8a8(cfg), precision == "W8A8_STATIC")
        self.assertTrue(compiler.is_w8a8(NS(quant_config={"quant_method": "w8a8"})))
        self.assertFalse(compiler.is_w8a8(NS(model_config=NS(quantization=None)), "Qwen3.8-27B"))
        self.assertFalse(compiler.is_w8a8(NS(model_config=NS(quantization="deepseek_v4_fp8"))))
        self.assertTrue(compiler.is_w8a8(NS(), "Qwen-W8A8"))


class NativeParity(unittest.IsolatedAsyncioTestCase):
    async def test_nonzero_native_delta_rejected_for_all_variants(self):
        session = NS(
            reference=Mock(return_value={"canaries": [], "logits": []}),
            base=[],
            original=[],
            rpc=Mock(),
            logits=Mock(),
            switch=AsyncMock(),
        )
        for name in ("v1_exact", "v2_causal_scale", "v3_retiled_exact"):
            ref = dict(name=name, path="x", sha256="a" * 64, abi_tag="abi", target_symbol="op")
            with (
                patch.object(cases, "read", return_value=[ref]),
                patch.object(cases, "atomic"),
                patch.object(cases.metrics, "difference", return_value=1e-9),
                self.assertRaisesRegex(RuntimeError, "native parity"),
            ):
                await cases.cases(session, 3, [])
