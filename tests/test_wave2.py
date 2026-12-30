"""Wave 2 CPU fault injection against the real transaction and worker state machines."""

import asyncio
from dataclasses import replace
import hashlib
import os
from contextlib import nullcontext
from types import SimpleNamespace as NS
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import test_v2 as fixtures, test_wave1 as wave1, test_native as native
else:
    import test_v2 as fixtures
    import test_wave1 as wave1
    import test_native as native

from vllm_ascend_hotswap.adapters.artifact_store import ArtifactStore
from vllm_ascend_hotswap.adapters.compiler import ScopedVllmBackendObserver, _analyze_fx_graph
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.adapters.fingerprint import region
from vllm_ascend_hotswap.adapters.native_build import publish
from vllm_ascend_hotswap.adapters.shadow_compiler import ShadowJobs, compile_shadow, preflight
from vllm_ascend_hotswap.adapters.shadow_worker import needs_context
from vllm_ascend_hotswap.core import (
    HotSwapTransactionController,
    ConsistencyError,
    RecoveryRequired,
    ModulePatch,
    NativeArtifactRef,
)
from vllm_ascend_hotswap.core.types import CompiledOpBypassError, CompilerWitness, FencedError, digest
from vllm_ascend_hotswap.core.witness import valid_aot


class Trials(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.f = f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.tx, self.intent = f.tx, f.intent

    async def stage(self, **kw):
        return (await self.tx.stage(self.intent, **kw))["tx_id"]

    async def test_open(self):
        t = await self.stage()
        self.assertEqual(self.tx.status(), dict(head="Base", pending=True))
        self.assertEqual(self.tx.epoch, 0)
        self.assertNotEqual(self.tx.status(t)["serving_version"], "Base")
        self.assertFalse(self.tx.recovery_required or self.tx.lock.locked() or self.f.w.fence.paused)
        self.assertIsNone(self.f.w.verify_stack)
        self.assertEqual(self.f.w.fence.trial, t)
        await self.tx.abort(t)
        self.f.clean()

    async def test_commit(self):
        t = await self.stage()
        version = self.f.w.logical.version
        r = await self.tx.commit(t, evidence_ref="gate")
        self.assertEqual((r["committed_version"], self.tx.epoch), (version, 1))
        self.assertEqual(r, await self.tx.commit(t, evidence_ref="gate"))
        self.assertEqual(self.f.link.ops.count("commit"), 1)
        with self.assertRaises(ConsistencyError):
            await self.tx.commit(t, evidence_ref="different")
        with self.assertRaises(ConsistencyError):
            await self.tx.abort(t)
        await self.tx.rollback()
        self.f.clean()

    async def test_abort(self):
        t = await self.stage()
        r = await self.tx.abort(t)
        self.assertEqual(r, await self.tx.abort(t))
        self.assertEqual(self.f.link.ops.count("abort"), 1)
        self.assertEqual(self.tx.epoch, 0)
        self.assertTrue(r["restored"]["restore_accuracy_passed"])
        self.assertIs(self.f.runner.cudagraph_manager, self.f.boot)

    async def test_stage_idempotence(self):
        await self.stage(tx_id="a")
        self.assertEqual(await self.stage(tx_id="a"), "a")
        with self.assertRaises(ConsistencyError):
            await self.tx.stage(replace(self.intent, slots={}), tx_id="a")
        self.assertEqual(self.f.link.ops.count("activate"), 1)

    async def test_finished_stage_not_replayed(self):
        for action in ("abort", "commit"):
            await self.stage(tx_id=action)
            if action == "abort":
                await self.tx.abort(action)
            else:
                await self.tx.commit(action, evidence_ref="accepted")
            with self.assertRaises(ConsistencyError):
                await self.stage(tx_id=action)

    async def test_trial_cleanliness(self):
        from vllm_ascend_hotswap.adapters.vllm_ascend import HybridRsiVllmExtension

        t = await self.stage()
        ext = HybridRsiVllmExtension()
        ext._hybridrsi = self.f.w
        self.assertTrue(ext.check_cleanliness()["clean"])
        with self.assertRaises(RecoveryRequired):
            self.f.w.assert_post_tx_clean()
        await self.tx.observe_start(t)
        self.assertFalse(ext.check_cleanliness()["clean"])
        await self.tx.observe_stop(t)
        self.assertTrue(ext.check_cleanliness()["clean"])
        await self.tx.abort(t)
        self.assertTrue(ext.check_cleanliness()["clean"])

    async def test_prepare_failure_unlocks_after_cancel_failure(self):
        await self.tx.bootstrap()

        async def fail(action, request):
            self.assertTrue(self.tx.lock.locked())
            raise ConnectionError(action)

        with patch.object(self.f.link, "background", fail):
            with self.assertRaises(ConnectionError):
                await self.tx.prepare_next(self.intent)
        self.assertIsNone(self.tx.next_key)
        self.assertFalse(self.tx.lock.locked())

    async def test_commit_reaps_running_compiler(self):
        t = await self.stage()
        entered = threading.Event()

        def blocked(spec, cancel, *args):
            entered.set()
            self.assertTrue(cancel.wait(2))
            raise InterruptedError

        jobs = self.f.w.jobs = ShadowJobs(compiler=blocked)
        self.addCleanup(jobs.close)
        jobs.submit(SPEC)
        self.tx.next_key = "running"
        self.assertTrue(entered.wait(2))
        await self.tx.commit(t, evidence_ref="gate")
        self.assertFalse(jobs.thread.is_alive())
        self.assertIsNone(self.tx.next_key)
        self.assertEqual(jobs.status()["state"], "CANCELLED")

    async def test_snapshot_trial_without_load_counter(self):
        wave1.Transactions.compiled(self)
        del self.counter.num_aot_artifacts_loaded
        self.f.torch.compiler = NS(load_compiled_function=Mock())
        await self.tx.prewarm(self.intent)
        t = await self.stage()
        self.assertTrue(self.worker.snapshot_restore)
        self.assertIsNone(self.worker.hook._loader_guard)
        self.f.torch._dynamo.utils.counters["stats"] = {"unique_graphs": 7}
        await self.tx.observe_start(t)
        await self.tx.observe_stop(t)
        await self.tx.commit(t, evidence_ref="gate")

    async def test_stage_race(self):
        outcomes = await asyncio.gather(self.stage(), self.stage(), return_exceptions=True)
        self.assertEqual(sum(isinstance(x, ConsistencyError) for x in outcomes), 1)

    async def test_wrong_id(self):
        t = await self.stage()
        for op in (self.tx.abort, self.tx.observe_start, self.tx.observe_stop):
            with self.assertRaises(ConsistencyError):
                await op("wrong")
        self.assertEqual(self.tx.pending, (t,))

    async def test_final_race(self):
        t = await self.stage()
        outcomes = await asyncio.gather(
            self.tx.commit(t, evidence_ref="r"), self.tx.abort(t), return_exceptions=True
        )
        self.assertEqual(sum(isinstance(x, ConsistencyError) for x in outcomes), 1)
        self.assertEqual(self.f.link.ops.count("commit") + self.f.link.ops.count("abort"), 1)

    async def test_expire(self):
        t = await self.stage(ttl_s=0.02)
        await asyncio.wait_for(self.tx.timer, 3)
        self.assertEqual(self.tx.status(t)["state"], "RESTORED")
        self.assertEqual(self.f.link.ops.count("abort"), 1)

    async def test_expire_failure(self):
        await self.stage(ttl_s=0.02)
        self.f.link.probe = lambda *a: ()
        await asyncio.wait_for(self.tx.timer, 3)
        self.assertTrue(self.tx.recovery_required)

    async def test_clock(self):
        for ttl in (0, -1, float("nan"), True, float("inf")):
            with self.assertRaises(ConsistencyError):
                await self.stage(ttl_s=ttl)
        self.assertFalse(self.tx.pending)

    async def test_observe_100(self):
        t = await self.stage()
        manager = self.f.runner.cudagraph_manager
        for _ in range(100):
            await self.tx.observe_start(t)
            manager.run_fullgraph(fixtures.DESC)
            row = (await self.tx.observe_stop(t))["ranks"][0]
            self.assertEqual(row["graph_replays"], 1)
            self.assertEqual(sum(row["bucket_replays"].values()), 1)
            self.assertEqual(row["infer_call_counts"], {})
            self.assertNotIn("run_fullgraph", vars(manager))
            self.assertNotIn("forward", vars(self.f.attn))
            self.assertIsNone(self.f.w.verify_stack)
        await self.tx.abort(t)

    async def test_observe_conflict(self):
        t = await self.stage()
        await self.tx.observe_start(t)
        with self.assertRaises(ConsistencyError):
            await self.tx.observe_start(t)
        with self.assertRaises(ConsistencyError):
            await self.tx.commit(t, evidence_ref="open")
        await self.tx.abort(t)
        self.f.clean()

    async def test_observe_exception(self):
        t = await self.stage()
        await self.tx.observe_start(t)
        with patch.object(self.f.w, "snapshot", side_effect=RuntimeError("lost")):
            with self.assertRaises(RecoveryRequired):
                await self.tx.observe_stop(t)
        self.assertIsNone(self.f.w.verify_stack)
        self.assertTrue(self.tx.recovery_required)

    async def test_cancel(self):
        t = await self.stage()
        with patch.object(self.f.link, "pause", side_effect=asyncio.CancelledError):
            with self.assertRaises(RecoveryRequired):
                await self.tx.abort(t)
        self.assertTrue(self.tx.recovery_required)

    async def test_graph_drift(self):
        t = await self.stage()
        self.f.runner.cudagraph_manager.graphs[fixtures.DESC] = fixtures.Graph()
        with self.assertRaises(RecoveryRequired):
            await self.tx.commit(t, evidence_ref="gate")
        self.assertNotIn("commit", self.f.link.ops)
        self.assertTrue(self.tx.recovery_required)

    async def test_plan_b_trial(self):
        wave1.Transactions.compiled(self)
        row = await self.tx.stage(replace(self.intent, recapture_clean_graph=True))
        self.assertTrue(row["witness"]["clean_graph_verified"])
        self.assertIsNone(self.f.w.verify_stack)
        t = row["tx_id"]
        await self.tx.observe_start(t)
        self.f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC)
        evidence = (await self.tx.observe_stop(t))["ranks"][0]
        self.assertEqual(evidence["graph_replays"], 1)
        self.assertFalse(evidence["symbol_bucket_markers"])
        await self.tx.commit(t, evidence_ref="cold")

    async def test_prepare_during_open(self):
        t = await self.stage()
        prior = vars(self.f.w.fence).copy()
        (job,) = await self.tx.prepare_next(self.intent)
        self.addCleanup(self.f.w.jobs.close)
        self.f.w.jobs.thread.join()
        (other,) = await self.tx.prepare_next(self.intent)
        self.assertEqual(job["job_id"], other["job_id"])
        self.assertEqual(vars(self.f.w.fence), prior)
        self.assertEqual(self.tx.pending, (t,))
        await self.tx.abort(t)
        t = await self.stage()
        self.assertIn("seal_shadow", self.f.link.ops)
        await self.tx.commit(t, evidence_ref="gate")

    async def test_overlap_barrier(self):
        t = await self.stage()
        await self.tx.observe_start(t)
        entered, release = threading.Event(), threading.Event()

        def blocked(source):
            entered.set()
            if not release.wait(3):
                raise TimeoutError
            raise ValueError("injected compiler failure")

        with patch("vllm_ascend_hotswap.adapters.shadow_compiler.compile_slot", blocked):
            await self.tx.prepare_next(self.intent)
            self.addCleanup(self.f.w.jobs.close)
            self.assertTrue(entered.wait(1))
            self.assertFalse(self.tx.lock.locked())
            self.f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC)
            self.assertTrue(self.f.w.jobs.thread.is_alive())
            release.set()
            self.f.w.jobs.thread.join()
            self.assertEqual(self.f.w.jobs.status()["state"], "FAILED")
            self.assertEqual((await self.tx.observe_stop(t))["ranks"][0]["graph_replays"], 1)
            await self.tx.commit(t, evidence_ref="unaffected")

    async def test_commit_invalidates(self):
        t = await self.stage()
        await self.tx.prepare_next(self.intent)
        self.addCleanup(self.f.w.jobs.close)
        await self.tx.commit(t, evidence_ref="gate")
        self.f.w.jobs.thread.join()
        self.assertEqual(self.f.w.jobs.status()["state"], "CANCELLED")
        with self.assertRaises(ConsistencyError):
            await self.tx.prepare_next(self.intent)

    async def test_cancel_next(self):
        t = await self.stage()
        await self.tx.prepare_next(self.intent)
        self.addCleanup(self.f.w.jobs.close)
        await self.tx.cancel_prepare()
        self.assertEqual(self.f.w.jobs.status()["state"], "CANCELLED")
        await self.tx.abort(t)

    async def test_config_race(self):
        await self.tx.prepare_next(self.intent)
        self.addCleanup(self.f.w.jobs.close)
        self.f.w.jobs.thread.join()
        self.f.cfg.compilation_config.backend = "changed"
        with self.assertRaises(ConsistencyError):
            await self.stage()
        self.assertNotIn("materialize", self.f.link.ops)

    async def test_old_term(self):
        t = await self.stage()
        with self.tx.db:
            self.tx._set("controller_term", 2)
        with self.assertRaises(FencedError):
            await self.tx.abort(t)

    async def test_shadow_aot_live(self):
        wave1.Transactions.compiled(self)
        f = self.f
        self.wrapper.forward = lambda: None
        self.wrapper.vllm_config = f.cfg
        unit = Mock()
        del self.counter.num_aot_artifacts_loaded
        nested = Mock(return_value=unit)
        f.torch._inductor = NS(aoti_load_package=nested)
        loader = Mock(return_value=unit)
        unit._artifacts.compiled_fn._fake_mode = None
        f.torch.compiler = NS(load_compiled_function=loader)
        f.w.caps = replace(f.w.caps, supports_online_shadow_prepare=True)
        f.stack.enter_context(
            patch.dict(os.environ, VAHS_SHADOW_FACTORY="trusted:factory", VAHS_CANN_VERSION="9.3")
        )
        f.stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "vllm.compilation.decorators": NS(
                        maybe_use_cudagraph_partition_wrapper=lambda cfg: nullcontext()
                    )
                },
            )
        )
        fx = dict(FX, binding_digest=digest([]), regions={"0": region("fx_ir", "0", "b" * 64)})
        fx.update(finalize_lowering=False, serialized_regions=fx["regions"].copy())
        f.cfg.engram_config={"cpu_offload":True,"dp_shared_memory":True}
        def compile_unit(spec,*args):
            self.assertEqual(spec["factory_config"]["engram_config"],f.cfg.engram_config)
            return [(b"authorized", fx)], "cpu"
        f.w.jobs = ShadowJobs(compiler=compile_unit)
        self.addCleanup(f.w.jobs.close)
        self.worker.hook.observe.regions = {"0": region("fx_ir", "0", "a" * 64)}
        await self.tx.prepare_next(self.intent)
        f.w.jobs.thread.join()

        def dummy(_):
            self.wrapper.aot_compiled_fn(self.wrapper)

        f.runner._dummy_run.side_effect = dummy
        row = await self.tx.stage(self.intent)
        witness = row["witness"]["ranks"][0]["compiler_witness"]
        self.assertEqual(witness["compiler_source"], "verified_shadow")
        self.assertEqual(witness["aot_artifacts_loaded_delta"], 1)
        self.assertEqual(witness["backend_compilations_delta"], 0)
        loader.assert_called_once()
        unit.disable_guard_check.assert_called_once_with()
        nested.assert_not_called()
        self.assertIsNone(self.worker.hook.authorized)
        self.assertIsNone(self.worker.hook._loader_guard)
        f.torch._dynamo.utils.counters["stats"] = {"unique_graphs": 4}
        await self.tx.observe_start(row["tx_id"])
        await self.tx.observe_stop(row["tx_id"])
        unit.assert_called_once_with(self.wrapper)
        self.assertIs(self.wrapper.aot_compiled_fn, unit)
        self.assertFalse(f.w.jobs.store.registry)
        await self.tx.commit(row["tx_id"], evidence_ref="gate")

    async def test_alias_at_seal(self):
        mod = ModuleType("trial_sampler")
        src = "def sample(x): return x"
        exec(src, vars(mod))
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "sampler.py", src, src + "+1"),)
        )
        with patch.dict(sys.modules, {mod.__name__: mod}):
            await self.tx.prepare_next(intent)
            self.addCleanup(self.f.w.jobs.close)
            self.f.w.jobs.thread.join()
            mod.alias = mod.sample
            with self.assertRaises(ConsistencyError):
                await self.tx.stage(intent)
            self.assertNotIn("materialize", self.f.link.ops)

    async def test_tp2_seal_reject(self):
        workers = []
        self.f.pc.tensor_parallel_size = 2
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1"):
            for rank in range(2):
                self.f.npu.current_device.return_value = rank
                self.f.runner = NS(
                    cudagraph_manager=fixtures.Manager(),
                    sampler=self.f.sampler,
                    get_model=lambda: self.f.model,
                    speculator=NS(),
                )
                worker = self.f.worker(rank=rank)
                worker.identity = replace(worker.identity, pid=rank + 1)
                workers.append(worker)
        link = fixtures.Adapter(workers)
        tx = HotSwapTransactionController(link)
        self.addCleanup(tx.close)
        await tx.prepare_next(self.intent)
        for w in workers:
            self.addCleanup(w.jobs.close)
            w.jobs.thread.join()
        with patch.object(workers[1].jobs, "seal", side_effect=ConsistencyError("rank1 seal")):
            with self.assertRaises(ConsistencyError):
                await tx.stage(self.intent)
        self.assertNotIn("materialize", link.ops)
        self.assertFalse(any(w.materializations or w._active_tx_id for w in workers))

    async def test_host_observation(self):
        self.f.w.native_sampler = self.f.runner.sampler = lambda n: n + 1
        self.f.sampler = self.f.runner.sampler
        probe = self.f.link.probe

        def sample(*args):
            self.f.runner.sampler(1)
            return probe(*args)

        self.f.link.probe = sample
        policy = "def build(deps): return lambda sampler, n: sampler(n) * 2"
        t = (await self.tx.stage(replace(self.intent, slots={"policy": policy})))["tx_id"]
        await self.tx.observe_start(t)
        self.assertEqual(self.f.runner.sampler(1), 4)
        row = (await self.tx.observe_stop(t))["ranks"][0]
        self.assertEqual(row["infer_call_counts"]["policy"], 1)
        count = self.f.w.stats.infer_call_counts["policy"]
        self.f.runner.sampler(1)
        self.assertEqual(count, self.f.w.stats.infer_call_counts["policy"])
        await self.tx.abort(t)
        self.f.clean()

    async def test_auto_apply(self):
        receipt = await self.tx.apply(self.intent)
        self.assertTrue(receipt.is_verified)
        self.assertNotIn("trial_open", self.f.link.ops)
        self.assertEqual(self.f.link.ops.count("commit"), 1)

    async def crash(self, when):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trial.db"
            tx = HotSwapTransactionController(self.f.link, path)
            rpc = self.f.link.rpc

            def fail(env, op, *args, **kw):
                if op == "commit" and when == "decision":
                    raise ConnectionError("before worker commit")
                rows = rpc(env, op, *args, **kw)
                if op == when:
                    raise ConnectionError("lost ACK")
                return rows

            with patch.object(self.f.link, "rpc", side_effect=fail):
                with self.assertRaises(RecoveryRequired):
                    r = await tx.stage(self.intent, tx_id="a")
                    await tx.commit(r["tx_id"], evidence_ref="gate")
            tx.close()
            new = HotSwapTransactionController(self.f.link, path)
            try:
                self.assertTrue(new.recovery_required)
                self.assertEqual(new.status("a")["state"], "RECOVERY_REQUIRED")
                if when in ("commit", "resume", "decision"):
                    self.assertEqual(new.status("a")["record"]["decision"], "commit")
                replacement = self.f.worker()
                replacement.identity = replace(replacement.identity, pid=123456, incarnation_epoch=1)
                self.f.link.workers = [replacement]
                await new.confirm_restart(probes=[dict(id="p", expected_digest=digest(((1,),)))])
                self.assertFalse(new.pending)
                self.assertEqual(new.head, "Base")
                self.assertEqual(replacement.fence.epoch, new.epoch)
            finally:
                new.close()

    async def test_crash_prepare(self):
        await self.crash("prepare")

    async def test_crash_activate(self):
        await self.crash("activate")

    async def test_crash_stage_release(self):
        await self.crash("trial_open")

    async def test_crash_decision(self):
        await self.crash("decision")

    async def test_crash_worker_commit(self):
        await self.crash("commit")

    async def test_crash_resume(self):
        await self.crash("resume")


FX = dict(
    nodes={"0": [["op"]]}, regions={"0": "graph"}, serialized_regions={"0": "graph"},
    matches={}, slots=[], slot_regions={},
)
SPEC = dict(identity={"clean_flag": False}, aot=True, clean_pair=False, w8a8=False)


class ShadowFinalization(unittest.TestCase):
    def setUp(self):
        fixture = wave1.Transactions()
        fixture.setUp()
        self.addCleanup(fixture.f.stack.close)
        self.addCleanup(fixture.tx.close)
        fixture.compiled()
        self.hook = fixture.worker.hook
        def cleanup_cache():
            if self.hook.build_cache is not None:
                self.hook.build_cache.owner.cleanup()

        self.addCleanup(cleanup_cache)
        self.wrapper = fixture.wrapper
        self.wrapper.forward = lambda: None
        self.wrapper.vllm_config = fixture.f.cfg
        self.counter = fixture.counter
        self.runner = fixture.f.runner
        self.lower = Mock(return_value=Mock(spec=lambda: None))
        lower = self.lower

        class Backend:
            def __call__(self, graph, inputs):
                return lower(graph, inputs)

        self.backend = Backend()
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "vllm.compilation.backends": NS(VllmBackend=Backend),
                    "vllm.compilation.decorators": NS(maybe_use_cudagraph_partition_wrapper=nullcontext),
                },
            )
        )
        self.graph = NS(graph=NS(nodes=[NS(op="call_function", target="add", args=(1,), kwargs={})]))
        trace = []
        fingerprint, matches = _analyze_fx_graph(self.graph, trace=trace)
        regions = {"0": region("fx_ir", "0", fingerprint)}
        payload = b"sealed"
        self.manifest = dict(
            expected_load_units=1,
            clean_flag=False,
            compilation_mode="3",
            artifact_sha256=hashlib.sha256(payload).hexdigest(),
            canonical_fx_digest=digest(regions),
            fx=dict(FX, nodes={"0": trace}, regions=regions, serialized_regions=regions.copy(), matches=matches),
        )
        self.sealed = self.manifest, payload
        self.unit = Mock()
        self.compiled = self.unit._artifacts.compiled_fn
        self.compiled._fake_mode = object()
        self.compiled.graph_module = self.graph
        self.compiled.finalize_loading.side_effect = self.finalize
        self.torch = fixture.f.torch
        self.torch.compiler = NS(load_compiled_function=Mock(return_value=self.unit))
        self.torch._inductor = NS(aoti_load_package=Mock())
        self.runner._dummy_run.side_effect = lambda n: self.wrapper.aot_compiled_fn(self.wrapper)

    def finalize(self, config):
        self.compiled.optimized_call = self.backend(self.compiled.graph_module, [])

    def load(self):
        return self.hook.invalidate_regions(["candidate"], [], sealed=self.sealed)

    def reject(self):
        with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
            self.load()
        self.assertIsNone(self.hook._loading_thread)
        self.assertFalse(hasattr(self.hook.observe._finalizing, "verify"))

    def test_missing_fake_mode_does_not_authorize_empty_lowering(self):
        del self.compiled._fake_mode
        self.compiled.finalize_loading.side_effect = None
        self.reject()

    def test_sealed_package_policy_ignores_private_fake_mode(self):
        self.manifest["finalize_lowering"] = False
        self.manifest["fx"]["finalize_lowering"] = False
        self.compiled.finalize_loading.side_effect = None
        result = self.load()
        self.addCleanup(self.hook.restore)
        self.assertEqual(result["shadow_finalize_calls"], 0)
        self.assertEqual(self.hook.assert_no_aot_bypass(), 1)

    def test_conflicting_sealed_policy_rejected(self):
        self.manifest["finalize_lowering"] = False
        self.manifest["fx"]["finalize_lowering"] = True
        self.reject()

    def test_mismatched_serialized_region_set_rejected_before_load(self):
        regions = self.manifest["fx"]["regions"]
        regions["1"] = dict(regions["0"], region_key="1")
        self.manifest["canonical_fx_digest"] = digest(regions)
        self.reject()
        self.torch.compiler.load_compiled_function.assert_not_called()

    def test_lowering_required_even_if_finalizer_silently_returns(self):
        self.compiled.finalize_loading.side_effect = None
        self.reject()
        self.assertEqual(self.hook.observe.shadow_finalize_calls, 0)

    def test_package_guard_without_primary_loader(self):
        del self.torch.compiler.load_compiled_function
        package = self.torch._inductor.aoti_load_package
        with HookStack() as stack:
            self.hook.guard_loaders(stack)
            with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
                self.torch._inductor.aoti_load_package()
            self.assertEqual(self.hook._loader_guard, [1])
        package.assert_not_called()
        self.assertIs(self.torch._inductor.aoti_load_package, package)

    def test_nested_shadow_load_denied(self):
        def nested(cfg):
            self.torch.compiler.load_compiled_function(None)
        self.compiled.finalize_loading.side_effect = nested
        self.reject()
        self.torch.compiler.load_compiled_function.assert_called_once()

    def test_nested_package_load_denied_even_when_error_is_swallowed(self):
        def nested(cfg):
            with self.assertRaises(CompiledOpBypassError):
                self.torch._inductor.aoti_load_package()
            self.finalize(cfg)
        self.compiled.finalize_loading.side_effect = nested
        self.reject()
        self.torch._inductor.aoti_load_package.assert_not_called()

    def test_verified_lowering_preserves_sealed_evidence(self):
        result = self.load()
        self.addCleanup(self.hook.restore)
        self.lower.assert_called_once_with(self.graph, [])
        self.assertIs(self.compiled.optimized_call, self.lower.return_value)
        self.assertEqual(self.hook.assert_no_aot_bypass(), 1)
        self.assertEqual(result["verified_shadow_aot_loaded_delta"], 1)
        self.assertEqual(self.hook.observe.live_calls, 0)
        self.assertEqual(self.hook.observe.shadow_finalize_calls, 1)
        self.assertEqual(result["shadow_finalize_calls"], 1)
        self.assertEqual(self.hook.observe.regions, self.manifest["fx"]["regions"])
        ok, witness = self.hook.verify_recompiled({"0": region("fx_ir", "0", "a" * 64)})
        self.assertTrue(ok)
        self.assertEqual(witness.verified_shadow_aot_loaded_delta, 1)
        self.assertEqual(witness.backend_compilations_delta, 0)
        self.assertEqual(witness.unattributed_aot_loaded_delta, 0)
        self.assertIs(self.wrapper.aot_compiled_fn, self.unit)
        # The same graph is unauthorized after the finalization scope.
        self.backend(self.graph, [])
        with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
            self.hook.assert_no_aot_bypass()

    def shadow_lowering(self, *, in_place):
        observer = ScopedVllmBackendObserver(None)
        fx = self.manifest["fx"]

        def lower(graph, inputs):
            if not in_place:
                graph = NS(graph=NS(nodes=[NS(op="call_function", kwargs={})]))
            node = graph.graph.nodes[0]
            node.target, node.args = "aten.sym_size.int", (0,)
            return NS(graph_module=graph)

        with HookStack() as stack:
            observer.attach(stack)
            self.lower.side_effect = lower
            result = self.backend(self.graph, [])
        self.lower.reset_mock(side_effect=True)
        post, _ = _analyze_fx_graph(result.graph_module)
        self.assertEqual(observer.regions, fx["regions"])
        self.assertEqual(observer.nodes, fx["nodes"])
        self.assertEqual(observer.serialized_regions, {"0": region("fx_ir", "0", post)})
        self.assertNotEqual(observer.serialized_regions, observer.regions)
        fx["serialized_regions"] = observer.serialized_regions
        self.compiled.graph_module = result.graph_module

    def test_in_place_lowering_verifies_serialized_graph_and_restores_observer(self):
        self.shadow_lowering(in_place=True)
        observer = self.hook.observe
        prior = {"0": region("fx_ir", "0", "a" * 64)}
        observer.serialized_regions = prior.copy()
        self.load()
        try:
            self.assertEqual(self.hook.assert_no_aot_bypass(), 1)
            self.assertEqual(observer.live_calls, 0)
            self.assertEqual(observer.regions, self.manifest["fx"]["regions"])
            self.assertEqual(observer.serialized_regions, self.manifest["fx"]["serialized_regions"])
            self.lower.assert_called_once_with(self.compiled.graph_module, [])
        finally:
            self.hook.restore()
        self.assertEqual(observer.serialized_regions, prior)

    def test_replacement_graph_rejects_even_the_original_pre_lowering_ir(self):
        self.shadow_lowering(in_place=False)
        self.compiled.graph_module = self.graph
        self.reject()
        self.lower.assert_not_called()

    def test_tampered_serialized_graph_rejected_before_lowering(self):
        self.shadow_lowering(in_place=True)
        self.compiled.graph_module.graph.nodes[0].args = (1,)
        self.reject()
        self.lower.assert_not_called()

    def test_tampered_graph_never_reaches_backend(self):
        self.graph.graph.nodes[0].args = (2,)
        self.reject()
        self.lower.assert_not_called()

    def test_incomplete_lowering_rejected(self):
        regions = self.manifest["fx"]["regions"]
        regions["1"] = dict(regions["0"], region_key="1")
        self.manifest["canonical_fx_digest"] = digest(regions)
        self.manifest["fx"]["serialized_regions"] = regions.copy()
        self.reject()

    def test_extra_lowering_rejected(self):
        self.compiled.finalize_loading.side_effect = lambda cfg: (self.finalize(cfg), self.finalize(cfg))
        self.reject()
        self.lower.assert_called_once()

    def test_dummy_run_is_not_authorized(self):
        def dummy(n):
            self.wrapper.aot_compiled_fn(self.wrapper)
            self.backend(self.graph, [])

        self.runner._dummy_run.side_effect = dummy
        self.reject()
        self.assertEqual(self.hook.observe.live_calls, 1)

    def test_other_thread_is_not_authorized(self):
        from concurrent.futures import ThreadPoolExecutor

        def finalize(cfg):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(self.finalize, cfg).result()

        self.compiled.finalize_loading.side_effect = finalize
        self.reject()
        self.assertEqual(self.hook.observe.live_calls, 1)

    def test_finalizer_cannot_change_load_or_dynamo_counters_or_wrapper_policy(self):
        for change in (
            lambda: self.hook.counters.update(stats={"unique_graphs": 1}),
            lambda: setattr(self.counter, "num_aot_artifacts_loaded", 1),
            lambda: setattr(self.wrapper, "_allow_aot_compile", True),
            lambda: setattr(self.wrapper, "was_aot_compile_fn_loaded_from_disk", True),
            lambda: setattr(self.wrapper, "aot_compiled_fn", self.unit),
        ):

            def finalize(cfg):
                self.finalize(cfg)
                change()

            self.compiled.finalize_loading.side_effect = finalize
            self.reject()


class Builds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.count = 0

    def build(self, path, *, tag="test", corrupt=False, partial=False):
        self.count += 1
        data = native.image(tag=tag)
        sha = hashlib.sha256(data).hexdigest()
        dest = path / sha / f"ext_{sha[:16]}.so"
        dest.parent.mkdir()
        dest.write_bytes(data[:32] if partial else data + b"x" if corrupt else data)
        dest.chmod(0o444)
        ref = NativeArtifactRef("name", str(dest), sha, "test", "a:b")
        (path / "manifest.json").write_text(json.dumps([vars(ref)]))

    def test_dedupe(self):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=4) as pool:
            refs = list(pool.map(lambda _: publish(self.root, "build", "test", self.build), range(20)))
        self.assertEqual(self.count, 1)
        self.assertEqual(len(list(self.root.glob("*/*.so"))), 1)
        self.assertTrue(all(x == refs[0] for x in refs))

    def rejected(self, **kw):
        with self.assertRaises((ConsistencyError, ValueError, InterruptedError)):
            publish(self.root, "key", "test", lambda p: self.build(p, **kw))
        self.assertFalse(list(self.root.glob("*/*.so")))

    def test_cpu_subprocess_timeout(self):
        from vllm_ascend_hotswap.adapters.native_build import build_next

        script = self.root / "compiler.sh"
        script.write_text("""touch "$VAHS_BUILD_SCRATCH/incomplete"
sleep 60
""")
        with self.assertRaises(TimeoutError):
            asyncio.run(build_next(script, self.root / "out", timeout=0.1))
        self.assertFalse(list((self.root / "out").iterdir()))

    def test_partial(self):
        self.rejected(partial=True)

    def test_digest(self):
        self.rejected(corrupt=True)

    def test_abi(self):
        self.rejected(tag="wrong")

    def test_interrupt(self):
        self.build = Mock(side_effect=InterruptedError)
        self.rejected()


class Pipeline(unittest.TestCase):
    def test_interleave_100(self):
        entered = threading.Event()
        release = threading.Event()

        def compile_one(spec, cancel, *a):
            entered.set()
            if not release.wait(2) or spec["iteration"] % 3 == 1:
                raise RuntimeError("compiler")
            return [(b"artifact", FX)], "cpu"

        jobs = ShadowJobs(compiler=compile_one)
        self.addCleanup(jobs.close)
        for i in range(100):
            entered.clear()
            release.clear()
            job = jobs.submit(dict(SPEC, iteration=i))
            self.assertTrue(entered.wait(2))
            self.assertEqual(job["state"], "RUNNING")
            self.assertEqual(job["job_id"], jobs.submit(dict(SPEC, iteration=i))["job_id"])
            if i % 3 == 2:
                jobs.cancelled.set()
            release.set()
            jobs.thread.join(3)
            self.assertFalse(jobs.thread.is_alive())
            self.assertEqual(jobs.status()["state"], ("READY", "FAILED", "CANCELLED")[i % 3])
            jobs.cancel()
            self.assertFalse(list(jobs.store.root.iterdir()))

    def route(self, statuses, expected, device=2):
        calls = []

        def run(spec, path, dev, *a):
            calls.append(dev)
            (path / "unit.aot").write_bytes(b"compiler")
            (path / "fx.json").write_text(json.dumps(FX))
            return statuses.pop(0)

        try:
            return compile_shadow(SPEC, threading.Event(), 1, device, run)
        finally:
            self.assertEqual(calls, expected)

    def test_spawn_kill_and_reap(self):
        from vllm_ascend_hotswap.adapters.shadow_compiler import spawn

        cancel = threading.Event()
        cancel.set()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(os, "posix_spawn", wraps=os.posix_spawn) as launched,
        ):
            with self.assertRaises(TimeoutError):
                spawn(SPEC, Path(tmp), None, cancel, 0)
            launched.assert_called_once()
            self.assertEqual(launched.call_args.args[2]["ASCEND_RT_VISIBLE_DEVICES"], "")
            self.assertEqual(launched.call_args.args[2]["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")

    def test_cpu(self):
        self.assertEqual(self.route([0], [None])[1], "cpu")

    def test_context(self):
        self.assertTrue(needs_context(RuntimeError("npugraph_ex requires a device context")))
        self.assertEqual(self.route([42, 0], [None, 2])[1], "device")

    def test_one_fallback_for_marked_and_clean(self):
        calls = []

        def run(spec, path, dev, *args):
            calls.append(dev)
            if dev is None:
                return 42
            for prefix in ("", "clean-"):
                (path / (prefix + "unit.aot")).write_bytes((prefix + "compiled").encode())
                (path / (prefix + "fx.json")).write_text(json.dumps(dict(FX, peak_reserved_bytes=1024)))
            return 0

        spec = dict(SPEC, clean_pair=True)

        def compiler(*args):
            return compile_shadow(*args, run=run)

        jobs = ShadowJobs(2, compiler)
        self.addCleanup(jobs.close)
        jobs.submit(spec)
        jobs.thread.join()
        self.assertEqual(calls, [None, 2])
        self.assertEqual(jobs.status()["peak_reserved_bytes"],1024)
        self.assertEqual(jobs.status()["fallback_count"],1)
        marked, clean = jobs.seal(spec)
        self.assertEqual((marked[1], clean[1]), (b"compiled", b"clean-compiled"))
        self.assertFalse(marked[0]["clean_flag"])
        self.assertTrue(clean[0]["clean_flag"])

    def test_no_lease(self):
        with self.assertRaises(ConsistencyError):
            self.route([42], [None], None)

    def test_no_retry(self):
        for exc in (
            SyntaxError("CANN requires device context"),
            RuntimeError("compiler error"),
            RuntimeError("fusion lost"),
        ):
            self.assertFalse(needs_context(exc))
        with self.assertRaises(ConsistencyError):
            self.route([1], [None])

    def test_fallback_failure(self):
        with self.assertRaises(ConsistencyError):
            self.route([42, 42], [None, 2])

    def test_exit(self):
        with self.assertRaises(ConsistencyError):
            self.route([-9], [None])

    def test_timeout(self):
        jobs = ShadowJobs(compiler=lambda *args: ([(b"a", FX)], "cpu"), timeout=0)
        self.addCleanup(jobs.close)
        jobs.submit(SPEC)
        jobs.thread.join()
        self.assertEqual(jobs.status()["state"], "FAILED")
        self.assertFalse(jobs.store.registry)

    def test_shadow_bindings(self):
        from vllm_ascend_hotswap.adapters.shadow_worker import bind_candidate
        from vllm_ascend_hotswap.adapters.hooks import HookStack

        mod = ModuleType("shadow_fixture")
        original = "def operation(x): return x+1"
        exec(original, vars(mod))
        spec = dict(
            identity=dict(clean_flag=True),
            intent=dict(
                native_artifacts=[],
                modules=[
                    vars(ModulePatch(mod.__name__, "op.py", original, original.replace("+1", "+2")))
                ],
            ),
        )
        with patch.dict(sys.modules, {mod.__name__: mod}):
            with HookStack() as stack:
                checksum = bind_candidate(spec, NS(modules=lambda: ()), stack)
                self.assertEqual(mod.operation(2), 4)
                self.assertNotEqual(checksum, digest([]))
            self.assertEqual(mod.operation(2), 3)

    def test_existing_initializers_registration_and_alias(self):
        from vllm_ascend_hotswap.adapters.shadow_worker import bind_candidate
        from vllm_ascend_hotswap.adapters.hooks import HookStack

        f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        mod = ModuleType("existing_op")
        consumer = ModuleType("op_consumer")
        mod.init_logger = lambda name: name
        mod.direct_register_custom_op = Mock()
        src = (
            "logger = init_logger(__name__)\ndef sample(x): return x + 1\ndirect_register_custom_op('op')"
        )
        exec(src, vars(mod))
        edited = src.replace("+ 1", "+ 2")

        def candidate(source):
            return replace(
                f.intent, slots={}, modules=(ModulePatch(mod.__name__, "sampler.py", src, source),)
            )

        intent = candidate(edited)
        spec = dict(
            identity=dict(clean_flag=True),
            intent=dict(native_artifacts=[], modules=[vars(intent.modules[0])]),
        )
        with patch.dict(sys.modules, {mod.__name__: mod, consumer.__name__: consumer}):
            with HookStack() as stack:
                before = bind_candidate(spec, NS(modules=lambda: ()), stack)
            consumer.alias = mod.sample
            preflight(f.w, intent)
            with HookStack() as stack:
                after = bind_candidate(spec, NS(modules=lambda: ()), stack)
                self.assertEqual(consumer.alias(1), 3)
            self.assertEqual(before, after)
            self.assertIs(consumer.alias, mod.sample)
            mod.direct_register_custom_op.assert_called_once()
            for bad in (edited.replace("__name__", "'new'"), edited.replace("'op'", "'new'")):
                with self.assertRaises(ConsistencyError):
                    preflight(f.w, candidate(bad))

    def test_preflight(self):
        f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        mod = ModuleType("preflight_op")
        source = "def forward(x):return rms_norm(x)"
        exec(source, vars(mod))
        f.w.logical = replace(f.w.logical, model_ref="W8A8")
        compiler = Mock()
        with patch.dict(sys.modules, {mod.__name__: mod}):
            for change in (
                "def",
                source + "\nlaunch()",
                source.replace("rms_norm", "abs"),
                source.replace("forward", "unknown"),
                source.replace("(x):", "(x,y):"),
            ):
                intent = replace(
                    f.intent, slots={}, modules=(ModulePatch(mod.__name__, "ops.py", source, change),)
                )
                with self.assertRaises((SyntaxError, ConsistencyError)):
                    compiler(preflight(f.w, intent))
            with self.assertRaises(ConsistencyError):
                compiler(preflight(f.w, replace(f.intent, requested_tier=1)))
            compiler.assert_not_called()


class Artifacts(unittest.TestCase):
    def setUp(self):
        self.store = ArtifactStore()
        self.addCleanup(self.store.close)
        self.identity = dict(
            code_sha256="code",
            config_sha256="cfg",
            model_identity="model",
            arch="dav",
            CANN="9.3",
            rank_compatibility_key="rank0",
            clean_flag=True,
            term=1,
            epoch=2,
            parent_fingerprint="parent",
        )
        self.key = self.store.publish(self.identity, "j", b"unit", FX)
        self.path = self.store.root / self.key

    def test_match(self):
        m, unit = self.store.open(self.key, self.identity)
        self.assertTrue(m["finalize_lowering"])
        self.assertEqual(unit, b"unit")
        self.assertEqual(m["artifact_sha256"], hashlib.sha256(unit).hexdigest())

    def test_shadow_evidence_reconstructs_exact_sealed_identity(self):
        from tools.v2_950dt_verify.probes import probe

        manifest = json.loads((self.path / "manifest.json").read_text())
        identity = self.store.identity_from_manifest(manifest)
        self.assertEqual(identity, self.identity)
        self.assertEqual(self.store.open(self.key, identity), (manifest, b"unit"))
        jobs = NS(store=self.store, status=lambda: {"bundles": [self.key]})
        worker = NS(rank=0, model_runner=Mock(), _hybridrsi=NS(jobs=jobs))
        with patch.dict(sys.modules, {"torch": NS()}):
            evidence = probe(worker, "shadow_evidence")
        self.assertEqual(len(evidence[0]["rejected"]), 6)

    def test_publish_requires_complete_serialized_regions(self):
        with self.assertRaises(CompiledOpBypassError):
            self.store.publish(self.identity, "j", b"unit", dict(FX, regions={"0": "a", "1": "b"}))

    def test_open_rechecks_serialized_regions_even_for_registered_manifest(self):
        # Simulate a malformed artifact published by an older producer.
        malformed = dict(FX, regions={"0": "a", "1": "b"})
        with patch("vllm_ascend_hotswap.adapters.artifact_store.finalize_policy", return_value=True):
            key = self.store.publish(self.identity, "j", b"unit", malformed)
        with self.assertRaises(CompiledOpBypassError):
            self.store.open(key, self.identity)

    def test_wrong_inputs(self):
        for key in self.identity:
            with self.assertRaises(ConsistencyError):
                self.store.open(self.key, dict(self.identity, **{key: "changed"}))

    def test_unregistered(self):
        with self.assertRaises(ConsistencyError):
            self.store.open("boot", self.identity)

    def test_symlink(self):
        unit = self.path / "unit.aot"
        unit.unlink()
        unit.symlink_to(self.path / "manifest.json")
        with self.assertRaisesRegex(ConsistencyError, "AOT_TIER2_STALE_RELOAD"):
            self.store.open(self.key, self.identity)

    def test_missing_file(self):
        (self.path / "unit.aot").unlink()
        with self.assertRaisesRegex(ConsistencyError, "AOT_TIER2_STALE_RELOAD"):
            self.store.open(self.key, self.identity)

    def test_extra(self):
        (self.path / "extra.pkl").touch()
        with self.assertRaises(ConsistencyError):
            self.store.open(self.key, self.identity)

    def test_swap(self):
        _, pinned = self.store.open(self.key, self.identity)
        unit = self.path / "unit.aot"
        unit.unlink()
        unit.write_bytes(b"boot")
        unit.chmod(0o444)
        with self.assertRaises(ConsistencyError):
            self.store.open(self.key, self.identity)
        self.assertEqual(pinned, b"unit")

    def test_manifest(self):
        file = self.path / "manifest.json"
        file.chmod(0o644)
        file.write_bytes(b"{}")
        file.chmod(0o444)
        with self.assertRaises(ConsistencyError):
            self.store.open(self.key, self.identity)

    def test_accounting(self):
        witness = CompilerWitness(
            "3",
            "3",
            True,
            1,
            "a",
            "b",
            compiler_source="verified_shadow",
            verified_shadow_aot_loaded_delta=1,
            aot_artifacts_loaded_delta=1,
            expected_shadow_units=1,
            shadow_artifact_sha256="a" * 64,
            before_domain="fx_ir",
            region_domain="fx_ir",
        )
        self.assertTrue(valid_aot(witness))
        for change in (
            dict(boot_aot_loaded_delta=1),
            dict(unattributed_aot_loaded_delta=1),
            dict(aot_artifacts_loaded_delta=2),
            dict(expected_shadow_units=2),
            dict(backend_compilations_delta=1),
            dict(compiler_source="snapshot_restore"),
            dict(compiler_source="fresh_compile"),
        ):
            self.assertFalse(valid_aot(replace(witness, **change)))
