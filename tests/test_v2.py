"""End-to-end CPU transactions with real worker/controller and simulated graph execution."""

import ast
import asyncio
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from vllm_ascend_hotswap import (
    HotSwapTransactionController,
    PatchIntent,
    StateCompatibility,
    ModulePatch,
    ConsistencyError,
    RecoveryRequired,
    WitnessRejectedError,
)
from vllm_ascend_hotswap.core.binding import stage_module_patch, EscapedReferenceError, HotBinder
from vllm_ascend_hotswap.core.graph_bank import GraphBankKey, GraphBankPool
from vllm_ascend_hotswap.core.types import ProbeOutcome, digest
from vllm_ascend_hotswap.adapters.worker import SerialAdapter
from vllm_ascend_hotswap.adapters.vllm_ascend import VllmWorker, _sample_weights, _patch_vllm_envs
from vllm_ascend_hotswap.adapters.attach import assigned_devices, rank_identity
from vllm_ascend_hotswap.adapters.control import (
    Admission,
    AdmissionMiddleware,
    AsyncVllmAscendHotSwapAdapter,
)
from vllm_ascend_hotswap.adapters.runtime import preflight_l3_sleep_check
from vllm_ascend_hotswap.adapters.hooks import HookStack, assert_post_tx_clean
from vllm_ascend_hotswap.adapters.compiler import ScopedVllmBackendObserver
from vllm_ascend_hotswap.adapters import vllm_ascend as va

SLOT = """def build(deps):
    def f(x,marker):
        marker.add_(1)
        return x
    return f
"""
SAME = StateCompatibility.IDENTICAL
DESC = GraphBankKey("FULL", 1)


class Scalar:
    def __init__(self, *args, **kwargs):
        import ctypes

        self.width = args[0] if args else 1
        self.storage = ctypes.create_string_buffer(64)
        self.dtype = "torch.int64"
        self.value = 0

    def data_ptr(self):
        import ctypes

        return (ctypes.addressof(self.storage) + 31) // 32 * 32

    def element_size(self):
        return 8

    def is_contiguous(self):
        return True

    def numel(self):
        return self.width

    def add_(self, n):
        self.value += n

    def __getitem__(self, index):
        return self

    def item(self):
        return self.value


class Graph:
    def __init__(self, marker=None):
        self.marker = marker

    def reset(self):
        self.retired = True

    def replay(self):
        if self.marker:
            self.marker.add_(1)


class Manager:
    def __init__(self):
        self.pool = (0, 1)
        self.hidden_states = object()
        self.graphs = {DESC: Graph()}
        self._capture_descs = {"FULL": [DESC]}
        self.cudagraph_mode = NS(name="FULL_DECODE_ONLY")
        self.capture_sizes = [1]

    def run_fullgraph(self, desc):
        self.graphs[desc].replay()


class Platform:
    _global_graph_pool = (0, 1)

    def graph_pool_handle(self):
        return (0, id(object()), object())


class Attention:
    def forward(self):
        return NS(shape=(1, 32))


RESTORE_PROBES = ({"id": "p", "expected": [[1]]},)


class Adapter(SerialAdapter):
    fuse_witness = True

    def __init__(self, workers):
        self.workers = workers
        self._ranks = frozenset(range(len(workers)))
        self.ops = []
        self.fail_clean = False

    def rpc(self, env, op, *args, **kw):
        self.ops.append(op)
        return [w.command(env, op, *args, **kw) for w in self.workers]

    def probe(self, stage, probes):
        for w in self.workers:
            for _ in range(2):
                w.runner.cudagraph_manager.run_fullgraph(DESC)
        tokens = ((2 if self.fail_clean and stage == "active" and self.workers[0].clean else 1,),)
        rows = [ProbeOutcome("p", 1, tokens, digest(tokens), digest(tokens), True, 0)]
        plan = self.workers[0].plan
        if stage == "restored" or (plan and plan.recapture_decode_graph):
            # Fixed simulated cold reference for the numeric protocol.
            ids = ((1,) * 16,) * 16
            top = ((tuple((k, -float(k)) for k in range(1, 21)),) * 16,) * 16
            rows.append(
                ProbeOutcome(
                    "top20",
                    16,
                    ids,
                    digest(ids),
                    digest(ids),
                    True,
                    0,
                    top20=top,
                    expected_top20=top,
                    mean_kl=0,
                    p99_abs_logprob_diff=0,
                )
            )
        return rows


class Transactions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.boot = Manager()
        self.attn = Attention()
        self.sampler = object()
        self.model = NS(
            named_modules=lambda: [("model.0.self_attn", self.attn)],
            modules=lambda: [self.attn],
            named_parameters=lambda: [],
        )
        self.runner = NS(
            cudagraph_manager=self.boot,
            get_model=lambda: self.model,
            sampler=self.sampler,
            speculator=NS(),
        )
        self.pc = NS(
            tensor_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
            enable_expert_parallel=False,
        )
        self.cfg = NS(
            parallel_config=self.pc,
            model_config=NS(model="m", dtype="bf16", hf_config=NS(to_dict=lambda: {})),
            compilation_config=NS(mode=0),
            cache_config=NS(enable_prefix_caching=False),
        )
        self.backend = NS(_graph_params=NS(events={}))
        self.backend.get_graph_params = lambda: self.backend._graph_params
        self.backend.set_graph_params = lambda sizes: setattr(
            self.backend, "_graph_params", NS(events={}, sfa_params={9: object()})
        )
        self.npu = Mock()
        self.npu.current_device.return_value = 0
        self.npu.is_current_stream_capturing.return_value = True
        self.torch = NS(npu=self.npu, zeros=Mock(side_effect=Scalar), int64="long")
        self.stack.enter_context(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="2"))
        self.stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "vllm.platforms": NS(current_platform=Platform()),
                    "vllm.config": NS(set_current_vllm_config=lambda cfg: nullcontext()),
                    "vllm_ascend.compilation": NS(acl_graph=self.backend),
                },
            )
        )
        self.stack.enter_context(patch.object(Platform, "_global_graph_pool", (0, 1)))
        self.freeze = self.stack.enter_context(patch.object(va, "_freeze_boot_heap_once"))
        self.captures = []
        self.max_pools = 0
        self.stack.enter_context(patch.object(va, "_capture_model", self.capture))
        self.w = self.worker()
        self.link = Adapter([self.w])
        self.tx = HotSwapTransactionController(self.link, max_events_rows=3)
        self.addCleanup(self.tx.close)
        self.intent = PatchIntent("Base", slots={"attention@1": SLOT}, state_compatibility=SAME)

    def worker(self, *, rank=0, **kwargs):
        with (
            patch.object(Path, "read_text", return_value="(proc) " + "1 " * 24),
            patch.object(os, "readlink", return_value="ns"),
        ):
            return VllmWorker(NS(rank=rank, model_runner=self.runner, vllm_config=self.cfg), **kwargs)

    def capture(self, runner, torch, **kw):
        self.max_pools = max(self.max_pools, len(self.w.banks.pools) + 1)
        if self.w.clean:
            self.assertTrue(self.captures[0].retired)
        self.attn.forward()
        graph = Graph(self.w.bucket_markers.get(va.descriptor_key(DESC)))
        runner.cudagraph_manager.graphs[DESC] = graph
        self.captures.append(graph)
        return {}

    def clean(self):
        self.w.assert_post_tx_clean()
        self.assertNotIn("forward", vars(self.attn))
        self.assertNotIn("run_fullgraph", vars(self.runner.cudagraph_manager))
        self.assertIs(self.sampler, self.runner.sampler)

    async def test_stock_adoption_plan_a_rollback(self):
        await self.tx.inspect()
        self.freeze.assert_not_called()
        self.torch.zeros.assert_not_called()
        self.assertFalse(self.w.attached)
        self.clean()
        result = await self.tx.apply(self.intent)
        self.assertTrue(result.witness.ok)
        self.assertEqual(len(self.captures), 1)
        self.assertIs(self.runner.cudagraph_manager.graphs[DESC], self.captures[0])
        self.freeze.assert_called_once()
        self.clean()
        await self.tx.rollback()
        self.assertIs(self.runner.cudagraph_manager, self.boot)
        self.assertFalse(hasattr(self.boot.graphs[DESC], "retired"))
        self.assertTrue(self.captures[0].retired)
        self.assertEqual(len(self.w.banks.pools), 1)
        self.assertLessEqual(self.tx.db.execute("select count(*) from events").fetchone()[0], 3)
        self.clean()

    async def test_http_transport_wire_protocol_prefix_and_revert(self):
        import tempfile
        from vllm_ascend_hotswap.cli import attach_control

        self.cfg.cache_config.enable_prefix_caching = True
        extension = va.HybridRsiVllmExtension()
        extension.model_runner, extension.vllm_config, extension.rank = self.runner, self.cfg, 0
        self.torch.inference_mode = nullcontext
        calls = []

        async def call(method, *args):
            calls.append(method)
            if method == "orsi_drain_status":
                return [dict(ok=True, dp_rank=0, running=0, waiting=0, unfinished=0, batch_queue=0)]
            if method in ("orsi_flush_cache", "orsi_reclaim_host_memory"):
                return [dict(ok=True, dp_rank=0)]
            name, timeout, rpc_args, kwargs = args
            response = getattr(extension, name)(*rpc_args, **kwargs)
            if hasattr(extension, "_hybridrsi"):
                self.w = extension._hybridrsi
            return [[response]]

        async def generate(prompt, sampling, request_id):
            for _ in range(2):
                self.runner.cudagraph_manager.run_fullgraph(DESC)
            if sampling.logprobs:
                row = {k: NS(rank=k,logprob=-float(k)) for k in range(1,21)}
                yield NS(outputs=[NS(token_ids=[1]*16,logprobs=[row]*16)])
            else:
                yield NS(outputs=[NS(token_ids=[1, 2, 3])])

        client = NS(engine_core=NS(call_utility_all_async=call), generate=generate)
        app = NS(state=NS(engine_client=client), add_api_route=Mock(), add_middleware=Mock())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OPEN_RSI_V12_CMD_DIR=tmp, OPEN_RSI_CONTROL_TOKEN="local"),
            patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
            patch.object(Path, "read_text", return_value="(proc) " + "1 " * 24),
            patch.object(os, "readlink", return_value="ns"),
        ):
            attach_control(app)
            endpoint = app.add_api_route.call_args.args[1]
            probes = [dict(id="test", prompts=["q"], max_tokens=3, expected_digest=digest([[1, 2, 3]]))]

            probes.append(dict(id="numeric",prompts=["q"]*16,max_tokens=16,expected_digest=digest([[1]*16]*16),
                expected_top20=[[[(k,-float(k)) for k in range(1,21)]]*16]*16))

            async def payload():
                return dict(
                    action=action, intent=va.to_wire(self.intent), probes=probes, restore_probes=probes
                )

            request = NS(app=app, headers={"authorization": "Bearer local"}, json=payload)
            try:
                for action in ("tx_apply", "tx_rollback"):
                    result = await endpoint(request)
                    self.assertEqual(result["verdict"], "HOT_VERIFIED")
                    self.assertEqual(result["drain_receipt"][0]["unfinished"], 0)
                    self.clean()
                self.assertEqual(result["version"], "Base")
                self.assertEqual(calls.count("orsi_flush_cache"), 4)
                self.assertEqual(calls.count("orsi_reclaim_host_memory"), 2)
            finally:
                if hasattr(app.state, "vahs"):
                    app.state.vahs.close()

    async def test_prewarm_keeps_base_then_verifies_reuse(self):
        result = await self.tx.prewarm(self.intent)
        self.assertEqual(result.verdict.value, "PREWARMED")
        self.assertFalse(result.is_verified)
        self.assertIsNone(result.witness)
        self.assertIs(self.runner.cudagraph_manager, self.boot)
        self.assertEqual(len(self.captures), 1)
        self.clean()
        self.assertTrue((await self.tx.apply(self.intent)).witness.ok)
        self.assertIs(self.runner.cudagraph_manager.graphs[DESC], self.captures[0])
        self.assertEqual(len(self.captures), 1)
        await self.tx.rollback()
        self.clean()

    async def test_lost_pause_ack_preserves_fence_and_pending(self):
        pause = self.link.pause

        async def lose_ack(env):
            await pause(env)
            raise TimeoutError("lost pause ack")

        self.link.pause = lose_ack
        with self.assertRaises(RecoveryRequired):
            await self.tx.apply(self.intent)
        self.assertTrue(self.tx.pending)
        self.assertNotIn("resume", self.link.ops)
        self.assertTrue(self.w.fence.paused)
        self.freeze.assert_not_called()

    async def test_commit_rejects_graph_replacement(self):
        rpc = self.link.rpc

        def replace_graph(env, op, *args, **kwargs):
            if op == "commit":
                self.runner.cudagraph_manager.graphs[DESC] = Graph()
            return rpc(env, op, *args, **kwargs)

        self.link.rpc = replace_graph
        with self.assertRaises(RecoveryRequired):
            await self.tx.apply(self.intent)
        self.assertTrue(self.tx.pending)
        self.assertNotIn("resume", self.link.ops)

    async def test_policy_counter_stripped_on_commit_and_rollback(self):
        self.w.native_sampler = self.runner.sampler = self.sampler = lambda n: n + 1
        probe = self.link.probe

        def sample(*args):
            self.runner.sampler(1)
            return probe(*args)

        self.link.probe = sample
        policy = "def build(deps): return lambda sampler, n: sampler(n) * 2"
        await self.tx.apply(replace(self.intent, slots={"policy": policy}))
        count = self.w.stats.infer_call_counts["policy"]
        self.assertEqual(self.runner.sampler(1), 4)
        self.assertEqual(self.w.stats.infer_call_counts["policy"], count)
        self.assertNotIsInstance(self.runner.sampler, va._Sampler)
        await self.tx.rollback()
        self.assertEqual(self.runner.sampler(1), 2)
        self.freeze.assert_not_called()
        self.clean()

    async def test_plan_b(self):
        result = await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        self.assertTrue(result.witness.clean_graph_verified)
        self.assertTrue(result.phase_timings.phase_sum_valid)
        self.assertEqual((len(self.captures), self.max_pools), (2, 2))
        self.assertIsNone(self.w.bank.artifact)
        self.assertEqual(self.link.ops.count("pause"), 1)
        self.assertEqual(self.link.ops.count("commit"), 1)
        self.clean()
        await self.tx.rollback()
        self.clean()

    async def test_plan_b_compiler_predicates_and_diagnostics(self):
        from vllm_ascend_hotswap.core.types import CompilerWitness, CompiledOpBypassError
        from vllm_ascend_hotswap.core.witness import WitnessGate

        evaluate = WitnessGate.evaluate_clean
        with patch.object(WitnessGate, "evaluate_clean", autospec=True, side_effect=evaluate) as gate:
            await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        instance, plan, arm, verified, post, active = gate.call_args.args
        plan = replace(plan, requires_compiler_invalidation=True)
        x = CompilerWitness("3", "3", True, 1, "boot", "ir", backend_compilations_delta=1)
        y = replace(x, compiler_epoch=2)

        def compiled(report, cw, breaks=0):
            rank = replace(report.ranks[0], compiler_witness=cw, dynamo_graph_breaks_delta=breaks)
            return replace(report, ranks=(rank,))

        def check(before, after, breaks=0):
            return evaluate(
                instance,
                plan,
                arm,
                compiled(verified, x),
                compiled(post, before),
                compiled(active, after, breaks),
            )

        self.assertTrue(check(y, y).plan_b_ir_equivalent)
        for contaminated in (replace(y,marker_slots=(0,)), replace(y,region_nodes={"0":[("add",2)]})):
            with self.assertRaises(CompiledOpBypassError):
                check(contaminated,contaminated)
        for graphs in ({},verified.ranks[0].graph_map):
            def swapped(w):
                return replace(w,ranks=(replace(w.ranks[0],graph_map=graphs),))
            with self.assertRaises(WitnessRejectedError):
                evaluate(instance, plan, arm, compiled(verified,x),swapped(compiled(post,y)),swapped(compiled(active,y)))
        with self.assertRaisesRegex(CompiledOpBypassError, "missing clean witness y"):
            check(None, None)
        with self.assertRaisesRegex(CompiledOpBypassError, "b!=y compiler_epoch"):
            check(x, y)
        changed = replace(y, compiler_artifact_digest_after="different")
        with self.assertRaisesRegex(CompiledOpBypassError, "digest_after x=ir y=different"):
            check(changed, changed)
        bad = replace(
            changed,
            production_compatible=False,
            compile_cache_hit=True,
            aot_artifacts_loaded_delta=2,
            dynamo_graph_breaks_delta=3,
            backend_compilations_delta=0,
        )
        with self.assertRaises(CompiledOpBypassError) as err:
            check(y, bad, 3)
        for reason in (
            "clean IR mismatch: rank=0",
            "b!=y",
            "production_compatible=False",
            "aot=2",
            "breaks=3",
            "rank_breaks=3",
            "compile_cache_hit=True",
            "compilations=0",
            "digest_after x=ir y=different",
            "compilations(x,y)=(1,0)",
        ):
            self.assertIn(reason, str(err.exception))

    async def test_parity_failure_records_probe_evidence(self):
        import json

        original = self.link.probe
        for clean in (False, True):

            def probe(stage, probes):
                rows = original(stage, probes)
                if stage == "active" and self.w.clean == clean:
                    return [
                        replace(rows[0], probe_id="broken", expected_digest="a" * 64, nonfinite_count=1)
                    ]
                return rows

            self.link.probe = probe
            with self.assertRaises(WitnessRejectedError) as caught:
                await self.tx.apply(replace(self.intent, recapture_clean_graph=clean))
            message = str(caught.exception)
            for part in (
                "broken",
                "batch_size",
                "token_ids",
                digest(((1,),))[:12],
                "a" * 12,
                "nonfinite_count",
            ):
                self.assertIn(part, message)
            self.assertNotIn("a" * 13, message)
            event = json.loads(
                self.tx.db.execute(
                    "SELECT detail FROM events WHERE phase='decide_abort' ORDER BY seq DESC LIMIT 1"
                ).fetchone()[0]
            )
            self.assertEqual(event["error"], message)
            self.assertEqual(event["probes"][0]["expected_digest"], "a" * 64)
            self.assertEqual(event["probes"][0]["token_ids"], [[1]])
            self.assertFalse(self.tx.pending)

    async def test_clean_output_drift_aborts(self):
        self.link.fail_clean = True
        with self.assertRaisesRegex(WitnessRejectedError, "clean probe"):
            await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        self.assertIs(self.runner.cudagraph_manager, self.boot)
        self.assertFalse(self.tx.pending)
        self.assertTrue(all(g.retired for g in self.captures))
        self.clean()

    async def test_prepare_mutation_requires_restore(self):
        mod = ModuleType("vllm_ascend.test_op")
        mod.stash = []

        def mutate():
            mod.stash.append("dirty")
            raise ConsistencyError("initializer failed", server_untouched=True)

        mod.mutate = mutate
        exec("def op(x): return x", vars(mod))
        src = "x = mutate()\ndef op(x): return x"
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "op.py", src, src + "+1"),)
        )
        self.link.probe = Mock(return_value=[])
        with (
            patch.dict(sys.modules, {mod.__name__: mod}),
            self.assertRaisesRegex(RecoveryRequired, "missing restore probes"),
        ):
            await self.tx.apply(intent, restore_probes=RESTORE_PROBES)
        self.assertEqual(mod.stash, ["dirty"])
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.assertTrue(self.tx.pending)
        self.assertNotIn("resume", self.link.ops)

    async def test_shadow_seal_marks_initializer_failure_touched(self):
        from unittest.mock import AsyncMock

        self.w.caps = replace(self.w.caps, supports_online_shadow_prepare=True)
        self.link.discard_shadow = AsyncMock()
        mod = ModuleType("vllm_ascend.test_op")
        mod.stash = []
        exec("def op(x): return x", vars(mod))
        src = "x = (stash.append(1), missing)\ndef op(x): return x"
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "op.py", src, src + "+1"),)
        )
        self.link.probe = Mock(wraps=self.link.probe)
        with (
            patch.dict(sys.modules, {mod.__name__: mod}),
            self.assertRaisesRegex(ConsistencyError, "missing") as error,
        ):
            await self.tx.apply(intent, restore_probes=RESTORE_PROBES)
        self.assertIn("seal_shadow", self.link.ops)
        self.assertFalse(error.exception.server_untouched)
        self.assertEqual(mod.stash, [1])
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.assertFalse(self.tx.pending)

    async def test_rollback_parent_slot_mutation_before_inverse_rejection(self):
        mod = ModuleType("vllm.sampler")
        mod.builds = []
        old = "def sample(x): return x"
        exec(old, vars(mod))
        slot = SLOT.replace(
            "    def f", "    import sys\n    sys.modules['vllm.sampler'].builds.append(1)\n    def f"
        )
        with patch.dict(sys.modules, {mod.__name__: mod}):
            parent = await self.tx.apply(replace(self.intent, slots={"attention@1": slot}))
            self.npu.is_current_stream_capturing.return_value = False
            probe = self.link.probe

            def sample(*args):
                mod.sample(1)
                return probe(*args)

            self.link.probe = sample
            child = await self.tx.apply(
                PatchIntent(
                    parent.version,
                    modules=(ModulePatch(mod.__name__, "v1/sample/sampler.py", old, old + "+1"),),
                    state_compatibility=SAME,
                )
            )
            mod.builds.clear()
            held = [mod.sample]  # Force the real inverse scan to reject the live function.
            self.link.probe = Mock(wraps=sample)
            with self.assertRaisesRegex(ConsistencyError, "ESCAPED_REFERENCE") as error:
                await self.tx.rollback(restore_probes=RESTORE_PROBES)
            self.assertEqual(mod.builds, [1])
            self.assertIs(held[0], mod.sample)
            self.assertIs(error.exception.server_untouched, False)
            self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
            self.assertEqual(self.tx.head, child.version)
            self.assertFalse(self.tx.pending)

    async def test_tp2_shadow_seal_preserves_touched_rank(self):
        from unittest.mock import AsyncMock

        workers = []
        self.pc.tensor_parallel_size = 2
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1"):
            for rank in range(2):
                self.npu.current_device.return_value = rank
                self.runner = NS(
                    cudagraph_manager=Manager(),
                    sampler=self.sampler,
                    get_model=lambda: self.model,
                    speculator=NS(),
                )
                worker = self.worker(rank=rank)
                worker.identity = replace(worker.identity, pid=rank + 1)
                worker.caps = replace(worker.caps, supports_online_shadow_prepare=True)
                workers.append(worker)
        link = Adapter(workers)
        link.discard_shadow = AsyncMock()
        link.probe = Mock(wraps=link.probe)
        tx = HotSwapTransactionController(link)
        self.addCleanup(tx.close)
        mod = ModuleType("vllm.sampler")
        mod.stash = []
        exec("def sample(x): return x", vars(mod))
        src = "x = stash.append(1)\ndef sample(x): return x"
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "sampler.py", src, src + "+1"),)
        )
        with (
            patch.dict(sys.modules, {mod.__name__: mod}),
            patch.object(
                workers[1],
                "stage",
                side_effect=ConsistencyError("rank 1 pre-exec", server_untouched=True),
            ),
            self.assertRaisesRegex(ConsistencyError, "rank 1 pre-exec") as error,
        ):
            await tx.apply(intent, restore_probes=RESTORE_PROBES)
        self.assertIn("seal_shadow", link.ops)
        self.assertEqual(mod.stash, [1])
        self.assertIs(error.exception.server_untouched, False)
        link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.assertFalse(tx.pending)

    async def test_second_module_rejection_cannot_hide_first_exec(self):
        first, second = ModuleType("fixture_a"), ModuleType("fixture_b")
        first.stash = []
        src = "def sample(): return 1"
        for mod in (first, second):
            exec(src, vars(mod))
        modules = tuple(
            ModulePatch(mod.__name__, "sampler.py", prefix + src, prefix + src + "+1")
            for mod, prefix in ((first, "x = stash.append(1)\n"), (second, "raise RuntimeError()\n"))
        )
        self.link.probe = Mock(wraps=self.link.probe)
        with (
            patch.dict(sys.modules, {m.__name__: m for m in (first, second)}),
            self.assertRaisesRegex(ConsistencyError, "imperative") as error,
        ):
            await self.tx.apply(replace(self.intent, slots={}, modules=modules), restore_probes=RESTORE_PROBES)
        self.assertEqual(first.stash, [1])
        self.assertFalse(error.exception.server_untouched)
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)

    async def test_prepare_escape_runs_restore_canary(self):
        mod = ModuleType("vllm_ascend.test_op")
        mod.stash = []
        exec("def op(x): return x", vars(mod))
        src = "x = stash.append(op)\ndef op(x): return x"
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "op.py", src, src + "+1"),)
        )
        self.link.probe = Mock(wraps=self.link.probe)
        with (
            patch.dict(sys.modules, {mod.__name__: mod}),
            self.assertRaisesRegex(ConsistencyError, "ESCAPED") as error,
        ):
            await self.tx.apply(intent, restore_probes=RESTORE_PROBES)
        self.assertFalse(error.exception.server_untouched)
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.assertFalse(self.tx.pending)
        self.assertNotIn("materialize", self.link.ops)

    async def test_untouched_prepare_skips_canary_but_verifies_restored(self):
        self.w.fault = "prepare"
        self.link.probe = Mock(side_effect=AssertionError("unexpected canary"))
        with self.assertRaisesRegex(ConsistencyError, "injected prepare"):
            await self.tx.apply(self.intent, restore_probes=RESTORE_PROBES)
        self.assertIn("restored", self.link.ops)
        self.assertNotIn("materialize", self.link.ops)
        self.link.probe.assert_not_called()
        self.assertFalse(self.tx.pending)

    async def test_prepare_without_untouched_proof_still_runs_canary(self):
        prepare = self.link.prepare

        async def touched(*args):
            (row,) = await prepare(*args)
            return [replace(row, server_untouched=False)]

        self.link.prepare = touched
        self.w.fault = "prepare"
        self.link.probe = Mock(return_value=[])
        with self.assertRaisesRegex(RecoveryRequired, "missing restore probes"):
            await self.tx.apply(self.intent, restore_probes=RESTORE_PROBES)
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.assertTrue(self.tx.pending)

    async def test_abort_records_all_restored_rank_diffs_even_if_untouched(self):
        witness = self.link.witness

        async def dirty(env, stage, *args, **kwargs):
            report = await witness(env, stage, *args, **kwargs)
            if stage != "restored":
                return report
            (r,) = report.ranks
            return replace(
                report,
                ranks=(
                    replace(
                        r,
                        pending_tx="leak",
                        bank_states={"bad": "lost"},
                        graph_map={"bad": 0},
                        incarnation=replace(r.incarnation, pid=r.incarnation.pid + 1),
                        logical_state=replace(r.logical_state, dtype="changed"),
                    ),
                ),
            )

        self.link.witness = dirty
        self.w.fault = "prepare"
        with self.assertRaisesRegex(RecoveryRequired, "rollback not clean") as exc:
            await self.tx.apply(self.intent, restore_probes=RESTORE_PROBES)
        self.assertTrue(self.tx.pending)
        for field in ("bank_states", "graph_map", "incarnation", "logical_state", "pending_tx"):
            self.assertIn("rank 0 " + field, str(exc.exception))
        self.assertNotIn("restore_accuracy", str(exc.exception))

    async def test_materialize_and_activate_abort_require_restoration_probes(self):
        self.link.probe = Mock(wraps=self.link.probe)
        self.w.fault = "materialize"
        with self.assertRaisesRegex(ConsistencyError, "injected materialize"):
            await self.tx.apply(self.intent, restore_probes=RESTORE_PROBES)
        self.link.probe.assert_called_once_with("restored", RESTORE_PROBES)
        self.link.probe.return_value = [ProbeOutcome("drift", 1, ((1,),), "bad", "good", False, 0)]
        self.w.fault = "activate"
        with self.assertRaisesRegex(RecoveryRequired, "probe drift actual=bad expected=good"):
            await self.tx.apply(self.intent, restore_probes=RESTORE_PROBES)
        self.assertTrue(self.tx.pending)
        (detail,) = self.tx.db.execute(
            "SELECT detail FROM events WHERE phase='abort_verify_failed'"
        ).fetchone()
        event = json.loads(detail)
        self.assertIn("probe drift actual=bad expected=good", event["reasons"])
        self.assertEqual(event["witness"]["probes"][0]["probe_id"], "drift")

    async def test_pre_activation_error_aborts(self):
        self.w.fault = "activate"
        with self.assertRaisesRegex(ConsistencyError, "injected"):
            await self.tx.apply(self.intent)
        self.clean()
        self.assertFalse(self.tx.pending)

    async def test_capture_failure_fences(self):
        def fail(*a, **kw):
            self.capture(*a, **kw)
            raise RuntimeError("capture interrupted")

        with patch.object(va, "_capture_model", fail), self.assertRaises(RecoveryRequired):
            await self.tx.apply(self.intent)
        self.assertTrue(self.tx.pending)
        self.assertTrue(self.captures[0].retired)
        self.assertIs(self.runner.cudagraph_manager, self.boot)
        self.assertNotIn("forward", vars(self.attn))
        with self.assertRaises(RecoveryRequired):
            await self.tx.inspect()

    async def test_marked_opt_in(self):
        self.w = self.worker(baseline_mode="marked_on_first_attach")
        self.assertFalse(self.captures)
        self.w.attach_baseline_if_needed()
        self.assertEqual(len(self.captures), 1)
        self.assertIsNotNone(self.w.bank.artifact)
        self.clean()

    async def test_prefix_requires_flush(self):
        self.w.prefix_cache = True
        with self.assertRaisesRegex(ConsistencyError, "prefix cache"):
            await self.tx.apply(self.intent)
        self.assertFalse(self.captures)
        self.w.runtime = NS(flush_cache=Mock(return_value=True))
        await self.tx.apply(self.intent)
        await self.tx.rollback()
        self.assertGreaterEqual(self.w.runtime.flush_cache.call_count, 2)

    async def test_native_apply_and_rollback(self):
        if __package__:
            from .test_native import image, publish
        else:
            from test_native import image, publish
        from tempfile import TemporaryDirectory
        from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier

        mod = ModuleType("vllm_ascend.ops.activation")

        class Op:
            def forward_oot(self, x):
                return x

        layer = Op()
        layer._forward_method = layer.forward_oot
        original = id(layer._forward_method)
        mod.AscendSiluAndMul = Op
        self.model.modules = lambda: [layer]
        self.w.native_verifier = NativeArtifactVerifier("test")

        class Buffer(Scalar):
            def __getitem__(self, i):
                return self if not i else NS(item=lambda: self.tag)

        self.torch.zeros.side_effect = Buffer

        def run(x, marker):
            if marker:
                marker.add_(1)
                marker.tag = int(self.w.native_meta[0].note["artifact_tag_u64"], 0)
            return x * 2

        def capture(*a, **kw):
            self.assertEqual(layer._forward_method(1), 2)
            return self.capture(*a, **kw)

        with (
            TemporaryDirectory() as root,
            patch.dict(sys.modules, {mod.__name__: mod}),
            patch.object(va, "_capture_model", capture),
            patch.object(self.w.native_verifier, "load", return_value=NS(run=run)) as load,
        ):
            ref = publish(Path(root).resolve(), image())
            receipt = await self.tx.apply(
                PatchIntent("Base", state_compatibility=SAME, native_artifacts=(ref,))
            )
            self.assertTrue(receipt.witness.device_execution_verified)
            self.assertEqual(receipt.witness.ranks[0].device_markers[ref.target_symbol], 3)
            self.assertEqual(layer._forward_method(3), 6)
            load.assert_called_once()
            ref2 = publish(Path(root).resolve(), image(artifact_tag="0x2"))
            await self.tx.apply(
                PatchIntent(receipt.version, state_compatibility=SAME, native_artifacts=(ref2,))
            )
            self.assertEqual(self.w.bank.native_tag, 2)
            self.assertNotIn(receipt.version, self.w.banks.committed_banks)
            await self.tx.rollback()
            self.assertEqual(self.w.bank.native_tag, 1)
            self.assertEqual(self.w.bank.version, receipt.version)
            await self.tx.rollback()
            self.assertEqual(layer._forward_method(3), 3)
            self.assertEqual(id(layer._forward_method), original)
            self.assertEqual(load.call_count, 2)
            self.clean()

    async def test_l1_rollback_journal_and_no_attachment(self):
        mod = ModuleType("vllm.sampler")
        old = "def sample(x): return x"
        exec(old, vars(mod))
        orig = id(mod.sample)
        self.npu.is_current_stream_capturing.return_value = False
        probe = self.link.probe

        def sample(*args):
            mod.sample(1)
            return probe(*args)

        self.link.probe = sample
        with patch.dict(sys.modules, {mod.__name__: mod}):
            intent = PatchIntent(
                "Base",
                modules=(ModulePatch(mod.__name__, "v1/sample/sampler.py", old, old + "+1"),),
                state_compatibility=SAME,
            )
            await self.tx.apply(intent)
            self.assertEqual(mod.sample(2), 3)
            self.assertFalse(hasattr(mod.sample, "_hybridrsi_counted"))
            self.assertFalse(self.w.attached)
            await self.tx.rollback()
            self.assertEqual(id(mod.sample), orig)
            self.freeze.assert_not_called()
            self.clean()

    async def test_dp4_unanimity_and_rank_failure(self):
        workers = []
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3"):
            for d in range(4):
                self.pc.data_parallel_size = 4
                self.pc.data_parallel_rank = d
                self.pc.enable_expert_parallel = True
                self.npu.current_device.return_value = d
                self.runner = NS(
                    cudagraph_manager=Manager(),
                    sampler=self.sampler,
                    get_model=lambda: self.model,
                    speculator=NS(),
                )
                w = self.worker()
                w.identity = replace(w.identity, pid=d + 1)
                workers.append(w)

        async def run():
            adapter = Adapter(workers)
            tx = HotSwapTransactionController(adapter)
            self.addCleanup(tx.close)
            workers[1].fault = "activate"
            with self.assertRaises(ConsistencyError):
                await tx.apply(self.intent)
            self.assertFalse(tx.pending)
            self.assertTrue(all(w.logical.version == "Base" for w in workers))
            receipt = await tx.apply(self.intent)
            self.assertEqual([r.dp_rank for r in receipt.witness.ranks], list(range(4)))
            await tx.rollback()
            for w in workers:
                w.assert_post_tx_clean()

        def capture(runner, *a, **kw):
            self.w = next(w for w in workers if w.runner is runner)
            return self.capture(runner, *a, **kw)

        with patch.object(va, "_capture_model", capture):
            await run()

    async def lost_commit_ack(self):
        resume = self.link.resume

        async def lose(env):
            await resume(env)
            raise ConnectionError("lost ACK")

        with (
            patch.object(self.link, "resume", lose),
            self.assertRaisesRegex(RecoveryRequired, "lost ACK"),
        ):
            await self.tx.apply(self.intent)
        self.assertNotEqual(self.tx.head, "Base")
        self.assertEqual(self.tx.epoch, 1)
        self.assertTrue(self.tx.pending)
        self.runner.cudagraph_manager = Manager()
        fresh = self.worker(incarnation_epoch=1)
        fresh.identity = replace(fresh.identity, pid=self.w.identity.pid + 1)
        self.w = fresh
        self.link.workers = [fresh]
        self.link.ops.clear()
        return self.tx.head

    async def test_restart_base_after_lost_commit_ack(self):
        import sqlite3
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "restart.sqlite"
            self.tx = tx = HotSwapTransactionController(self.link, path)
            self.addCleanup(tx.close)
            prior = await self.lost_commit_ack()
            saved, pending = tx._identities(), tx.pending
            resume = self.link.resume

            async def lose(env):
                await resume(env)
                with sqlite3.connect(path) as reader:
                    self.assertEqual(reader.execute("SELECT tx FROM pending").fetchone(), pending)
                    self.assertEqual(
                        reader.execute("SELECT version,epoch FROM head").fetchone(), (prior, 1)
                    )
                    self.assertEqual(tx._identities(), saved)
                raise ConnectionError("restart ACK lost")

            with (
                patch.object(self.link, "resume", lose),
                self.assertRaisesRegex(RecoveryRequired, "resume failed") as error,
            ):
                await tx.confirm_restart()
            self.assertIsInstance(error.exception.__cause__, ConnectionError)
            self.assertEqual(tx._identities(), saved)
            self.assertEqual(tx.pending, pending)
            tx.close()
            self.tx = tx = HotSwapTransactionController(self.link, path)
            self.addCleanup(tx.close)
            await tx.confirm_restart(probes=("base",))
            self.assertEqual((tx.head, tx.epoch), ("Base", 2))
            self.assertEqual(tx.db.execute("SELECT version,epoch FROM head").fetchone(), ("Base", 2))
            self.assertEqual(tx._identities(), {0: self.w.identity})
            self.assertFalse(tx.pending)
            event = json.loads(
                tx.db.execute("SELECT detail FROM events WHERE phase='restart_confirmed'").fetchone()[0]
            )
            self.assertEqual(event["prior_head"], prior)
            self.assertIs(event["reset_to_base"], True)
            await tx.inspect()
            receipt = await tx.apply(self.intent)
            self.assertEqual(receipt.version, prior)
            await tx.rollback()
            self.assertEqual((tx.head, tx.epoch), ("Base", 4))

    async def test_restart_rejects_wrong_head_identity_epoch_and_probes(self):
        prior = await self.lost_commit_ack()
        tx, worker = self.tx, self.w
        saved = tx._identities()
        with self.assertRaises(ConsistencyError):
            await tx.confirm_restart(reset_to_base=False)
        for key, value in (
            ("identity", replace(worker.identity, worker_uuid=saved[0].worker_uuid)),
            ("identity", replace(worker.identity, pid=saved[0].pid)),
            ("identity", replace(worker.identity, incarnation_epoch=2)),
            ("logical", replace(worker.logical, weight_content_digest="wrong")),
        ):
            with (
                patch.object(worker, key, value),
                self.assertRaises((ConsistencyError, RecoveryRequired)),
            ):
                await tx.confirm_restart()
        for outcomes in ([], [ProbeOutcome("p", 1, ((1,),), "wrong", "base", True, 0)]):
            with (
                patch.object(self.link, "probe", return_value=outcomes),
                self.assertRaises(RecoveryRequired),
            ):
                await tx.confirm_restart(probes=("base",))
        for probes in (("a", "b"), ({"id": "wrong"},), ({"id": "p", "expected_digest": "wrong"},)):
            with self.assertRaisesRegex(RecoveryRequired, "invalid restart canary"):
                await tx.confirm_restart(probes=probes)
        self.assertNotIn("resume", self.link.ops)
        self.assertTrue(tx.pending)
        self.assertEqual((tx.head, tx.epoch, tx._identities()), (prior, 1, saved))

    async def test_restart_rejects_worker_drift_before_resume(self):
        await self.lost_commit_ack()
        tx = self.tx
        saved = tx._identities()
        rpc = self.link.rpc
        for phase in ("inspect", "restart"):

            def drift(env, op, *args, **kwargs):
                rows = rpc(env, op, *args, **kwargs)
                if op == phase and env.manifest_digest == "Base":
                    rows[0] = replace(rows[0], incarnation=replace(rows[0].incarnation, pid=888888))
                return rows

            with patch.object(self.link, "rpc", drift), self.assertRaises(RecoveryRequired):
                await tx.confirm_restart()
            self.assertTrue(tx.pending)
            self.assertEqual(tx._identities(), saved)
            self.assertNotIn("resume", self.link.ops)

    async def test_restart_sqlite_abort_is_retryable(self):
        import sqlite3

        prior = await self.lost_commit_ack()
        tx = self.tx
        saved = tx._identities()
        tx.db.execute(
            "CREATE TRIGGER fail_delete BEFORE DELETE ON pending BEGIN SELECT RAISE(ABORT, 'fail'); END"
        )
        with self.assertRaises((sqlite3.Error, RecoveryRequired)):
            await tx.confirm_restart()
        self.assertTrue(tx.pending)
        self.assertEqual((tx.head, tx.epoch, tx._identities()), (prior, 1, saved))
        self.assertFalse(tx.db.execute("SELECT 1 FROM events WHERE phase='restart_confirmed'").fetchone())
        tx.db.execute("DROP TRIGGER fail_delete")
        await tx.confirm_restart()
        await tx.inspect()

    async def test_fake_restart_is_not_recovery(self):
        tx = self.tx
        await tx.bootstrap()
        with tx.db:
            tx.db.execute("insert into pending values(1,'lost','apply','Base',1)")
        with self.assertRaises(ConsistencyError):
            await tx.confirm_restart()
        self.assertTrue(tx.pending)
        fresh = self.worker(incarnation_epoch=1)
        fresh.identity = replace(fresh.identity, pid=999999)
        self.link.workers = [fresh]
        await tx.confirm_restart()
        self.assertFalse(tx.pending)

    async def test_speculator_isolated_capture(self):
        draft = self.runner.speculator
        draft.cudagraph_manager = Manager()
        old = draft.cudagraph_manager

        def capture(*a, **kw):
            self.assertIsNot(draft.cudagraph_manager, old)
            draft.cudagraph_manager.graphs[DESC] = Graph()
            return self.capture(*a, **kw)

        with patch.object(va, "_capture_model", capture):
            await self.tx.apply(self.intent)
            private = draft.cudagraph_manager.graphs[DESC]
            await self.tx.rollback()
            self.assertIs(draft.cudagraph_manager, old)
            self.assertTrue(private.retired)
            self.assertFalse(hasattr(old.graphs[DESC], "retired"))

    async def test_clean_capture_bypass(self):
        def capture(*a, **kw):
            result = self.capture(*a, **kw)
            if self.w.clean:
                self.w.stats.capture_call_counts.clear()
            return result

        with (
            patch.object(va, "_capture_model", capture),
            self.assertRaisesRegex(WitnessRejectedError, "capture bypass"),
        ):
            await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        self.clean()

    async def test_marked_abort_arms_replacement_and_retires_stock(self):
        self.w = self.worker(baseline_mode="marked_on_first_attach")
        self.link.workers = [self.w]
        old = self.boot.graphs[DESC]
        self.w.fault = "prepare"
        with self.assertRaisesRegex(ConsistencyError, "injected"):
            await self.tx.apply(self.intent)
        self.assertFalse(self.tx.pending)
        self.assertTrue(old.retired)
        self.assertFalse(self.boot.graphs)
        self.assertIsNone(self.boot.pool)
        self.assertIs(self.w.boot_manager, self.runner.cudagraph_manager)
        self.assertEqual(self.w.boot_map, self.w.bank.graph_map)
        self.assertEqual(len(self.w.banks.pools), 1)
        self.assertEqual(len(self.captures), 1)
        self.clean()
        await self.tx.apply(self.intent)
        await self.tx.rollback()
        self.assertIs(self.runner.cudagraph_manager.graphs[DESC], self.captures[0])

    async def test_plan_b_policy_requires_live_host_hit(self):
        self.w.native_sampler = self.runner.sampler = self.sampler = lambda x: x
        intent = replace(
            self.intent,
            slots={**self.intent.slots, "policy": "def build(deps):return lambda f,x:f(x)"},
            recapture_clean_graph=True,
        )
        probe = self.link.probe
        skip_clean = True

        def check(*args):
            if not (self.w.clean and skip_clean):
                self.runner.sampler(1)
            return probe(*args)

        self.link.probe = check
        with self.assertRaisesRegex(WitnessRejectedError, "host policy"):
            await self.tx.apply(intent)
        self.clean()
        skip_clean = False
        result = await self.tx.apply(intent)
        self.assertTrue(result.witness.clean_graph_verified)
        await self.tx.rollback()
        self.clean()

    async def test_multi_bucket_batch_one_and_targeted_negative(self):
        second = replace(DESC, num_tokens=2)
        self.boot.graphs[second] = Graph()
        self.boot.capture_sizes.append(2)
        self.boot._capture_descs["FULL"].append(second)
        self.w = self.worker()
        self.link.workers = [self.w]

        def capture(runner, *args, **kwargs):
            self.assertEqual(set(runner.cudagraph_manager.capture_sizes), {1, 2})
            self.assertEqual(set(self.boot._candidates), {(1, 0), (2, 0)})
            for d in runner.cudagraph_manager._capture_descs["FULL"]:
                self.w.stats.capture_call_counts["attention@" + str(d.num_tokens)] += 1
                runner.cudagraph_manager.graphs[d] = Graph(self.w.bucket_markers.get(va.descriptor_key(d)))
            return {}

        with patch.object(va, "_capture_model", capture):
            intent = replace(self.intent, slots={}, launch_updates={"cuda_graph_bs": [1]})
            self.boot._candidates = {(1, 0): [DESC], (2, 0): [second]}
            self.assertIsNone(self.w.runtime)
            probe = self.link.probe

            def full(stage, probes):
                rows = probe(stage, probes)
                if self.w.plan.rollback:
                    for _ in range(2):
                        self.runner.cudagraph_manager.run_fullgraph(second)
                elif self.w.plan.excluded_descriptors:
                    rows.append(
                        replace(
                            rows[0],
                            probe_id="excluded",
                            batch_size=2,
                            token_ids=((1,2), (1,2)),
                            excluded_descriptor=va.descriptor_key(second),
                        )
                    )
                return rows

            self.link.probe = full
            result = await self.tx.apply(intent)
            self.assertTrue(result.witness.ok)
            self.assertEqual(set(result.witness.ranks[0].graph_map), {"1", "2"})
            self.assertNotIn((2, 0), self.runner.cudagraph_manager._candidates)
            await self.tx.rollback()
            self.assertIn((2, 0), self.runner.cudagraph_manager._candidates)
            with self.assertRaises(WitnessRejectedError):
                await self.tx.apply(replace(self.intent, slots={"attention@2": SLOT}))
            self.clean()

    async def test_batch_one_general_l2_and_multi_probe_clean_gate(self):
        mod = ModuleType("vllm_ascend.test_op")
        src = "def op(x): return x"
        exec(src, vars(mod))
        second = replace(DESC, num_tokens=2)
        self.boot.graphs[second] = Graph()
        self.boot.capture_sizes.append(2)
        self.boot._capture_descs["FULL"].append(second)
        self.w = self.worker()
        self.link.workers = [self.w]
        intent = replace(
            self.intent, slots={}, modules=(ModulePatch(mod.__name__, "ops/example.py", src, src + "+1"),)
        )

        def capture(runner, *args, **kwargs):
            for d in runner.cudagraph_manager._capture_descs["FULL"]:
                self.assertEqual(mod.op(1), 2)
                graph = Graph(self.w.bucket_markers.get(va.descriptor_key(d)))
                runner.cudagraph_manager.graphs[d] = graph
                self.captures.append(graph)
            return {}

        with patch.dict(sys.modules, {mod.__name__: mod}), patch.object(va, "_capture_model", capture):
            for clean in (False, True):
                with self.assertRaisesRegex(WitnessRejectedError, "GRAPH_DISCONTINUITY"):
                    await self.tx.apply(replace(intent, recapture_clean_graph=clean))
                self.clean()
            probe = self.link.probe

            def multi(*args):
                rows = probe(*args)
                return [*rows, replace(rows[0], probe_id="batch2", batch_size=2)]

            self.link.probe = multi
            with self.assertRaisesRegex(WitnessRejectedError, "GRAPH_DISCONTINUITY"):
                await self.tx.apply(replace(intent, recapture_clean_graph=True))
            self.clean()

    async def test_token_subset_transaction_reads_back_in_caller_units(self):
        descs = [GraphBankKey("FULL", n * 3, n, 3) for n in (1, 2, 3)]
        self.boot.graphs = {d: Graph() for d in descs}
        self.boot._decode_descs = {0: [descs[0], *descs]}
        self.boot._capture_descs = {"FULL": descs}
        self.boot.capture_sizes = [3, 6, 9]
        self.w = self.worker()
        self.link.workers = [self.w]

        def capture(runner, *args, **kwargs):
            manager = runner.cudagraph_manager
            self.assertEqual(manager.capture_sizes, [3, 6, 9])
            for d in manager._capture_descs["FULL"]:
                self.w.stats.capture_call_counts[f"attention@{d.num_tokens}"] += 1
                manager.graphs[d] = Graph(self.w.bucket_markers[va.descriptor_key(d)])
            return {}

        def probe(*args):
            for d in descs if self.w.plan.rollback else descs[:2]:
                for _ in range(2):
                    self.runner.cudagraph_manager.run_fullgraph(d)
            row = ProbeOutcome("decode", 1, ((1,),), "ok", "ok", True, 0)
            ids = ((1,)*16,)*16
            top = ((tuple((k,-float(k)) for k in range(1,21)),)*16,)*16
            numeric = ProbeOutcome("numeric",16,ids,digest(ids),digest(ids),True,0,
                top20=top,expected_top20=top,mean_kl=0,p99_abs_logprob_diff=0)
            return (
                [row, numeric]
                if self.w.plan.rollback
                else [
                    row, numeric,
                    replace(
                        row,
                        probe_id="excluded",
                        batch_size=3,
                        token_ids=((1,2),) * 3, decode_shape=(9,3),
                        excluded_descriptor=va.descriptor_key(descs[2]),
                    ),
                ]
            )

        self.link.probe = probe
        with patch.object(va, "_capture_model", capture):
            updates = {"cuda_graph_bs": [3, 6]}
            result = await self.tx.apply(replace(self.intent, slots={}, launch_updates=updates))
            self.assertEqual(result.witness.ranks[0].runtime_readback, updates)
            self.assertEqual(self.w.runtime.snapshot()["cuda_graph_bs"], [1, 2])
            self.assertEqual(self.runner.cudagraph_manager.capture_sizes, [3, 6])
            result = await self.tx.rollback()
            self.assertEqual(result.witness.ranks[0].runtime_readback, {"cuda_graph_bs": [1, 2, 3]})
            self.assertEqual(self.runner.cudagraph_manager.capture_sizes, [3, 6, 9])

    async def test_coupled_limits_mirror_engine_and_rollback(self):
        from vllm_ascend_hotswap.platform_hooks import _patch_engine_core_module

        class Engine:
            pass

        _patch_engine_core_module(NS(EngineCore=Engine))
        engine = Engine()
        boot = dict(max_num_batched_tokens=4096, max_num_scheduled_tokens=4096)
        self.cfg.scheduler_config = NS(max_num_seqs=8, **boot)
        self.w.raw_worker.scheduler = NS(max_num_scheduled_tokens=4096)
        engine.scheduler = NS(
            scheduler_config=NS(max_num_seqs=8, **boot),
            max_num_running_reqs=8,
            max_num_scheduled_tokens=4096,
        )

        async def call(method, *args):
            return [getattr(engine, method)(*args)]

        engine.call_utility_all_async = call
        mirror = AsyncVllmAscendHotSwapAdapter(NS(engine_core=engine), Admission())
        updates = {"max_num_batched_tokens": 2048}
        for apply, expected in ((True, 2048), (False, 4096)):
            if apply:
                result = await self.tx.apply(replace(self.intent, slots={}, launch_updates=updates))
            else:
                result = await self.tx.rollback()
            (row,) = result.witness.ranks
            self.assertEqual(row.runtime_readback, dict.fromkeys(boot, expected))
            await mirror._scheduler_transition(
                self.tx.env, "activate", [NS(error=None, post_apply_witness=row)]
            )
            await mirror._scheduler_transition(self.tx.env, "commit", [])
            for cfg in (engine.scheduler.scheduler_config, self.cfg.scheduler_config):
                self.assertEqual(
                    (cfg.max_num_batched_tokens, cfg.max_num_scheduled_tokens), (expected, expected)
                )
            self.assertEqual(engine.scheduler.max_num_scheduled_tokens, expected)
            self.assertEqual(self.w.raw_worker.scheduler.max_num_scheduled_tokens, expected)
        self.assertEqual(updates, {"max_num_batched_tokens": 2048})

    async def test_runtime_scheduler_limits_apply_reject_and_rollback(self):
        self.cfg.scheduler_config = NS(
            max_num_seqs=8, max_num_batched_tokens=128, max_num_scheduled_tokens=100
        )
        self.w.raw_worker.scheduler = NS(max_num_running_reqs=8, max_num_scheduled_tokens=100)
        for invalid in (
            {"max_num_seqs": 9},
            {"max_num_batched_tokens": 80, "max_num_scheduled_tokens": 100},
            {"cuda_graph_bs": []},
            {"cuda_graph_bs": [99]},
        ):
            with self.assertRaises(ConsistencyError):
                await self.tx.apply(replace(self.intent, slots={}, launch_updates=invalid))
        self.assertFalse(self.captures)
        await self.tx.apply(replace(self.intent, slots={}, launch_updates={"max_num_seqs": 4}))
        self.assertEqual(self.cfg.scheduler_config.max_num_seqs, 4)
        self.assertEqual(self.w.raw_worker.scheduler.max_num_running_reqs, 4)
        await self.tx.rollback()
        self.assertEqual(self.cfg.scheduler_config.max_num_seqs, 8)
        self.assertEqual(self.w.raw_worker.scheduler.max_num_running_reqs, 8)
        self.assertFalse(self.captures)

    async def test_eager_none_and_one_card_per_dp_process(self):
        self.cfg.model_config.enforce_eager = True
        self.pc.data_parallel_rank = 3
        self.pc.data_parallel_size = 4
        self.runner.cudagraph_manager = None
        worker = self.worker()
        self.assertTrue(worker.caps.enforce_eager)
        self.assertEqual(worker.identity.rank, 3)
        self.assertEqual(worker.identity.device_uuid.split(":")[-1], "2")
        from vllm_ascend_hotswap.core.protocol import CommandFence

        self.assertEqual(worker.fence.participants, CommandFence(range(4)).participants)
        self.assertEqual(worker.snapshot().graph_map, {})
        self.pc.data_parallel_rank = 0
        self.pc.data_parallel_size = 1
        self.cfg.model_config.enforce_eager = False
        self.cfg.compilation_config.cudagraph_mode = NS(name="NONE")
        self.w = self.worker()
        self.link.workers = [self.w]
        self.assertTrue(self.w.caps.enforce_eager)
        self.w.native_sampler = self.sampler = self.runner.sampler = lambda n: n

        def probe(*args):
            self.runner.sampler(1)
            return [ProbeOutcome("eager", 1, ((1,),), "x", "x", True, 0)]

        self.link.probe = probe
        await self.tx.apply(
            replace(self.intent, slots={"policy": "def build(deps): return lambda f,x:f(x)"})
        )
        await self.tx.rollback()
        self.assertFalse(self.w.attached)
        self.assertFalse(self.captures)

    async def test_cleanliness_receipt_after_commit_and_rollback(self):
        ext = va.HybridRsiVllmExtension()
        ext._hybridrsi = self.w
        await self.tx.apply(self.intent)
        keys = (
            "ok",
            "clean",
            "all_restored",
            "run_fullgraph_native",
            "self_attn_native",
            "gc_utils_restored",
            "vllm_envs_restored",
        )
        self.assertTrue(all(ext.check_cleanliness()[key] for key in keys))
        with patch.dict(os.environ, VLLM_CACHE_ROOT="/leaked"):
            row = ext.check_cleanliness()
            self.assertFalse(row["all_restored"] or row["vllm_envs_restored"])
        with patch.object(self.attn, "forward", lambda: None):
            self.assertFalse(ext.check_cleanliness()["self_attn_native"])
        await self.tx.rollback()
        self.assertTrue(all(ext.check_cleanliness()[key] for key in keys))

    async def test_compiled_touch_after_final_norm_and_undo(self):
        events = []

        class Norm:
            def forward_oot(self, x):
                events.append("norm")
                if x is None:
                    raise RuntimeError("failure")
                return x

        class Tensor:
            device = "npu:0"

            def clone(self):
                events.append("clone")
                return Tensor()

        def mark(slot):
            self.assertEqual(slot, 0)
            va.ROUTES[slot].add_(1)

        self.stack.enter_context(patch.object(va, "compiled_touch", return_value=mark))
        self.stack.enter_context(patch.dict(va.ROUTES, {}))
        layer, other = Norm(), Norm()
        original = Norm.forward_oot
        layer._forward_method = layer.forward_oot
        self.model.named_modules = lambda: [("layers.0.norm", other), ("model.norm", layer)]
        self.w.plan = NS(
            affected_symbols=("m.Norm.forward_oot",),
            requires_compiler_invalidation=True,
            recapture_decode_graph=False,
        )
        old = Scalar()
        old.device = Tensor.device
        va.ROUTES[0] = old
        self.w.bucket_markers = {1: old}
        x, residual = Tensor(), object()
        self.stack.enter_context(patch.object(va, "resolve_symbol", return_value=(Norm, "forward_oot")))
        with HookStack() as stack:
            self.w.patch_target(stack, (1,))
            self.assertNotIn("marker", Norm.forward_oot.__code__.co_freevars)
            self.assertIs(other.forward_oot(x), x)
            with self.assertRaisesRegex(RuntimeError, "failure"):
                layer._forward_method(None)
            self.assertEqual(old.value, 0)
            out = layer._forward_method((x, residual))
            self.assertIs(out[0], x)
            self.assertIs(out[1], residual)
            self.assertIs(layer._forward_method(x), x)
            self.assertEqual(events, ["norm", "norm", "norm", "norm"])
        self.assertIs(Norm.forward_oot, original)
        self.assertFalse(hasattr(layer, "_vahs_witness_buf"))
        self.assertEqual(old.value, 2)
        new = Scalar()
        with patch.dict(va.ROUTES, {0: new}), HookStack() as stack:
            self.w.patch_target(stack, (1,))
            layer._forward_method(x)
        mark(0)
        self.assertEqual((old.value, new.value), (3, 1))
        va.ROUTES.clear()
        self.w.recompiled = True
        self.w.hook = Mock()
        self.w.old = (None, None, None)
        self.w._active_tx_id = "tx"
        self.w.target = "test"

        def clean_recompile():
            self.assertFalse(va.ROUTES)
            self.assertTrue(self.w.clean)

        with (
            patch.object(self.w, "materialize_graph", side_effect=clean_recompile) as rebuild,
            patch.object(self.w.banks, "select", return_value=None),
            patch.object(self.w, "install"),
        ):
            self.w.recapture_clean()
            rebuild.assert_called_once()

    async def test_compiled_capture_leaves_attention_native(self):
        self.w.attach_baseline_if_needed()
        self.w.plan = NS(affected_symbols=("model.norm",), requires_compiler_invalidation=True)
        self.w.compiled_marker = Scalar()
        self.w.banks.begin("tx", "v1")
        with patch.object(self.w, "wrap", side_effect=AssertionError("attention wrapped")):
            self.w._capture("tx", "v1", (1,), {}, self.boot, self.w.bank.params)
        self.w.banks.abort("tx")

    async def test_worker_reclaim_utility(self):
        self.torch.inference_mode = nullcontext
        extension = va.HybridRsiVllmExtension()
        extension._hybridrsi = self.w
        with patch.object(va, "reclaim_memory") as reclaim:
            self.assertTrue(extension.hybridrsi_control("reclaim"))
            reclaim.assert_called_once_with(self.npu)

    async def test_deferred_compiled_module_alias_witness_under_freeze(self):
        mod, caller = ModuleType("vllm.test_op"), ModuleType("vllm.test_model")
        src = "def muls_add_triton(x): return x, 1"
        exec(src, vars(mod))
        caller.alias = mod.muls_add_triton
        hidden = [mod.muls_add_triton]
        self.w.plan = NS(
            rollback=False,
            requires_compiler_invalidation=True,
            recapture_decode_graph=True,
            affected_symbols=(mod.__name__ + ".muls_add_triton",),
            recapture_clean_graph=False,
            deleted_members=(),
        )
        self.w.intent = replace(
            self.intent,
            slots={},
            modules=(ModulePatch(mod.__name__, "op.py", src, src.replace("1", "2")),),
        )
        self.w.manifest = {"kind": "apply"}
        self.w._active_tx_id = "x"
        self.w.native_meta = ()
        marker = Scalar()
        marker.device = "npu:0"
        self.w.bucket_markers = {3: marker}
        with (
            patch.dict(sys.modules, {mod.__name__: mod, caller.__name__: caller}),
            patch.dict(va.ROUTES, {0: marker}),
            patch.object(va, "compiled_touch", return_value=lambda slot: va.ROUTES[slot].add_(1)),
        ):
            gc.freeze()
            try:
                self.w.stage()
                checks, staged = self.w._deferred
                self.assertNotIn("old", checks[0].__code__.co_freevars)
                self.assertTrue(all(v is not mod.muls_add_triton for _, _, v in staged[0].changes))
                with self.assertRaisesRegex(EscapedReferenceError, "refcount=5, expected=4, aliases=1"):
                    self.w._activate_bindings()
                hidden.clear()
                self.w._activate_bindings()
                with HookStack() as stack:
                    self.w.patch_target(stack, (3,))
                    self.assertIs(mod.muls_add_triton, caller.alias)
                    self.assertEqual(caller.alias(5), (5, 2))
                    self.assertEqual(marker.value, 1)
                self.assertIs(mod.muls_add_triton, caller.alias)
                self.assertEqual(caller.alias(5), (5, 2))
                self.w.binder.finish("x", False)
                self.assertEqual(caller.alias(5), (5, 1))
            finally:
                gc.unfreeze()

    async def test_dynamo_reset_then_strict_scan_and_draft_rebind(self):
        mod = ModuleType("vllm.test_norm")
        src = "class Norm:\n    def forward_oot(self): return 1"
        exec(src, vars(mod))
        draft = mod.Norm()
        draft._forward_method = draft.forward_oot
        self.runner.speculator.model = NS(modules=lambda: [draft])
        held = [mod.Norm.forward_oot]
        self.w.plan = NS(
            rollback=False,
            requires_compiler_invalidation=True,
            recapture_decode_graph=True,
            affected_symbols=("vllm.test_norm.Norm.forward_oot",),
            recapture_clean_graph=False,
            deleted_members=(),
        )
        self.w.intent = replace(
            self.intent,
            slots={},
            modules=(ModulePatch(mod.__name__, "norm.py", src, src.replace("1", "2")),),
        )
        self.w.manifest = {"kind": "apply"}
        self.w._active_tx_id = "x"
        self.w.native_meta = ()
        self.torch._dynamo = NS(reset=Mock())
        with patch.dict(sys.modules, {mod.__name__: mod}):
            self.w.stage()
            self.torch._dynamo.reset.assert_not_called()
            self.assertEqual(draft._forward_method(), 1)
            self.w.buckets = ()
            self.w.target = "candidate"
            self.w.hook = Mock()
            self.w.hook.verify_recompiled.return_value = (True, NS(aot_artifacts_loaded_delta=0))

            def invalidate(*args, after_reset):
                self.torch._dynamo.reset()
                after_reset()

            self.w.hook.invalidate_regions.side_effect = invalidate
            with self.assertRaises(EscapedReferenceError):
                self.w.build()
            self.assertEqual(draft._forward_method(), 1)
            self.torch._dynamo.reset.side_effect = held.clear
            self.w.build()
            self.assertEqual(draft._forward_method(), 2)
            self.w.binder.finish("x", False)
            self.assertEqual(draft._forward_method(), 1)

    async def test_wake_recaptures_in_config_pool_and_gc_scope(self):
        from vllm_ascend_hotswap.adapters.runtime import SleepExtension

        worker = SleepExtension()
        worker._hybridrsi = self.w
        worker.model_runner = self.runner
        worker.vllm_config = self.cfg
        worker._vahs_weights = ()
        self.boot.graphs.clear()
        self.w.banks.suspended_for_sleep = True

        def capture():
            self.assertFalse(gc.isenabled())
            self.assertIs(self.boot.pool, Platform._global_graph_pool)
            self.assertIn("sfa_params", vars(self.backend._graph_params))
            self.boot.graphs[DESC] = Graph()

        self.runner.capture_model = capture
        config = Mock(side_effect=lambda cfg: nullcontext())
        with (
            patch.object(sys.modules["vllm.config"], "set_current_vllm_config", config),
            patch.dict(sys.modules, torch_npu=NS()),
        ):
            self.assertTrue(worker.vahs_wake_verify())
        config.assert_called_once_with(self.cfg)
        self.freeze.assert_called_once()
        self.assertFalse(self.w.banks.suspended_for_sleep)
        self.assertEqual(self.w.boot_map, va.graph_identity_map(self.boot.graphs.items()))


class Hardening(unittest.TestCase):
    def test_default_startup_is_dormant(self):
        import runpy
        from unittest.mock import patch

        with patch.dict(os.environ, {}, clear=True):
            finders = list(sys.meta_path)
            with patch("vllm_ascend_hotswap.platform_hooks.install") as install:
                runpy.run_path(str(Path(va.__file__).parents[2] / "sitecustomize.py"))
            install.assert_not_called()
            self.assertEqual(sys.meta_path, finders)
            self.assertFalse(os.environ)

    def test_all_descriptors_contribute_to_bucket_identity(self):
        from vllm_ascend_hotswap.core.graph_bank import graph_identity_map

        other = replace(DESC, uniform_query_len=2)
        a, b, c = Graph(), Graph(), Graph()
        original = graph_identity_map([(DESC, a), (other, b)])
        self.assertEqual(original, graph_identity_map([(other, b), (DESC, a)]))
        self.assertNotEqual(original, graph_identity_map([(DESC, c), (other, b)]))

    def test_w8a8_edges_and_broken_quant_path(self):
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph

        def node(target, *args):
            return NS(target=target, args=args, users=[], format_node=lambda: target)

        nodes = []
        for norm, consumer in [("add_rms_norm_bias", "quantize"), ("npu_rms_norm", "rotary")]:
            for index in range(128):
                if consumer == "rotary":
                    if index % 2 == 0:
                        split = node("split")
                        nodes.append(split)
                    branch = node("getitem", split, index % 2)
                    nodes.insert(len(nodes) - index % 2, branch)
                    n = node(norm, branch)
                else:
                    n = node(norm)
                view = node("getitem", n, 0)
                q = node(consumer, view)
                n.users = [view]
                view.users = [q]
                if consumer == "rotary" and index % 2:
                    shared = nodes[-1]
                    shared.args += (view,)
                    view.users = [shared]
                    nodes[-1:-1] = [n, view]
                else:
                    nodes.extend((n, view, q))
        gm = NS(graph=NS(nodes=nodes))
        before, matches = _analyze_fx_graph(gm)
        self.assertEqual(
            matches,
            {
                "fusible_add_rmsnorm_quant_edges": 128,
                "fusible_qknorm_rope_edges": 128,
                "add_rmsnorm_quant_norms": 128,
                "qknorm_rope_norms": 128,
                "qknorm_rope_pairs": 64,
            },
        )
        mul = node("mul", nodes[1])
        nodes[1].users = [mul]
        mul.users = [nodes[2]]
        nodes.insert(2, mul)
        after, matches = _analyze_fx_graph(gm)
        self.assertNotEqual(before, after)
        self.assertEqual(matches["fusible_add_rmsnorm_quant_edges"], 127)

    def test_turbo_layout_change_forces_isolation(self):
        from vllm_ascend_hotswap.adapters.runtime import TurboCaMemGenerationHook
        from vllm_ascend_hotswap.core import WeightTensorDescriptor

        w = WeightTensorDescriptor("proj", (32, 64), "bf16", 2, 0, 4096, 4096, 1, (64, 1), "digest")
        backend = Mock(transport="ipc")
        hook = TurboCaMemGenerationHook(backend)
        for source, target, shared in [
            (w, w, True),
            (w, replace(w, nz_format=29), False),
            (replace(w, nz_format=29), w, False),
            (w, replace(w, weight_epoch=2), False),
        ]:
            backend.describe_weights.return_value = [target]
            hook.stage_generation({}, [source])
            self.assertEqual(backend.stage.call_args.kwargs["shared_weights"] is not None, shared)
        hook.retire_generation(1)
        backend.synchronize.assert_called_once()
        backend.retire.assert_called_once_with(1)

    def test_purity(self):
        for file in (Path(va.__file__).parents[1] / "core").glob("*.py"):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    self.assertLessEqual(node.level, 1)
                    names = [] if node.level else [node.module]
                else:
                    continue
                for name in names:
                    self.assertIn(name.split(".")[0], sys.stdlib_module_names)

    def test_lease(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(assigned_devices("0,1,2,3,4,5,6,7"), tuple(range(8)))
            for bad in ("-1", "", "1,", "2,2", [True], None):
                with self.assertRaises(ValueError):
                    assigned_devices(bad)
            os.environ["VAHS_ALLOWED_DEVICES"] = "2,3"
            with self.assertRaises(ValueError):
                assigned_devices("1,2")

    def test_dp4(self):
        self.assertEqual(
            [
                rank_identity(
                    NS(tensor_parallel_size=1, data_parallel_size=4, data_parallel_rank=d), 0, range(4)
                )
                for d in range(4)
            ],
            [(d, 0, d) for d in range(4)],
        )

    def test_raw_identity(self):
        obj = NS(n=None)
        with self.assertRaises(ValueError), HookStack() as stack:
            stack.patch(obj, "n", 1)
            stack.patch(obj, "other", 2)
            raise ValueError()
        self.assertEqual(vars(obj), {"n": None})
        with self.assertRaises(RecoveryRequired):
            assert_post_tx_clean([(obj, "n", object())])

    def test_explicit_none(self):
        env = NS(VLLM_USE_AOT_COMPILE=None)
        with patch.dict(sys.modules, {"vllm.envs": env}):
            undo = _patch_vllm_envs({"VLLM_USE_AOT_COMPILE": ("0", False)})
            undo()
            self.assertEqual(vars(env), {"VLLM_USE_AOT_COMPILE": None})

    def test_deferred_referrers_and_unreachable_cycles(self):
        mod = ModuleType("fixture")
        src = "def f():return 1"
        exec(src, vars(mod))
        checks = []
        staged = stage_module_patch(
            mod,
            ModulePatch("fixture", "f.py", src, src.replace("1", "2")),
            deferred_checks=checks,
        )
        self.assertTrue(staged.changes)
        hidden = {"guard": mod.f}
        cell = (lambda fn: lambda: fn)(mod.f)
        with self.assertRaises(EscapedReferenceError) as exc:
            checks[0]()
        self.assertIs(exc.exception.server_untouched, False)
        self.assertIn("dict[guard]", str(exc.exception))
        self.assertIn("CellType", str(exc.exception))
        self.assertIn("refcount=5, expected=3, aliases=0, forwards=0", str(exc.exception))
        del cell
        hidden["cycle"] = hidden
        del hidden
        checks[0]()

    def test_frozen_invisible(self):
        mod = ModuleType("fixture")
        exec("def f():return 1", vars(mod))
        hidden = [mod.f]
        gc.freeze()
        try:
            self.assertFalse(any(r is hidden for r in gc.get_referrers(mod.f)))
            with self.assertRaises(EscapedReferenceError) as ctx:
                stage_module_patch(
                    mod, ModulePatch("fixture", "f.py", "def f():return 1", "def f():return 2")
                )
            self.assertTrue(ctx.exception.needs_cold_restart and ctx.exception.server_untouched)
            self.assertIn("refcount=4, expected=3, aliases=0, forwards=0", str(ctx.exception))
        finally:
            gc.unfreeze()

    def test_cross_module_alias_journal(self):
        a, b = ModuleType("vllm.fake"), ModuleType("vllm_ascend.fake")
        exec("def f():return 1", vars(a))
        old = id(a.f)
        b.alias = a.f
        with patch.dict(sys.modules, {a.__name__: a, b.__name__: b}):
            change = stage_module_patch(
                a,
                ModulePatch(a.__name__, "fake.py", "def f():return 1", "def f():return 2"),
                rebind_module_aliases=True,
            )
            binder = HotBinder()
            binder.prepare("a", [change])
            binder.activate("a")
            binder.finish("a", True, "v1")
            del change
            self.assertEqual(b.alias(), 2)
            b.late = a.f
            with self.assertRaises(EscapedReferenceError):
                binder.inverse("v1")
            del b.late
            binder.prepare("b", [binder.inverse("v1")])
            binder.activate("b")
            binder.finish("b", True)
            self.assertIs(a.f, b.alias)
            self.assertEqual(id(a.f), old)

    def test_l3(self):
        for mode, formats in [(1, []), (2, [2]), (0, [29])]:
            with self.assertRaises(ConsistencyError) as e:
                preflight_l3_sleep_check(mode, formats)
            self.assertTrue(e.exception.server_untouched)
        self.assertTrue(preflight_l3_sleep_check(0, [2]))
        self.assertTrue(preflight_l3_sleep_check(2, [29], tags=("kv_cache",)))

    def test_release_and_pool_value(self):
        pool = GraphBankPool("Base")
        for name in ("Base", "B"):
            pool.begin(name, name)
            params = NS(extra={99: 1})
            m = NS(graphs={}, intermediate_tensors=object())
            pool.validate(name, {DESC: Graph()}, tuple([1, 2]), manager=m, params=params)
            pool.commit(name, name)
        self.assertEqual(len(pool.pools), 1)
        pool.suspend_all_for_sleep()
        self.assertFalse(params.extra or pool.pools or pool.graphs)
        self.assertIsNone(m.intermediate_tensors)

    def test_nz_sampling(self):
        raw = Mock()
        raw.detach.return_value = raw
        raw.shape = (2, 2)
        raw.stride.return_value = (2, 1)
        from unittest.mock import MagicMock

        raw.to.return_value = MagicMock()
        raw.to.return_value.reshape.return_value.__getitem__.return_value.contiguous.return_value.view.return_value.numpy.return_value.tobytes.return_value = b"x"
        _sample_weights(NS(named_parameters=lambda: [("nz", raw)]), NS(uint8=0))
        raw.reshape.assert_not_called()
        raw.to.assert_called_once_with("cpu")

    def test_npu_noncontiguous_nz_c0_16_acl_memcpy_sampling(self):
        import ctypes

        backing = (ctypes.c_ubyte * 16)(*range(16))
        copied = []

        def fake_memcpy(dst, dst_len, src, count, kind):
            copied.append((dst_len, src, count, kind))
            ctypes.memmove(dst, src, count)
            return 0

        fake_acl = NS(rt=NS(memcpy=fake_memcpy))
        st = NS(nbytes=lambda: 16, data_ptr=lambda: ctypes.addressof(backing))
        raw = NS(
            device=NS(type="npu"),
            shape=(4, 4),
            dtype="torch.float8_e4m3fn",
            stride=lambda: (1, 4),
            storage_offset=lambda: 2,
            element_size=lambda: 1,
            numel=lambda: 16,
            data_ptr=lambda: ctypes.addressof(backing) + 2,
            untyped_storage=lambda: st,
            to=Mock(side_effect=AssertionError("must not call .to('cpu') on NPU NZ tensor")),
        )
        raw.detach = lambda: raw
        with patch.dict(sys.modules, {"acl": fake_acl, "torch_npu": NS(get_npu_format=lambda _: 37)}):
            digest1, ptrs1 = _sample_weights(NS(named_parameters=lambda: [("w", raw)]), NS(uint8=0))
            backing[2] = 99
            digest2, _ = _sample_weights(NS(named_parameters=lambda: [("w", raw)]), NS(uint8=0))
        self.assertEqual(ptrs1, [ctypes.addressof(backing) + 2])
        self.assertNotEqual(digest1, digest2)
        self.assertEqual(copied[0][2:], (14, 2))

    def test_compound_l2_l3_recompile_vote_accepted(self):
        from vllm_ascend_hotswap.core.tx import HotSwapTransactionController

        tx = HotSwapTransactionController.__new__(HotSwapTransactionController)
        tx.env = NS(manifest_digest="target_v1")
        plan = NS(
            effective_tier=3,
            requires_compiler_invalidation=True,
            affected_buckets=(3, 6),
        )
        rows = [
            NS(
                strategy="recompile_and_recapture",
                recaptured_buckets=(3, 6),
                resident_banks={"Base": "active"},
            )
        ]
        votes = tx._vote(rows, plan)
        self.assertEqual(len(votes), 1)

    def test_backend_strip(self):
        class Backend:
            def __call__(self, gm):
                raise ValueError

        old = Backend.__call__
        with (
            patch.dict(sys.modules, {"vllm.compilation.backends": NS(VllmBackend=Backend)}),
            self.assertRaises(ValueError),
            HookStack() as stack,
        ):
            ScopedVllmBackendObserver(None).attach(stack)
            Backend()(NS(graph=NS(nodes=[])))
        self.assertIs(Backend.__call__, old)


class Drain(unittest.IsolatedAsyncioTestCase):
    async def test_hold_and_drain(self):
        gate = Admission()

        async def app(*args):
            return 1

        gate.open.clear()
        request = asyncio.create_task(
            AdmissionMiddleware(app, gate)({"type": "http", "path": "/v1"}, None, None)
        )
        await asyncio.sleep(0)
        self.assertFalse(request.done())
        gate.open.set()
        self.assertEqual(await request, 1)

    async def test_negative_flush(self):
        async def call(*a):
            return [{"ok": True}] * 3 + [{"ok": False}]

        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3"):
            adapter = AsyncVllmAscendHotSwapAdapter(
                NS(engine_core=NS(call_utility_all_async=call)), Admission()
            )
        adapter.dp = 4
        with self.assertRaises(RecoveryRequired):
            await adapter.flush_cache()


class AuditInterfaces(unittest.IsolatedAsyncioTestCase):
    def test_hsb_pre_socket_bootstrap_and_rollback_reclaim(self):
        from vllm_ascend_hotswap.adapters import hsb_bridge as bridge
        from unittest.mock import AsyncMock, MagicMock

        events = []
        core = NS(call_utility=events.append)
        llm = NS(llm_engine=NS(engine_core=core))

        def generate(prompts, params, **kw):
            probs = {i: NS(rank=i, logprob=-float(i)) for i in range(1, 21)}
            return [
                NS(outputs=[NS(finish_reason="length", token_ids=[1] * params.max_tokens,
                               logprobs=[probs] * params.max_tokens if params.logprobs else None)])
                for _ in prompts
            ]

        llm.generate = generate
        link = NS(
            llm=llm, route="rpc", install=Mock(), last={}, utility=lambda route, op: events.append(op)
        )

        async def bootstrap():
            events.append("bootstrap")

        controller = NS(
            adapter=link,
            db=MagicMock(),
            _set=Mock(),
            bootstrap=bootstrap,
            pending=False,
            rollback=AsyncMock(return_value=NS(verdict=bridge.Verdict.HOT_VERIFIED)),
        )
        with (
            patch.dict(sys.modules, {"vllm": NS(LLM=Mock(return_value=llm), SamplingParams=NS)}),
            patch.object(bridge, "assigned_devices", return_value=(0, 1)),
            patch.object(bridge, "VllmAscendHotSwapAdapter", return_value=link),
            patch.object(bridge, "HotSwapTransactionController", return_value=controller),
            patch.object(bridge, "reclaim_memory", side_effect=lambda: events.append("host")),
        ):
            host = bridge.engine("model", ":memory:")
            numeric = link.probes[-1]["expected_top20"]
            self.assertEqual((len(numeric), len(numeric[0]), len(numeric[0][0])), (16, 16, 20))
            reclaim = ["host", "orsi_reclaim_host_memory", "reclaim"]
            self.assertEqual(events, ["observe_open", "observe_close", "bootstrap", *reclaim])
            link.install.assert_called_once_with(
                baseline_mode="marked_on_first_attach", evict_on_rollback=True
            )
            for task in ("BB02", "BB07"):
                events.clear()
                host.head = "candidate"
                host.operation = dict(task_id=task, intent={"token_id": 2})
                request = dict(
                    task_id=task, tx_id=task, base=host.head, target="Base", operation="rollback"
                )
                self.assertEqual(asyncio.run(host.handle(request))["status"], "restored")
                self.assertEqual(events, reclaim)
            events.clear()
            host.head = "candidate"
            controller.rollback.side_effect = RuntimeError("failed rollback")
            with self.assertRaisesRegex(RuntimeError, "failed rollback"):
                asyncio.run(host.handle(dict(request, tx_id="failure")))
            self.assertEqual(events, reclaim)

    def test_already_built_fastapi_stack(self):
        import subprocess

        python = Path(__file__).resolve().parents[1] / ".venv/bin/python"
        code = """
from fastapi import FastAPI
from vllm_ascend_hotswap.cli import attach_control, AdmissionMiddleware
app = FastAPI()
app.middleware_stack = original = app.build_middleware_stack()
assert attach_control(app) is app
assert app.middleware_stack is not original
layer = app.middleware_stack
while not isinstance(layer, AdmissionMiddleware):
    layer = layer.app
assert layer.gate.open.is_set()
assert any(r.path == '/orsi/control' for r in app.routes)
"""
        subprocess.run(
            [str(python) if python.exists() else sys.executable, "-c", code],
            env={**os.environ, "VAHS_CONTROL_TOKEN": "test", "VAHS_CMD_DIR": ""},
            check=True,
        )

    def test_spec_decode_token_subset_and_request_precedence(self):
        descs = [NS(num_tokens=n * 3, num_reqs=n) for n in (1, 2, 3)]
        manager = NS(_decode_descs={0: descs}, _capture_descs={"FULL": descs}, capture_sizes=[3, 6, 9])
        controller = va.VllmRuntimeController(
            NS(model_runner=NS(cudagraph_manager=manager), vllm_config=NS())
        )
        boot = controller.snapshot()
        self.assertEqual(boot["cuda_graph_bs"], [1, 2, 3])
        for sizes, reqs, tokens in (([3], [3], [9]), ([3, 6], [1, 2], [3, 6]), ([2], [2], [6])):
            self.assertTrue(controller.reconfigure({"cuda_graph_bs": sizes}))
            self.assertEqual(controller.snapshot()["cuda_graph_bs"], reqs)
            self.assertEqual(manager.capture_sizes, tokens)
        for sizes in ([3, 6, 9], [1, 6], [6, 6], [True], [12]):
            self.assertFalse(controller.reconfigure({"cuda_graph_bs": sizes}))
        controller.restore(boot)
        self.assertEqual(manager.capture_sizes, [3, 6, 9])
        del manager._decode_descs
        capture_only = va.VllmRuntimeController(
            NS(model_runner=NS(cudagraph_manager=manager), vllm_config=NS())
        )
        self.assertEqual(capture_only.boot_sizes, [1, 2, 3])
        self.assertTrue(capture_only.reconfigure({"cuda_graph_bs": [6]}))
        self.assertEqual(capture_only.snapshot()["cuda_graph_bs"], [2])
        self.assertEqual(manager.capture_sizes, [6])

    def test_full_decode_only_tables_and_live_snapshot(self):
        from vllm_ascend_hotswap.adapters.runtime import VllmRuntimeController

        key = (1, 0, 0)
        one, two, four = descs = [NS(num_tokens=n * 2, num_reqs=n) for n in (1, 2, 4)]
        manager = NS(
            _decode_descs={key: [one, one, two, four, four]},
            _candidates={},
            _capture_descs={"FULL": descs},
            capture_sizes=[1, 2, 4],
        )
        controller = VllmRuntimeController(
            NS(model_runner=NS(cudagraph_manager=manager), vllm_config=NS())
        )
        boot = controller.snapshot()
        self.assertIsNone(controller.candidates)
        self.assertEqual(len(controller.decode_descs[key]), 3)
        self.assertTrue(controller.reconfigure({"cuda_graph_bs": [1, 2]}))
        table = manager._decode_descs[key]
        self.assertEqual(table, [one, one, two])
        self.assertIsNone(table[4] if 4 < len(table) else None)
        self.assertEqual(manager.capture_sizes, [2, 4])
        self.assertEqual(manager._capture_descs["FULL"], [one, two])
        table.pop()
        self.assertEqual(controller.snapshot()["cuda_graph_bs"], [1])
        shadow = NS(capture_sizes=[])
        controller.bind_manager(shadow, boot=True)
        self.assertEqual(shadow._capture_descs["FULL"], descs)
        controller.restore(boot)
        self.assertEqual(manager._decode_descs[key], [one, one, two, four, four])
        self.assertEqual(controller.snapshot(), boot)

    def test_telemetry_retry_and_atomic_failure(self):
        import subprocess
        from vllm_ascend_hotswap.adapters import hsb_bridge as bridge

        def query(cards, mode):
            return ({105: {"5": 19}}, ["5"]) if mode == "proc" else ({}, [])

        timeout = subprocess.TimeoutExpired("npu-smi", 10)
        with (
            patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "4,5"}, clear=True),
            patch.dict(sys.modules, {"hsb": NS(observer=NS(_query=query))}),
            patch.object(bridge.time, "sleep") as sleep,
            patch.object(bridge.subprocess, "check_output") as run,
        ):
            for sample in (
                "NPU ID: 4\nChip ID: 0\nProcess ID: 104\nProcess id in container: 7\nProcess Memory Usage (MiB): 42",
                "| 4 0 | 104 | worker | 42 MiB | 7 |",
            ):
                run.side_effect = [timeout, sample]
                result, raw = bridge.scoped_npu([4, 5])
                self.assertEqual(result[("container", 7)], {"4.0": 42})
                self.assertEqual(result[105], {"5": 19})
                self.assertEqual(raw, ["5", sample])
                for call in run.call_args_list:
                    self.assertEqual(call.args[0], ["npu-smi", "info", "-t", "proc-mem", "-i", "4"])
                    self.assertEqual(call.kwargs["timeout"], 10)
            sleep.reset_mock()
            run.side_effect = timeout
            self.assertEqual(bridge.scoped_npu([4, 5]), ({}, []))
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [0.3, 0.5, 0.8, 1.0])

    def test_public_exports_are_lazy(self):
        import subprocess

        code = """
import sys
import vllm_ascend_hotswap as v
assert "vllm_ascend_hotswap.adapters.vllm_ascend" not in sys.modules
from vllm_ascend_hotswap import adapters as a
assert v.VllmAscendWorkerExtension is v.HybridRsiVllmExtension is v.V2HotSwapWorkerExtension
assert v.EscapedReferenceError and v.NativeArtifactVerifier and callable(v.reverse_intent) and callable(v.cold_verify)
for name in ('VllmAscendHotSwapAdapter','AsyncVllmAscendHotSwapAdapter','VllmWorker','NativeCompilerCacheHook','ScopedVllmBackendObserver','TurboCaMemGenerationHook','VllmRuntimeController','preflight_l3_sleep_check','capture_weight_descriptors','can_share_cross_process_ipc','compute_runtime_abi_tag','hsb_bridge'):
    assert getattr(a,name)
assert not {'torch','torch_npu','vllm','fastapi'}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-S", "-c", code], check=True)

    def test_empty_allowlist_and_legacy_assignment(self):
        with patch.dict(
            os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "4", "VAHS_ALLOWED_DEVICES": ""}, clear=True
        ):
            self.assertEqual(assigned_devices(), (4,))
            os.environ["RSI_ALLOWED_CARDS"] = "3,4"
            del os.environ["ASCEND_RT_VISIBLE_DEVICES"]
            self.assertEqual(assigned_devices(), (3, 4))
            with self.assertRaises(ValueError):
                assigned_devices("2")

    def test_hsb_gb11_monotonic_only(self):
        from vllm_ascend_hotswap.adapters.hsb_bridge import stable_memory

        self.assertFalse(stable_memory(100, 103, 106, 109))
        self.assertTrue(stable_memory(100, 103, 106, 108))
        self.assertTrue(stable_memory(100, 103, 117, 109))
        self.assertFalse(stable_memory(100, 103, 117, 400))

    async def test_http_empty_ledger_env_aliases_and_diagnostics(self):
        import tempfile
        from vllm_ascend_hotswap.cli import attach_control

        extension = va.HybridRsiVllmExtension()
        self.assertIs(extension.hotswap_control.__func__, extension.hybridrsi_control.__func__)

        async def call(method, *args):
            name, timeout, params, kwargs = args
            return [[getattr(extension, name)(*params, **kwargs)]]

        core = NS(call_utility_all_async=call)
        client = NS(engine_core=core)
        app = NS(state=NS(engine_client=client), add_api_route=Mock(), add_middleware=Mock())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                VAHS_CONTROL_TOKEN="v2",
                OPEN_RSI_CONTROL_TOKEN="old",
                VAHS_CMD_DIR=tmp,
                VAHS_ENGINE_GENERATION="g",
            ),
        ):
            Path(tmp, "vahs.sqlite").touch()
            attach_control(app)
            endpoint = app.add_api_route.call_args.args[1]

            async def payload():
                return body

            for body in (
                dict(action="check_cleanliness"),
                dict(action="hotswap_control", op="rss_anatomy"),
                dict(action="rss_anatomy"),
            ):
                result = await endpoint(NS(app=app, headers={"authorization": "Bearer v2"}, json=payload))
                self.assertTrue(result["ok"])
            self.assertTrue(
                {"smaps_rollup", "mallinfo2", "gc_objects_count", "fd_count", "maps_count"}
                <= result["results"][0].keys()
            )
            sync = va.VllmAscendHotSwapAdapter(
                NS(
                    collective_rpc=lambda method, args, kwargs, timeout: [
                        getattr(extension, method)(*args, **kwargs)
                    ]
                ),
                [0],
                generate=None,
            )
            self.assertTrue(sync.check_cleanliness()[0]["clean"])
            self.assertGreater(sync.rss_anatomy()[0]["gc_objects_count"], 0)
            link = AsyncVllmAscendHotSwapAdapter(client, Admission())
            self.assertTrue((await link.check_cleanliness())[0]["clean"])
            self.assertEqual((await link.rss_anatomy())[0]["pid"], os.getpid())
            from vllm_ascend_hotswap.adapters.attach import setting

            self.assertEqual(setting("ENGINE_GENERATION"), "g")

    async def test_api_without_card_env_wire_kwargs_and_optional_reclaim(self):
        from vllm_ascend_hotswap.core import FencedError

        calls = []

        async def call(method, *args):
            calls.append((method, args))
            if method == "orsi_reclaim_host_memory":
                raise AttributeError(method)
            return [[True] for _ in range(4)]

        with patch.dict(os.environ, {}, clear=True):
            pc = NS(data_parallel_size=4, tensor_parallel_size=1)
            link = AsyncVllmAscendHotSwapAdapter(
                NS(engine_core=NS(call_utility_all_async=call), vllm_config=NS(parallel_config=pc)),
                Admission(),
            )
        self.assertEqual(link.ranks, frozenset(range(4)))
        await link.rpc("install", meta=DESC)
        self.assertIsInstance(calls[-1][1][-1]["meta"], dict)
        with self.assertLogs(level="WARNING"):
            await link.resume("env")
        with self.assertRaises(FencedError):
            await link.transition(NS(manifest_digest="a"), "activate", "Base", "b")
        self.assertEqual(len(calls), 3)

    async def test_engine_scheduler_mirrors_commit_and_reverts_on_abort(self):
        from vllm_ascend_hotswap.platform_hooks import _patch_engine_core_module

        class Engine:
            pass

        _patch_engine_core_module(NS(EngineCore=Engine))
        core = Engine()
        cfg = NS(max_num_seqs=16, max_num_batched_tokens=128, max_num_scheduled_tokens=None)
        core.scheduler = NS(scheduler_config=cfg, max_num_running_reqs=16, max_num_scheduled_tokens=128)

        async def call(method, *args):
            return [getattr(core, method)(*args)]

        core.call_utility_all_async = call
        link = AsyncVllmAscendHotSwapAdapter(NS(engine_core=core), Admission())
        env = NS(tx_id="id")
        rows = [NS(error=None, post_apply_witness=NS(runtime_readback={"max_num_seqs": 8}))]
        await link._scheduler_transition(env, "activate", rows)
        self.assertEqual(core.scheduler.max_num_running_reqs, 8)
        await link._scheduler_transition(env, "abort", [])
        self.assertEqual(core.scheduler.max_num_running_reqs, 16)
        await link._scheduler_transition(env, "activate", rows)
        await link._scheduler_transition(env, "commit", [])
        self.assertEqual(cfg.max_num_seqs, 8)
        self.assertEqual(core._orsi_sched_history, [])
        rows[0].post_apply_witness.runtime_readback = {"max_num_scheduled_tokens": 64}
        await link._scheduler_transition(env, "activate", rows)
        await link._scheduler_transition(env, "commit", [])
        rows[0].post_apply_witness.runtime_readback = {"max_num_scheduled_tokens": None}
        await link._scheduler_transition(env, "activate", rows)
        await link._scheduler_transition(env, "commit", [])
        self.assertIsNone(cfg.max_num_scheduled_tokens)
        self.assertEqual(core.scheduler.max_num_scheduled_tokens, 128)

    def test_native_sleep_with_engine_or_core_readback(self):
        for on_core in (False, True):
            engine = NS(engine_core=NS())
            owner = engine.engine_core if on_core else engine
            owner.is_sleeping = Mock(side_effect=[True, False, False])
            llm = NS(
                llm_engine=engine,
                sleep=Mock(return_value=None),
                wake_up=Mock(return_value=None),
                collective_rpc=Mock(side_effect=AssertionError("unexpected worker RPC")),
            )
            link = va.VllmAscendHotSwapAdapter(llm, [0], generate=None)
            link._sleep_transition("sleep", True, level=2)
            link._sleep_transition("wake_up", False)
            llm.sleep.assert_called_once_with(level=2)
            llm.wake_up.assert_called_once_with()
            with self.assertRaisesRegex(RecoveryRequired, "sleep state mismatch"):
                link._sleep_transition("sleep", True)

    def test_none_sleep_wake_and_negative_readback(self):
        state = False
        bad = False

        def collect(op, **kw):
            nonlocal state
            if op in ("sleep", "wake_up"):
                state = op == "sleep"
                return [None]
            if op == "is_sleeping":
                return [not state if bad else state]
            return [True]

        link = va.VllmAscendHotSwapAdapter(NS(collective_rpc=collect), [0], generate=None)
        link.sleep(level=2)
        self.assertTrue(link.paused)
        link.wake_up()
        self.assertFalse(link.paused)
        bad = True
        with self.assertRaises(RecoveryRequired):
            link.sleep()
        self.assertTrue(link.paused)

    def test_sleep_mode_rl_and_level_two(self):
        from vllm_ascend_hotswap.adapters.runtime import SleepExtension

        worker = SleepExtension()
        model = NS(parameters=lambda: [], named_parameters=lambda: [])
        worker.model_runner = NS(get_model=lambda: model)
        worker.model_config = NS(enable_sleep_mode=False)
        cfg = NS(weight_nz_mode=0, rl_config=NS(enabled=False))
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": NS(),
                    "torch_npu": NS(),
                    "vllm_ascend.ascend_config": NS(get_ascend_config=lambda: cfg),
                },
            ),
            patch.dict(os.environ, VAHS_TURBO_ALLOW_NZ2="0"),
        ):
            self.assertTrue(worker.vahs_sleep_preflight(1)["server_untouched"])
            worker.model_config.enable_sleep_mode = True
            self.assertIs(worker.vahs_sleep_preflight(2), True)
            cfg.weight_nz_mode = 2
            self.assertFalse(worker.vahs_sleep_preflight(1)["ok"])
            cfg.rl_config.enabled = True
            self.assertIs(worker.vahs_sleep_preflight(1), True)
            self.assertFalse(worker.vahs_sleep_preflight(2)["ok"])
            cfg.rl_config.enabled = False
            os.environ["VAHS_TURBO_ALLOW_NZ2"] = "1"
            self.assertIs(worker.vahs_sleep_preflight(2), True)
            self.assertTrue(worker._vahs_nz2)

    def test_turbo_scoped_nz2_and_uninstall(self):
        import turbo_camem as turbo
        from vllm_ascend_hotswap.adapters.runtime import SleepExtension

        mod = ModuleType("vllm_ascend.worker.worker")
        mod.get_ascend_config = lambda: NS(weight_nz_mode=2, rl_config=NS(enabled=False))
        exec(
            "class NPUWorker:\n def wake_up(self,tags=None):return get_ascend_config().weight_nz_mode,get_ascend_config().weight_nz_mode",
            vars(mod),
        )
        old = mod.NPUWorker.wake_up
        extension = SleepExtension()
        extension._vahs_nz2 = True
        with (
            patch.dict(
                os.environ,
                VAHS_TURBO_ALLOW_NZ2="1",
                VAHS_TURBO_MAX_SHADOW_GB="3",
                OPEN_RSI_TURBO_MAX_SHADOW_GB="5",
            ),
            patch.dict(sys.modules, {mod.__name__: mod, "vllm_ascend.worker": NS(worker=mod)}),
        ):
            self.assertEqual(turbo._max_shadow_bytes(), 3 << 30)
            try:
                extension.vahs_wake_begin()
                self.assertEqual(mod.NPUWorker().wake_up(), (0, 2))
            finally:
                extension.vahs_wake_end()
            self.assertIs(mod.NPUWorker.wake_up, old)
            turbo._weight_digest = "test"
            turbo._ALLOC_LIFETIME_IDS[1, 2] = 1
            turbo.uninstall_turbo_camem_shadow(NS(CaMemAllocator=type("C", (), {})))
            self.assertIsNone(turbo._weight_digest)
            self.assertFalse(turbo._ALLOC_LIFETIME_IDS)

    def test_plan_b_mode3_observer_resets_and_renames_symbols_only(self):
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph

        class SymInt:
            def __init__(self, expr):
                self.expr = expr

            def __repr__(self):
                return self.expr

        class Backend:
            def __call__(self, gm):
                return gm

        def graph(a, b, touch=None, *, alpha=2, attr="weight", label="s2", change=False):
            nodes = []

            def node(op, target, *args, **kwargs):
                item = NS(op=op, target=target, args=args, kwargs=kwargs, users=[], meta={})
                nodes.append(item)
                return item

            def forward(t):
                return t + 1

            x = node("placeholder", "hidden_" + a)
            node("placeholder", a).meta["example_value"] = SymInt(a)
            node("placeholder", b).meta["example_value"] = SymInt(b)
            weight = node("get_attr", attr)
            expr = SymInt(f"2*{a} + {b}")
            result = node("call_function", forward, x, weight, expr, object(), alpha=alpha, label=label)
            if touch:
                result = node("call_function", touch, result)
            node("output", "output", (x if change else result,))
            return NS(graph=NS(nodes=nodes))

        clean = graph("s17", "s21")
        expected = _analyze_fx_graph(clean)[0]
        for target in (
            "vahs_witness::touch",
            "vahs_witness.touch.default",
            "torch.ops.vahs_witness.touch.default",
            "<OpOverload(op='vahs_witness.touch', overload='default')>",
            NS(_schema=NS(name="vahs_witness::touch", overload_name="")),
        ):
            self.assertNotEqual(_analyze_fx_graph(graph("s0", "s1", target))[0], expected)
        for different in (
            graph("s0", "s0"),
            graph("s0", "s1", alpha=3),
            graph("s0", "s1", attr="bias"),
            graph("s0", "s1", label="s3"),
            graph("s0", "s1", change=True),
            graph("s0", "s1", "vahs_witness.touch.other"),
            graph("s0", "s1", "aten.clone.default"),
        ):
            self.assertNotEqual(_analyze_fx_graph(different)[0], expected)

        runner = NS(vllm_config=NS(compilation_config=NS(mode=3, cache_dir=None)))
        observer = ScopedVllmBackendObserver(runner)
        hook = va.NativeCompilerCacheHook(runner, observer, ())
        hook.mode, hook.counters, hook.before, hook.aot_loaded_before = "3", {}, (0, 0), 0
        hook.last_invalidation = dict(wrappers_reset_count=1, aot_compile_disabled_count=1)
        hook._loaded = lambda: 0
        from vllm_ascend_hotswap.adapters.fingerprint import region

        boot = {"0": region("fx_ir", 0, "a" * 64)}
        observer.regions = boot.copy()
        results = []
        with patch.dict(sys.modules, {"vllm.compilation.backends": NS(VllmBackend=Backend)}):
            for gm in (graph("s0", "s1"), clean):
                prior = observer.regions.copy(), observer.matches.copy()
                with HookStack() as stack:
                    observer.attach(stack)
                    Backend()(gm)
                    ok, w = hook.verify_recompiled(boot)
                    self.assertTrue(ok)
                    self.assertEqual(w.backend_compilations_delta, 1)
                    results.append(w.compiler_artifact_digest_after)
                observer.restore(*prior)
                self.assertEqual(observer.regions, boot)
        self.assertEqual(results[0], results[1])

    def test_dynamic_fx_layout_and_renaming(self):
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph, validate_w8a8_fusions

        def graph(prefix, shape="transpose", with_witness=False):
            nodes = []

            def add(op, target, *args):
                node = NS(op=op, target=target, name=prefix + str(len(nodes)), users=[], args=args)
                nodes.append(node)
                if args:
                    args[0].users.append(node)
                return node

            x = add("placeholder", prefix + "data")
            final = add("call_function", "add_rms_norm_bias", x)
            out = add("call_function", "getitem", final, 0)
            if with_witness:
                out = add("call_function", "vahs_witness.touch.default", out)
            add("output", "output", out)
            for norm, end in [("add_rms_norm_bias", "quantize"), ("npu_rms_norm", "rotary")]:
                source = x
                if end == "rotary":
                    source = add("call_function", "getitem", add("call_function", "split", x), 0)
                n = add("call_function", norm, source)
                view = add("call_function", "getitem", n, 0)
                if end == "rotary":
                    for op in ("view", "reshape", shape, "contiguous"):
                        view = add("call_method", op, view)
                consumer = add("call_function", end, view)
                if end == "rotary":
                    k = add("call_function", "getitem", source.args[0], 1)
                    key = add("call_function", "getitem", add("call_function", norm, k), 0)
                    key.users.append(consumer)
                    consumer.args += (key,)
            return NS(graph=NS(nodes=nodes))

        first, matches = _analyze_fx_graph(graph("a", with_witness=True))
        self.assertNotEqual(_analyze_fx_graph(graph("b"))[0], first)
        with self.assertRaises(ConsistencyError):
            validate_w8a8_fusions(matches)
        validate_w8a8_fusions(_analyze_fx_graph(graph("a"))[1])
        for op in ("mul", "opaque", "add"):
            fingerprint, broken = _analyze_fx_graph(graph("a", op))
            self.assertNotEqual(first, fingerprint)
            with self.assertRaises(ConsistencyError):
                validate_w8a8_fusions(broken)
        with self.assertRaises(ConsistencyError):
            validate_w8a8_fusions({})

    def test_qwen32_w8a8_boundary_budget_and_broken_edges(self):
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph, validate_w8a8_fusions

        nodes = []

        def norm(target, *path, source=None):
            n = NS(target=target, args=() if source is None else (source,), users=[])
            view = NS(target="getitem", args=(n, 0), users=[])
            n.users = [view]
            nodes.extend([n, view])
            last = view
            for op in path:
                child = NS(target=op, args=(last,), users=[])
                last.users = [child]
                nodes.append(child)
                last = child
            return view

        add = "add_rms_norm_bias"
        qk = "npu_rms_norm"
        quant = [norm(add, "npu_quantize.default") for _ in range(127)]
        norm(add, "output")
        rotary = []
        for _ in range(64):
            split = NS(target="split", args=(), users=[])
            nodes.append(split)
            for idx in (0, 1):
                branch = NS(target="getitem", args=(split, idx), users=[])
                nodes.append(branch)
                rotary.append(norm(qk, "view", "aten._unsafe_view.default", "npu_rotary_mul", source=branch))
        for q, k in zip(rotary[::2], rotary[1::2]):
            q_view, k_view = q.users[0].users[0], k.users[0].users[0]
            shared = q_view.users[0]
            nodes[:] = [node for node in nodes if node is not k_view.users[0]]
            k_view.users = [shared]
            shared.args += (k_view,)
        norm(qk, "quantize")

        def counts():
            return _analyze_fx_graph(NS(graph=NS(nodes=nodes)))[1]

        result = counts()
        self.assertEqual((result["add_rmsnorm_quant_norms"], result["qknorm_rope_norms"]), (127, 128))
        self.assertEqual(
            (result["add_rmsnorm_quant_boundaries"], result["qknorm_rope_boundaries"]), (1, 1)
        )
        validate_w8a8_fusions(result)
        for view in (quant[0], rotary[0]):
            saved = view.users
            for op in ("mul", "vahs_witness.touch.default"):
                view.users = [NS(target=op, users=saved)]
                with self.assertRaises(ConsistencyError):
                    validate_w8a8_fusions(counts())
            view.users = saved
        norm(qk, "output")
        validate_w8a8_fusions(counts())
        norm(qk, "quantize")
        with self.assertRaises(ConsistencyError):
            validate_w8a8_fusions(counts())
        norm(add, "lm_head")
        self.assertEqual(counts()["add_rmsnorm_quant_boundaries"], 2)

    def test_observer_opaque_and_boot_fallbacks(self):
        class Optimized:
            def __call__(self):
                return 1

        for obj in (
            NS(_compiled_callable=Optimized()),
            NS(_compiled_bytecode=b"abc"),
            NS(compiled_codes=[Optimized.__call__.__code__]),
            NS(aot_compiled_fn=Optimized()),
            NS(_aot_compilation_path=__file__),
            NS(_compiled_callable=object()),
        ):
            obj.modules = lambda: []
            observer = ScopedVllmBackendObserver(NS(get_model=lambda: obj))
            first = observer()
            self.assertTrue(first["regions"])
            self.assertEqual(first, observer())
            self.assertEqual(first["compilations"], 0)
