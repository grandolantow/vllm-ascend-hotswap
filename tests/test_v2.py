"""End-to-end CPU transactions with real worker/controller and simulated graph execution."""

import ast
import asyncio
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import gc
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
        self.value = 0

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
        return [ProbeOutcome("p", 1, tokens, digest(tokens), digest(tokens), True, 0)]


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

    def worker(self, **kwargs):
        with (
            patch.object(Path, "read_text", return_value="(proc) " + "1 " * 24),
            patch.object(os, "readlink", return_value="ns"),
        ):
            return VllmWorker(NS(rank=0, model_runner=self.runner, vllm_config=self.cfg), **kwargs)

    def capture(self, runner, torch, **kw):
        self.max_pools = max(self.max_pools, len(self.w.banks.pools) + 1)
        if self.w.clean:
            self.assertTrue(self.captures[0].retired)
        self.attn.forward()
        graph = Graph(self.w.bucket_markers.get(1))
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

    async def test_clean_output_drift_aborts(self):
        self.link.fail_clean = True
        with self.assertRaisesRegex(WitnessRejectedError, "clean probe"):
            await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        self.assertIs(self.runner.cudagraph_manager, self.boot)
        self.assertFalse(self.tx.pending)
        self.assertTrue(all(g.retired for g in self.captures))
        self.clean()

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
                return self if not i else NS(item=lambda: 1)

        self.torch.zeros.side_effect = Buffer

        def run(x, marker):
            if marker:
                marker.add_(1)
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
            await self.tx.rollback()
            self.assertEqual(layer._forward_method(3), 3)
            self.assertEqual(id(layer._forward_method), original)
            load.assert_called_once()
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
            for _ in range(128):
                n = node(norm)
                view = node("getitem", n, 0)
                q = node(consumer, view)
                n.users = [view]
                view.users = [q]
                nodes.extend((n, view, q))
        gm = NS(graph=NS(nodes=nodes))
        before, matches = _analyze_fx_graph(gm)
        self.assertEqual(
            matches, {"fusible_add_rmsnorm_quant_edges": 128, "fusible_qknorm_rope_edges": 128}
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
