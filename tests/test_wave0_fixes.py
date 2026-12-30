"""Offline regressions for the 950DT Wave 0 failures."""

import ast
import asyncio
from collections import defaultdict
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.v2_950dt_verify import generalized_cases as cases, probes, shadow_factory, suites
from vllm_ascend_hotswap import ConsistencyError, ModulePatch
from vllm_ascend_hotswap.adapters import compiler, control, vllm_ascend as va
from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph, validate_w8a8_fusions
from vllm_ascend_hotswap.adapters.compiler_bank import CompilerSnapshotBank
from vllm_ascend_hotswap.adapters.fingerprint import Semantic
from vllm_ascend_hotswap.adapters.shadow_compiler import fusion_edges, preflight
from vllm_ascend_hotswap.cli import attach_control
from vllm_ascend_hotswap.core.binding import rehome_globals
from vllm_ascend_hotswap.core.graph_bank import Bank
from vllm_ascend_hotswap.platform_hooks import _patch_engine_core_module

if __package__:
    from . import test_v2, test_wave1
else:
    import test_v2
    import test_wave1


class CompilerRetention(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        fixture = self.fixture = test_wave1.Transactions()
        fixture.setUp()
        self.addCleanup(fixture.f.stack.close)
        self.addCleanup(fixture.tx.close)
        fixture.compiled()
        self.addCleanup(lambda: fixture.worker.hook.build_cache.owner.cleanup())
        self.namespace = {"__compiled_fn_boot": object()}
        exec("def forward(): pass", self.namespace)
        fixture.wrapper.forward = self.namespace["forward"]
        self.registry = {}
        self.closures = {"boot": object()}
        self.metrics = {"boot": [1]}
        self.functions = {"boot": object()}
        self.lines = {"boot": object()}
        self.enterContext(patch.object(compiler, "linecache", NS(cache=self.lines)))
        dynamo = fixture.f.torch._dynamo
        dynamo.convert_frame = NS(_bytecode_hooks=self.registry)
        dynamo.guards = NS(_CLOSURE_VARS=self.closures)
        dynamo.utils.compilation_time_metrics = self.metrics
        dynamo.funcname_cache = NS(cache=self.functions)

        def register(wrapper):
            self.assertFalse(self.registry)
            key = fixture.count
            self.registry[key] = wrapper.forward
            wrapper._bytecode_hook_handle = NS(id=key, remove=lambda: self.registry.pop(key))

        register(fixture.wrapper)
        fixture.reset.side_effect = register
        run = fixture.f.runner._dummy_run.side_effect

        def compile_graph(n):
            run(n)
            key = str(fixture.count)
            for prefix in ("__compiled_fn_", "__resume_at_", "__builtins_dict___"):
                self.namespace[prefix + key] = object()
            for table in (self.lines, self.closures, self.functions, self.metrics):
                table[key] = object()
            self.metrics["boot"].append(2)

        fixture.f.runner._dummy_run.side_effect = compile_graph

    def check_keys(self, *resident):
        self.assertEqual(len(self.registry), 1)
        self.assertEqual(self.metrics, {"boot": [1]})
        self.assertEqual(set(self.functions), {"boot"})
        for table in (self.lines, self.closures):
            self.assertEqual(set(table), {"boot", *resident})
        self.assertIn("__compiled_fn_boot", self.namespace)
        for prefix in ("__compiled_fn_", "__resume_at_", "__builtins_dict___"):
            self.assertEqual(
                {
                    k.removeprefix(prefix)
                    for k in self.namespace
                    if k.startswith(prefix) and not k.endswith("boot")
                },
                set(resident),
            )

    def test_transient_caches_pruned_at_each_lifetime_boundary(self):
        from functools import cache

        printer = cache(lambda pattern: str(pattern))
        fake, seen, metrics = {}, set(), []
        modules = {
            "torch._subclasses.fake_tensor": NS(FakeTensorMode=NS(cache=fake)),
            "torch._inductor.pattern_matcher": NS(
                PatternPrettyPrinter=NS(run=printer), _seen_patterns=seen
            ),
            "torch._dynamo.utils": NS(clear_compilation_metrics=metrics.clear),
        }

        def populate():
            fake[1] = object()
            printer(object())
            seen.add(object())
            metrics.append(1)

        def cleared():
            self.assertFalse(fake or seen or metrics or printer.cache_info().currsize)

        hook = self.fixture.worker.hook
        with patch.dict(sys.modules, modules):
            populate()
            hook.invalidate_regions(["first"], [])
            cleared()
            bank = Bank("first")
            hook.attach_resources(bank)
            populate()
            hook.commit("first")
            cleared()
            populate()
            self.fixture.worker.banks.release_bank(bank)
            cleared()
            hook.invalidate_regions(["second"], [])
            populate()
            hook.restore()
            cleared()

    def test_cleanup_manager_does_not_delete_a_retired_global_twice(self):
        hook = self.fixture.worker.hook
        key = "__builtins_dict___1"
        other = {key: "foreign"}
        hooks = [
            NS(scope=self.namespace, name=key),
            NS(scope=other, name=key),
            NS(scope=self.namespace, name="__compiled_fn_boot"),
        ]
        manager = NS(instance=NS(values={42: hooks}), count=3)
        with patch.dict(sys.modules, {"torch._dynamo.utils": NS(CleanupManager=manager)}):
            hook.invalidate_regions(["first"], [])
            bank = Bank("first")
            hook.attach_resources(bank)
            hook.commit("first")
            self.assertEqual(len(hooks), 3)
            self.fixture.worker.banks.release_bank(bank)
            self.assertNotIn(key, self.namespace)
            self.assertEqual(len(hooks), 2)
            self.assertEqual(manager.count, 2)
            self.assertIs(hooks[0].scope, other)
            self.assertEqual(hooks[1].name, "__compiled_fn_boot")
            for cleanup in manager.instance.values[42]:
                del cleanup.scope[cleanup.name]

    def test_fx_compiler_patch_restored_on_commit_and_failed_first_import(self):
        class Compiler:
            def _get_compiled_gm(self):
                return 1

        module = "npugraph_ex.npu_fx_compiler"
        backend = NS(_NpuFxCompiler=Compiler)
        original = Compiler._get_compiled_gm
        hook = self.fixture.worker.hook
        dummy = self.fixture.f.runner._dummy_run
        run = dummy.side_effect

        def vendor_patch():
            original_get_compiled_gm = Compiler._get_compiled_gm

            def patched_get_compiled_gm(self):
                return original_get_compiled_gm(self) + 1

            Compiler._get_compiled_gm = patched_get_compiled_gm

        def compile_graph(n):
            run(n)
            sys.modules[module] = backend
            vendor_patch()
            vendor_patch()
            self.assertEqual(Compiler()._get_compiled_gm(), 3)
            if fail:
                raise RuntimeError("compiler failed")

        dummy.side_effect = compile_graph
        with patch.dict(sys.modules):
            sys.modules.pop(module, None)
            for fail in (True, False, False):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "compiler failed"):
                        hook.invalidate_regions(["first"], [])
                else:
                    hook.invalidate_regions(["first"], [])
                    hook.commit("first")
                self.assertIs(Compiler._get_compiled_gm, original)

    async def test_prewarms_evict_and_restore_base_without_dynamo(self):
        f = self.fixture
        for i in range(4):
            intent = replace(f.intent, slots={"attention@1": test_v2.SLOT + f"\nversion={i}"})
            await f.tx.prewarm(intent)
            self.check_keys(str(f.count))
            self.assertEqual(set(self.registry), {0})
        count = f.count
        result = await f.tx.apply(intent)
        self.check_keys(str(count))
        self.assertEqual(result.witness.ranks[0].compiler_witness.compiler_source, "snapshot_restore")
        rollback = await f.tx.rollback()
        self.assertEqual(rollback.witness.ranks[0].compiler_witness.compiler_source, "snapshot_restore")
        self.assertEqual((f.wrapper(), f.count), (b"base", count))
        self.check_keys()

    async def test_abort_and_shared_executable_lifetime(self):
        f = self.fixture
        f.worker.fault = "activate"
        with self.assertRaises(ConsistencyError):
            await f.tx.apply(f.intent)
        self.check_keys()
        self.assertEqual(set(self.registry), {0})
        await f.tx.apply(f.intent)
        key = str(f.count)
        self.check_keys(key)
        other = Bank("opaque")
        CompilerSnapshotBank.share_resources(f.worker.bank, other)
        await f.tx.rollback()
        self.check_keys(key)
        f.worker.banks.release_bank(other)
        self.check_keys()

    async def test_recompiled_bank_references_prior_key_and_preserves_replacements(self):
        f = self.fixture
        hook, pool = f.worker.hook, f.worker.banks
        first, second = Bank("first"), Bank("second")
        hook.invalidate_regions(["first"], [])
        hook.attach_resources(first)
        hook.commit("first")
        run = f.f.runner._dummy_run.side_effect

        def reuse(n):
            run(n)
            f.wrapper._compiled_bytecode = compile("__compiled_fn_1()", "<second>", "exec")

        f.f.runner._dummy_run.side_effect = reuse
        hook.invalidate_regions(["second"], [])
        hook.attach_resources(second)
        hook.commit("second")
        sentinel = self.namespace["__resume_at_1"] = object()
        pool.release_bank(first)
        self.assertIn("__compiled_fn_1", self.namespace)
        self.assertIs(self.namespace["__resume_at_1"], sentinel)
        self.assertNotIn("__builtins_dict___1", self.namespace)
        pool.release_bank(second)
        self.assertIs(self.namespace.pop("__resume_at_1"), sentinel)
        self.assertFalse(hook._key_owners)
        self.check_keys()

    async def test_compile_exception_restores_hook_and_keeps_foreign_globals(self):
        f = self.fixture
        run = f.f.runner._dummy_run.side_effect
        old = f.wrapper._bytecode_hook_handle

        def fail(n):
            run(n)
            self.namespace["unrelated"] = 123
            raise RuntimeError("dummy failed")

        f.f.runner._dummy_run.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "dummy failed"):
            f.worker.hook.invalidate_regions(["x"], [])
        self.assertEqual(self.namespace["unrelated"], 123)
        self.assertIs(f.wrapper._bytecode_hook_handle, old)
        self.assertEqual(set(self.registry), {0})
        self.check_keys()


NORM = """class AscendRMSNorm:
    def forward_oot(self, x, residual=None):
        if residual is None:
            return torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
        if enable_custom_op():
            return torch.ops._C_ascend.npu_add_rms_norm_bias(
                x, residual, self.weight, self.variance_epsilon)
        return torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
"""


class Candidates(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(
                probes, "source", return_value=(None, None, ModulePatch("norm", "norm.py", NORM, NORM))
            )
        )

    def run_norm(self, change, size, x, residual=None):
        kernel = Mock(return_value=(4, 5, 6))
        ns = dict(
            torch_npu=NS(npu_rms_norm=lambda x, *args: x),
            enable_custom_op=lambda: True,
            torch=NS(ops=NS(_C_ascend=NS(npu_add_rms_norm_bias=kernel))),
        )
        exec(change.new_source, ns)
        model = ns["AscendRMSNorm"]()
        model.hidden_size, model.weight, model.variance_epsilon = size, 1, 0
        return model.forward_oot(x, residual)

    def test_small_qk_norm_preserves_input(self):
        for norm in (True, "AscendRMSNorm"):
            change = suites.equivalent(0, norm)
            for size in (128, 256):
                x = object()
                self.assertIs(self.run_norm(change, size, x), x)
            self.assertEqual(self.run_norm(change, 4096, 3), 3)
            self.assertEqual(fusion_edges(ast.parse(NORM)), fusion_edges(ast.parse(change.new_source)))

    def test_live_fused_output_and_marker(self):
        for broken in (False, True):
            change = probes.fused_norm(broken)
            self.assertTrue(va.edited_fused_norm([change]))
            self.assertIn("torch_npu.npu_add_rms_norm(x, residual", change.new_source)
            self.assertEqual(self.run_norm(change, 4096, 2, 1), (8 if broken else 4, 5, 6))

    def test_fx_requires_both_direct_edges(self):
        def analyze(producer, consumer):
            nodes = []

            def add(target, *args):
                node = NS(target=target, args=args, users=[])
                nodes.append(node)
                if args:
                    args[0].users.append(node)
                return node

            x = add("getitem", add("aten.split_with_sizes.default"), 0)
            x = add(producer, add("view", x))
            rotary = add("rotary", add("getitem", add("npu_rms_norm", x), 0))
            k = add("getitem", add("aten.split_with_sizes.default"), 1)
            key = add("getitem", add("npu_rms_norm", k), 0)
            key.users.append(rotary)
            rotary.args += (key,)
            y = add("getitem", add("npu_add_rms_norm_bias"), 0)
            add("quantize", add(consumer, y))
            return _analyze_fx_graph(NS(graph=NS(nodes=nodes)))[1]

        validate_w8a8_fusions(analyze("reshape", "view"))
        for producer, consumer in (("mul", "view"), ("div", "view"), ("reshape", "mul")):
            matches = analyze(producer, consumer)
            self.assertEqual(matches["unclassified_norms"], 1)
            with self.assertRaisesRegex(ConsistencyError, "edge changed"):
                validate_w8a8_fusions(matches)

    def test_dso_subprocess_alone_hides_devices(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                **dict.fromkeys(cases.CACHE_KEYS, root),
                ASCEND_RT_VISIBLE_DEVICES="2",
                ASCEND_VISIBLE_DEVICES="2",
                TORCH_DEVICE_BACKEND_AUTOLOAD="1",
            ),
            patch.object(cases, "checkpoint", return_value="model"),
            patch.object(cases.subprocess, "run") as run,
        ):
            cases.execute(2, "unused")
            build, budget, *others = run.call_args_list
            self.assertNotIn("env", build.kwargs)
            self.assertIn("test_dso_budget_16", budget.args[0][-1])
            autoload = "TORCH_DEVICE_BACKEND_AUTOLOAD"
            self.assertEqual(budget.kwargs["env"][autoload], "0")
            self.assertEqual(os.environ[autoload], "1")
            self.assertTrue(all(call.kwargs["env"][autoload] == "1" for call in others))
            for name in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
                self.assertEqual(budget.kwargs["env"][name], "")
                self.assertEqual(os.environ[name], "2")
                self.assertTrue(all(call.kwargs["env"][name] == "2" for call in others))

    def test_deepseek_unfolded_candidate_or_disabled(self):
        cfg = dict(
            num_hidden_layers=8,
            n_routed_experts=4,
            kv_source_layer_ids=[1, 2, 7],
            candidate_source_layer_id=7,
        )
        for ratios, expected in (([0, 0, 2], 3), ([0, 1, 2], 1), ([0, 1, 1], 2)):
            reduced, _ = cases.reduced_config(dict(cfg, compress_ratios=ratios), True)
            self.assertEqual(reduced["candidate_source_layer_id"], expected)

    def test_triton_device_factory_binds_to_clone(self):
        class JITFunction:
            def __init__(self):
                self.fn = lambda: 1
                self.device_caches = defaultdict(self.create_binder)
                self.cache = defaultdict(list)

            def create_binder(self):
                self.ASTSource = object()
                return self.ASTSource

        original = JITFunction()
        original.cache[1].append("old")
        clone = rehome_globals(original, {}, {})
        self.assertIs(clone.device_caches[0], clone.ASTSource)
        self.assertFalse(hasattr(original, "ASTSource"))
        self.assertEqual(clone.cache[1], [])
        self.assertEqual(original.cache[1], ["old"])

    def test_triton_copied_namespace_survives_staging_teardown(self):
        for kind in ("JITFunction", "Autotuner", "Heuristics"):
            with self.subTest(kind=kind):
                stage = {"tl": "staged"}
                live = {"tl": "live"}
                exec("def kernel(): return tl", stage)
                original = type(kind, (), {})()
                original.fn = stage["kernel"]
                original.__globals__ = stage
                original.used_global_vals = {"tl": "staged"}
                original.hash = "stale"
                clone = rehome_globals(original, stage, live)
                stage.clear()
                self.assertIs(clone.__globals__, live)
                self.assertEqual(clone.__globals__["tl"], clone.fn())
                self.assertEqual(clone.used_global_vals, {})
                self.assertIsNone(clone.hash)
                self.assertEqual(original.used_global_vals, {"tl": "staged"})
                self.assertEqual(original.hash, "stale")

    def test_shadow_dispatcher_guard_allows_feature_check_only(self):
        f = test_v2.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        module = ModuleType("wave0_norm")
        exec(NORM, vars(module))

        def candidate(call):
            edit = ModulePatch(
                module.__name__,
                "norm.py",
                NORM,
                NORM.replace("enable_custom_op()", call + "()").replace(
                    "x, residual, self.weight", "x * 2, residual, self.weight"
                ),
            )
            return replace(f.intent, slots={}, modules=(edit,))

        with patch.dict(sys.modules, {module.__name__: module}):
            preflight(f.w, candidate("enable_custom_op"))
            for call in (
                "torch.library.define",
                "ops.register_kernel",
                "register_fake",
                "custom_op",
                "register_custom_op",
                "direct_register_custom_op",
                "ops.register_dispatch",
            ):
                with (
                    self.subTest(call=call),
                    self.assertRaisesRegex(ConsistencyError, "dispatcher registration"),
                ):
                    preflight(f.w, candidate(call))

    def test_shadow_dp_one_omits_only_external_load_balancing_flags(self):
        for dp in (1, 2):
            rank = dp - 1
            flags = {}

            class EngineArgs:
                def __init__(self, **kwargs):
                    flags.update(kwargs)

                def create_engine_config(self):
                    return NS(parallel_config=NS(tensor_parallel_size=2, world_size_across_dp=2 * dp))

            cfg = shadow_factory._parallel_config(
                EngineArgs, {}, dict(dp=dp, dp_rank=rank, rank=rank, tp=2)
            )
            self.assertEqual((flags["data_parallel_size"], flags["rank"]), (dp, rank))
            for key, value in dict(
                data_parallel_size_local=dp, data_parallel_rank=rank, data_parallel_rank_local=rank
            ).items():
                self.assertEqual(getattr(cfg.parallel_config, key), value)
                if dp == 1:
                    self.assertNotIn(key, flags)
                else:
                    self.assertEqual(flags[key], value)

    def test_process_group_fingerprint_uses_rank_and_size(self):
        group = type("ProcessGroup", (), {"__module__": "torch.distributed.distributed_c10d"})
        x = group()
        semantic = Semantic()
        self.assertEqual(semantic(x), ("ProcessGroup", "", None, None))
        x.group_name, x.rank, x.size = "ep", lambda: 1, lambda: 8
        self.assertEqual(semantic(x), ("ProcessGroup", "ep", 1, 8))
        with self.assertRaises(ConsistencyError):
            semantic(type("ProcessGroup", (), {"__module__": "torch.unrelated"})())

    def test_fullgraph_bytecode_after_marker_strip(self):
        # Isolate Dynamo registration and its process-wide caches from the mock workers.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0,'tests'); "
                "from test_wave0_fixes import replay_stripped_marker; replay_stripped_marker()",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
            check=True,
        )


def replay_stripped_marker():
    from types import FunctionType
    import torch
    from torch._dynamo.convert_frame import register_bytecode_hook
    from vllm_ascend_hotswap.adapters.hooks import HookStack
    from vllm_ascend_hotswap.adapters.markers import ROUTES, compiled_touch
    from vllm_ascend_hotswap.adapters.patching import MarkerInjector

    class AscendRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(3.0))

        def forward_oot(self, x, residual=None):
            return (x + residual) * self.weight

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = AscendRMSNorm()

        def forward(self, x):
            return self.norm.forward_oot(x, x)

    model, draft = Model(), Model()
    targets = NS(
        resolve=lambda _: (AscendRMSNorm, "forward_oot"),
        operator_groups=lambda _: [[("main", model.norm)], [("draft", draft.norm)]],
        representatives=lambda *a, **kw: (model.norm, draft.norm),
    )
    injector = MarkerInjector(targets, None, True, False, (), compiled_touch, lambda _: True)
    codes = []

    def record(old, new):
        if old is Model.forward.__code__:
            codes.append(new)

    hits = torch.zeros(1, dtype=torch.int64)
    with patch.dict(ROUTES, {0: hits}), torch.no_grad():
        with HookStack() as stack:
            stack.callback(register_bytecode_hook(record).remove)
            injector.patch_one(stack, "norm", 0)
            marked = AscendRMSNorm.forward_oot
            mark = dict(zip(marked.__code__.co_freevars, marked.__closure__))["mark"].cell_contents
            for fn in (marked, mark):
                assert not {"selected", "draft", "self"}.intersection(fn.__code__.co_freevars)
            compiled = torch.compile(model.forward, fullgraph=True, backend="eager")
            assert compiled(torch.tensor(2.0)).item() == 12
            del marked, mark, fn
        assert AscendRMSNorm.forward_oot.__closure__ is None
        assert len(codes) == 1
        compiler._prune_transient_compiler_caches()
        # Replay Dynamo's optimized bytecode directly, as the no-guards wrapper
        # does. Calling compiled() alone could silently recompile the plain method.
        replay = FunctionType(codes[0], Model.forward.__globals__)
        assert replay(model, torch.tensor(4.0)).item() == 24
        assert hits.item() == 2


class AdmissionAndScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_rollback_holds_http_through_inspection_and_reopens(self):
        controller = NS(trial=None, recovery_required=False)
        app = NS(
            state=NS(engine_client=NS(engine_core=NS()), vahs=controller),
            add_middleware=Mock(),
            add_api_route=Mock(),
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, VAHS_CONTROL_TOKEN="test", VAHS_CMD_DIR=root),
        ):
            attach_control(app)
            endpoint = app.add_api_route.call_args.args[1]
            gate = app.add_middleware.call_args.kwargs["gate"]
            request = NS(
                app=app,
                headers={"authorization": "Bearer test"},
                json=AsyncMock(return_value=dict(action="tx_rollback", probes=[1], restore_probes=[1])),
            )
            for reject in (False, True):
                entered, release = asyncio.Event(), asyncio.Event()

                async def rollback(**kwargs):
                    entered.set()
                    await release.wait()
                    if reject:
                        raise ConsistencyError("rejected")
                    return {"ok": True}

                controller.rollback = rollback
                task = asyncio.create_task(endpoint(request))
                await asyncio.wait_for(entered.wait(), 1)
                downstream = AsyncMock()
                http = asyncio.create_task(
                    control.AdmissionMiddleware(downstream, gate)(
                        {"type": "http", "path": "/generate"}, None, None
                    )
                )
                await asyncio.sleep(0)
                downstream.assert_not_awaited()
                self.assertTrue(gate.serial.locked())
                self.assertFalse(gate.open.is_set())
                release.set()
                self.assertEqual((await task)["ok"], not reject)
                await asyncio.wait_for(http, 1)
                downstream.assert_awaited_once()
                self.assertTrue(gate.open.is_set())

    async def test_only_mutations_close_admission(self):
        class Stop(Exception):
            pass

        gate = control.Admission()
        controller = Mock()
        app = NS(state=NS(vahs=controller))
        for action in (
            "apply",
            "rollback",
            "stage",
            "abort",
            "commit",
            "prewarm",
            "confirm_restart",
            "inspect",
            "plan",
            "prepare_next",
            "prepare_status",
            "cancel_prepare",
            "observe_start",
            "observe_stop",
            "status",
        ):
            with self.subTest(action=action):
                gate.open.set()
                fn = Mock if action == "status" else AsyncMock
                setattr(controller, "inspect" if action == "plan" else action, fn(side_effect=Stop))
                command = dict(
                    action="tx_" + action,
                    tx_id="x",
                    evidence_ref="y",
                    intent={},
                    probes=[1],
                    restore_probes=[1],
                )
                with (
                    patch("vllm_ascend_hotswap.core.types.parse_intent", return_value=NS()),
                    self.assertRaises(Stop),
                ):
                    async with gate.serial:
                        await control.transaction(app, gate, None, command, None)
                self.assertEqual(
                    gate.open.is_set(),
                    action
                    in (
                        "inspect",
                        "plan",
                        "prepare_next",
                        "prepare_status",
                        "cancel_prepare",
                        "observe_start",
                        "observe_stop",
                        "status",
                    ),
                )

    async def test_tier_two_module_and_scheduler_trial(self):
        f = test_v2.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)

        class Engine:
            pass

        _patch_engine_core_module(NS(EngineCore=Engine))
        engine = Engine()
        boot = dict(max_num_seqs=8, max_num_batched_tokens=4096, max_num_scheduled_tokens=4096)
        f.cfg.scheduler_config = NS(**boot)
        f.w.raw_worker.scheduler = NS(max_num_scheduled_tokens=4096)
        engine.scheduler = NS(
            scheduler_config=NS(**boot), max_num_running_reqs=8, max_num_scheduled_tokens=4096
        )
        calls = []

        async def utility(method, *args):
            calls.append(method)
            return [getattr(engine, method)(*args)]

        engine.call_utility_all_async = utility
        mirror = control.AsyncVllmAscendHotSwapAdapter(NS(engine_core=engine), control.Admission())
        transition = f.link.transition

        async def mirrored(env, op, *args, **kwargs):
            rows = await transition(env, op, *args, **kwargs)
            await mirror._scheduler_transition(env, op, rows)
            return rows

        f.link.transition = mirrored
        module = ModuleType("vllm.test_compound")
        src = "def op(x): return x + 1"
        exec(src, vars(module))
        edit = ModulePatch(module.__name__, "op.py", src, src.replace("1", "2"))
        intent = replace(
            f.intent, slots={}, modules=(edit,), launch_updates={"max_num_batched_tokens": 512}
        )

        def capture(*args, **kwargs):
            module.op(1)
            return f.capture(*args, **kwargs)

        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(va, "_capture_model", capture),
        ):
            for commit in (False, True):
                trial = await f.tx.stage(intent)
                self.assertEqual(f.w.plan.effective_tier, 2)
                self.assertEqual(module.op(1), 3)
                for config in (engine.scheduler.scheduler_config, f.cfg.scheduler_config):
                    self.assertEqual(
                        (config.max_num_batched_tokens, config.max_num_scheduled_tokens), (512, 512)
                    )
                if commit:
                    await f.tx.commit(trial["tx_id"], evidence_ref="offline")
                else:
                    await f.tx.abort(trial["tx_id"])
                for config in (engine.scheduler.scheduler_config, f.cfg.scheduler_config):
                    self.assertEqual(config.max_num_batched_tokens, 512 if commit else 4096)
                self.assertEqual(module.op(1), 3 if commit else 2)
                self.assertIsNone(mirror.scheduler_tx)
        self.assertEqual(
            calls, ["orsi_hot_sched", "orsi_revert_sched", "orsi_hot_sched", "orsi_commit_sched"]
        )
