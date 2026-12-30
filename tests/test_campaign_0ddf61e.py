"""CPU-only reproductions of the full-model campaign failure paths."""

from collections import Counter
from contextlib import chdir
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.v2_950dt_verify import live, stock
from vllm_ascend_hotswap.adapters import capture, compiler, shadow_worker
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.adapters.numeric import excluded_window
from vllm_ascend_hotswap.core.graph_bank import GraphBankPool
from vllm_ascend_hotswap.core.types import BankState, ConsistencyError

if __package__:
    from . import test_v2 as fixtures
else:
    import test_v2 as fixtures


class Campaign(unittest.IsolatedAsyncioTestCase):
    async def test_post_capture_fusion_failure_aborts_stage(self):
        f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        build = f.w.build

        def broken():
            build()
            bank = f.w.banks.staged_banks[f.w._active_tx_id]
            self.assertEqual(bank.state, BankState.VALIDATED)
            compiler.validate_w8a8_fusions({"unclassified_norms": 1})

        with patch.object(f.w, "build", broken), self.assertRaisesRegex(ConsistencyError, "W8A8 edge"):
            await f.tx.stage(f.intent, restore_probes=fixtures.RESTORE_PROBES)
        self.assertFalse(f.tx.pending)
        self.assertFalse(f.tx.recovery_required)
        self.assertEqual(f.tx.head, "Base")
        self.assertEqual(f.w.banks.inventory(), {"Base": "active"})
        self.assertFalse(f.w.banks.staged_banks)
        self.assertIn("abort", f.link.ops)
        self.assertIn("resume", f.link.ops)
        f.clean()

    async def test_worker_reuses_evicted_event_on_next_capture(self):
        class Event:
            pass

        f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        f.npu.ExternalEvent = Event
        f.w = f.worker()
        f.link.workers = [f.w]
        captured = []

        def capture_with_event(runner, torch, **kwargs):
            result = f.capture(runner, torch, **kwargs)
            event = torch.npu.ExternalEvent()
            captured.append(event)
            f.captures[-1].tasks = [(event,)]
            return result

        with patch.object(fixtures.va, "_capture_model", capture_with_event):
            for _ in range(2):
                await f.tx.apply(f.intent)
                self.assertFalse(f.w._retired_external_events)
                self.assertIs(f.npu.ExternalEvent, Event)
                await f.tx.rollback()
                self.assertEqual(f.w.banks.inventory(), {"Base": "active"})
                self.assertEqual(f.w._retired_external_events, [captured[0]])
        self.assertEqual(len(captured), 2)
        self.assertIs(captured[0], captured[1])

    def test_isolated_stock_cann_only(self):
        root = "/usr/local/Ascend/"
        cann = root + "ascend-toolkit/latest/python/site-packages"
        raw = os.pathsep.join(
            (
                "",
                ".",
                "/suite",
                "../acl",
                os.getcwd(),
                root + "../suite",
                root + "vllm-ascend-hotswap",
                root + "suite",
                "/usr/local/AscendX",
                cann,
            )
        )
        with (
            patch.dict(os.environ, PYTHONPATH=raw, OPEN_RSI_A="1", VAHS_B="2", VLLM_PLUGINS="bad"),
            patch.object(subprocess, "Popen", side_effect=InterruptedError) as spawn,
            self.assertRaises(InterruptedError),
        ):
            live.stock(None)
        env = spawn.call_args.kwargs["env"]
        self.assertIn("-I", spawn.call_args.args[0])
        self.assertFalse({"PYTHONPATH", "OPEN_RSI_A", "VAHS_B", "VLLM_PLUGINS"} & env.keys())
        self.assertEqual(env["ASCEND_STOCK_PYTHONPATH"], str(Path(cann).resolve()))
        with patch.object(Path, "cwd", return_value=Path(cann)):
            self.assertEqual(list(stock.ascend_paths(cann)), [])
        with self.assertRaisesRegex(RuntimeError, "VAHS imported"):
            stock.clean()

    def test_top20_excluded_window(self):
        base = [dict(request=dict(batch=i)) for i in (1, 2, 4, 16)]
        base[-1]["expected_top20"] = []
        for repeats in (1, 3):
            rows = live.reduced_graph_probes(
                base, {"a": (1, 1), "b": (2, 2), "c": (4, 4)}, repeats=repeats
            )
            self.assertEqual(excluded_window(rows[-1]), ("c",))
            self.assertEqual([p["excluded_descriptor"] for p in rows[2:-1]], ["c"] * repeats)
            self.assertNotIn("excluded_descriptor", rows[-1])
            self.assertNotIn("excluded_probe", base[-1])

    async def test_warmup_requires_markerless_base_and_records_cold(self):
        s = object.__new__(live.Session)
        s.switch, s.rpc, s.logits, s.original, s.tp = AsyncMock(), Mock(), Mock(), "orig", 1
        rank = NS(version="Base", bank_states={"Base": "active"}, markerless=True)
        cold = [dict(pid=1, device="0", fd_count=3, allocated_mb=2, reserved_mb=10)]
        warm = [dict(cold[0], allocated_mb=2 + 512 / 2**20)]
        s.link = NS(memory=lambda: warm, snapshots=lambda: [(rank, None, None)])
        s.base = ("canary",)
        with (
            patch.object(live, "atomic") as write,
            patch.object(live.metrics, "difference", return_value=0),
        ):
            self.assertEqual(await s._warm_soak("change", cold), warm)
            write.assert_any_call("soak_cold.json", cold)
            self.assertEqual(s.switch.await_count, 2)
            warm[0]["allocated_mb"] += 512 / 2**20
            with self.assertRaisesRegex(RuntimeError, "allocator drift"):
                await s._warm_soak("change", cold)
            rank.bank_states["candidate"] = "validated"
            with self.assertRaisesRegex(RuntimeError, "retained"):
                await s._warm_soak("change", cold)


class ShadowContext(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            identity=dict(backend="vllm_ascend.compilation.compiler_interface.AscendCompiler"),
            factory_config=dict(
                additional_config=dict(ascend_compilation_config=dict(enable_npugraph_ex=True))
            ),
        )
        self.query = Mock(return_value=(None, 107002))
        self.modules = {
            "acl": NS(rt=NS(get_context=self.query)),
            "torch": NS(npu=NS(is_initialized=lambda: False)),
        }

    def test_context_exit_before_factory(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            chdir(directory),
            patch.dict(sys.modules, self.modules),
            patch.object(sys, "argv", ["shadow_worker", "cpu", directory]),
        ):
            Path("spec.json").write_text(json.dumps(self.spec))
            sys.modules.pop(shadow_worker.__name__)
            with self.assertRaises(SystemExit) as exit_status:
                runpy.run_module(shadow_worker.__name__, run_name="__main__")
            self.assertEqual(exit_status.exception.code, 42)
            self.assertIn("107002", Path("context-required").read_text())
            self.assertFalse(shadow_worker._npu_initialized())
            self.query.assert_called_once()

    def test_uninitialized_acl_and_accidental_device_open(self):
        with patch.dict(sys.modules, self.modules):
            self.query.return_value = (None, 100001)
            with self.assertRaisesRegex(RuntimeError, "100001") as exc:
                shadow_worker.compile_unit(self.spec, False)
            self.assertTrue(shadow_worker.needs_context(exc.exception))
            # AscendCompiler defaults enable_npugraph_ex=True when omitted from factory_config.
            default_spec = dict(
                identity=dict(backend="vllm_ascend.compilation.compiler_interface.AscendCompiler"),
                factory_config=dict(compilation_config=dict(mode=3), additional_config={}),
            )
            with self.assertRaisesRegex(RuntimeError, "100001") as exc:
                shadow_worker.compile_unit(default_spec, False)
            self.assertTrue(shadow_worker.needs_context(exc.exception))
            self.modules["torch"].npu.is_initialized = lambda: True
            with self.assertRaisesRegex(RuntimeError, "CPU shadow opened device") as exc:
                shadow_worker.compile_unit(self.spec, False)
            self.assertFalse(shadow_worker.needs_context(exc.exception))

    def test_cpu_factory_runs_for_mock_and_available_context(self):
        factory = Mock(side_effect=ValueError("reached factory"))
        self.modules.update(
            {
                "torch._subclasses.fake_tensor": NS(FakeTensorMode=HookStack),
                "cpu_factory": NS(build=factory),
            }
        )
        self.modules["torch"].distributed = NS(init_process_group=None, new_group=None)
        self.modules["torch"].load = None
        with (
            patch.dict(sys.modules, self.modules),
            patch.dict(os.environ, VAHS_SHADOW_FACTORY="cpu_factory:build"),
            patch.object(shadow_worker, "ScopedVllmBackendObserver"),
        ):
            for backend in ("cpu", "AscendCompiler"):
                self.spec["identity"]["backend"] = backend
                self.query.return_value = (123, 0)
                with self.assertRaisesRegex(ValueError, "reached factory"):
                    shadow_worker.compile_unit(self.spec, False)
            self.assertEqual(factory.call_count, 2)
            self.query.assert_called_once()


class CaptureResources(unittest.TestCase):
    def test_last_owner_event_reuse_and_borrowed_exclusion(self):
        class Event:
            def __init__(self, *args):
                pass

        events, log = [], []
        device = NS(ExternalEvent=Event, synchronize=lambda: log.append("sync"), empty_cache=lambda: None)

        def retire(graph):
            self.assertEqual(log[0], "sync")
            capture.retire_external_events(graph, events=events, event_type=Event)

        pool = GraphBankPool("Base", device=device, on_retire_graph=retire)
        stock_graph = NS(tasks=[Event()])
        pool.adopt_base(NS(graphs={1: stock_graph}), None, object())
        event = Event()
        graph = NS(tasks={1: [(NS(event=event), event)]}, reset=lambda: log.append("reset"))
        pool.begin("a", "A")
        pool.validate("a", {2: graph}, object(), share_from="Base")
        pool.commit("a", "A")
        pool.begin("b", "B")
        pool.validate("b", {3: NS(tasks=[])}, object(), share_from="A")
        pool.commit("b", "B")
        self.assertEqual(events, [])
        self.assertTrue(graph.tasks)
        log.clear()
        pool.commit("rollback", "Base", evict_version="B")
        self.assertEqual(events, [event])
        self.assertFalse(graph.tasks)
        pool.suspend_all_for_sleep()
        self.assertTrue(stock_graph.tasks)
        self.assertEqual(events, [event])
        with self.assertRaises(ValueError), HookStack() as stack:
            capture._reuse_external_events(stack, device, events)
            self.assertIsNot(device.ExternalEvent(1), event)
            self.assertIs(device.ExternalEvent(), event)
            self.assertIsNot(device.ExternalEvent(), event)
            raise ValueError
        self.assertIs(device.ExternalEvent, Event)

    def test_task_queue_restored_on_failure_and_skipped_on_wake(self):
        log = []
        ext = NS(_npu_get_task_queue_enable=lambda: 1, _npu_set_task_queue_enable=log.append)
        torch = NS(npu=NS(synchronize=lambda: log.append("sync")))
        runner = NS(
            capture_model=Mock(side_effect=ValueError("capture")), cudagraph_manager=NS(graphs={})
        )
        with patch.dict(sys.modules, torch_npu=NS(_C=ext)):
            with self.assertRaisesRegex(ValueError, "capture"):
                capture._capture_model(runner, torch, preserve_boot_freeze=False)
            self.assertEqual(log, ["sync", 0, "sync", 1])
            log.clear()
            runner.capture_model = lambda: log.append("capture")
            capture._capture_model(runner, torch, preserve_boot_freeze=False)
            self.assertEqual(log, ["sync", 0, "capture", "sync", 1])
            log.clear()
            capture._capture_model(runner, torch, wake=True)
            self.assertEqual(log, ["capture", "sync"])

    def test_acl_graph_proxies_and_patterns_retire_by_identity(self):
        acl = ModuleType(compiler._ACL_GRAPH_MODULE)
        patterns = ModuleType("npugraph_ex.patterns")
        exec("from functools import lru_cache\n@lru_cache()\ndef match(x): return x", vars(patterns))
        proxy = type("Proxy", (), {})
        table = acl._GLOBAL_SYM_EXPR_2_NODE_MAP = {"boot": object()}
        acl.s0 = proxy()
        with patch.dict(sys.modules, {acl.__name__: acl, patterns.__name__: patterns}):
            resources = compiler.CompileResources([], NS(utils=NS()), Counter())
            table["new"] = object()
            acl.s1, acl.s2, acl.s3 = proxy(), proxy(), 3
            patterns.match(1)
            resources.finish([])
            self.assertEqual(patterns.match.cache_info().currsize, 0)
            acl.s2 = proxy()
            bank = NS(release_hooks=[])
            resources.attach(bank)
            resources()
            self.assertIn("new", table)
            bank.release_hooks.pop()()
            self.assertEqual(set(table), {"boot"})
            self.assertNotIn("s1", vars(acl))
            self.assertTrue(acl.s0 and acl.s2 and acl.s3)
