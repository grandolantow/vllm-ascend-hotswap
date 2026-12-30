"""CPU contracts for the Ascend facade and independently importable adapters."""

import ast
import gc
import os
import subprocess
import sys
import unittest
from graphlib import TopologicalSorter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from vllm_ascend_hotswap.adapters import capture, compat, serial
from vllm_ascend_hotswap.adapters import vllm_ascend as va
from vllm_ascend_hotswap.core.graph_bank import GraphBankPool
from vllm_ascend_hotswap.core.types import ConsistencyError

ROOT = Path(__file__).resolve().parents[1]


class Decomposition(unittest.TestCase):
    def test_fresh_imports(self):
        script = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
name = sys.argv[2]
importlib.import_module(name)
forbidden = {"torch", "torch_npu", "triton", "vllm", "vllm_ascend"}
loaded = forbidden.intersection(key.partition(".")[0] for key in sys.modules)
assert not loaded, loaded
facade = "vllm_ascend_hotswap.adapters.vllm_ascend"
if name != facade:
    assert facade not in sys.modules, name
"""
        for leaf in (
            "",
            "runtime",
            "control",
            "compat",
            "shadow_worker",
            "serial",
            "capture",
            "vllm_ascend",
        ):
            name = "vllm_ascend_hotswap" + (".adapters." + leaf if leaf else "")
            with self.subTest(module=name):
                subprocess.run(
                    [sys.executable, "-I", "-S", "-B", "-c", script, str(ROOT), name], check=True
                )

    def test_adapter_import_graph(self):
        files = {p.stem: p for p in Path(va.__file__).parent.glob("*.py")}
        edges = {key: set() for key in files}
        for name, path in files.items():
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    targets = {node.module} if node.module else {a.name for a in node.names}
                    edges[name].update(targets & files.keys())
        self.assertCountEqual(TopologicalSorter(edges).static_order(), files)

    def test_facade(self):
        self.assertEqual(
            Path(va.__file__).resolve(), ROOT / "vllm_ascend_hotswap/adapters/vllm_ascend.py"
        )
        self.assertIs(va.VllmAscendAdapter, serial.VllmAscendHotSwapAdapter)
        self.assertIs(va._capture_model, capture._capture_model)
        extension = va.HybridRsiVllmExtension
        self.assertTrue(issubclass(compat.RSIWorkerExtension, extension))
        for alias in ("hotswap_control", "orsi_control", "rsi_graph"):
            self.assertIs(getattr(extension, alias), extension.hybridrsi_control)

    def test_resume_requires_suspension(self):
        pool = GraphBankPool("Base")
        pool.suspend_all_for_sleep()
        with self.assertRaises(ConsistencyError):
            pool.begin("wake", "Base")
        pool.resume_from_sleep()
        with self.assertRaises(ConsistencyError):
            pool.resume_from_sleep()
        self.assertEqual(pool.begin("wake", "Base").version, "Base")

    def test_freeze_guard_follows_facade_pid(self):
        original = capture._BOOT_HEAP_FROZEN_PID
        with (
            patch.object(va, "_BOOT_HEAP_FROZEN_PID", None),
            patch.object(gc, "collect"),
            patch.object(gc, "freeze") as freeze,
            patch.object(os, "getpid", side_effect=[101, 101, 102]),
        ):
            for _ in range(3):
                capture._freeze_boot_heap_once()
            self.assertEqual(freeze.call_count, 2)
            self.assertEqual(va._BOOT_HEAP_FROZEN_PID, 102)
        self.assertEqual(va._BOOT_HEAP_FROZEN_PID, original)

    def test_marker_and_decode_hooks_follow_facade(self):
        module = ModuleType("ascend_test_ops")
        module.op = original = lambda x: x + 1
        worker = object.__new__(va.VllmWorker)
        worker.runner = worker.binder = worker.model = None
        worker.plan = SimpleNamespace(requires_compiler_invalidation=True)
        worker.clean = False
        hits = []
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(va, "compiled_touch", return_value=hits.append),
            va.HookStack() as stack,
        ):
            worker._patch_one(stack, "ascend_test_ops.op", 3)
            self.assertEqual(module.op(1), 2)
            self.assertEqual(hits, [3])
        self.assertIs(module.op, original)
        worker.caps = SimpleNamespace(captured_buckets=(1,))
        worker.capture_window = False
        worker.python_calls = 0
        wrapped = worker.wrap(lambda: SimpleNamespace(shape=(1,)))
        with patch.object(va, "_decode_only", side_effect=[False, True]):
            wrapped()
            wrapped()
        self.assertEqual(worker.python_calls, 1)


class CaptureDispatch(unittest.IsolatedAsyncioTestCase):
    async def test_capture_hooks_can_change_after_worker_creation(self):
        if __package__:
            from . import test_v2 as fixtures
        else:
            import test_v2 as fixtures
        fixture = fixtures.Transactions()
        fixture.setUp()
        self.addCleanup(fixture.stack.close)
        self.addCleanup(fixture.tx.close)
        with (
            patch.object(va, "_capture_model", wraps=fixture.capture) as profile,
            patch.object(va, "_freeze_boot_heap_once") as freeze,
        ):
            result = await fixture.tx.apply(fixture.intent)
            self.assertTrue(result.witness.ok)
            profile.assert_called_once()
            freeze.assert_called_once()
            fixture.clean()
