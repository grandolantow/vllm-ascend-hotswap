"""Offline checks for tie handling, compile-only state and launch policy."""

import os
from pathlib import Path
import sys
import tempfile
from threading import Lock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from tools.dual4_ds41_rsi import ring_manager
from tools.v2_950dt_verify import common
from vllm_ascend_hotswap.adapters import compiler, runtime
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.client import HotSwapClient
from vllm_ascend_hotswap.core.cold_verify import top20_metrics
from vllm_ascend_hotswap.core.graph_bank import Bank

if __package__:
    from . import test_wave1
else:
    import test_wave1


class TieTests(unittest.TestCase):
    row = [(i, -float(i + 1)) for i in range(20)]

    def compare(self, a, b, *, strict=True):
        return top20_metrics([[a]], [[b]], minimum=1, strict=strict)

    def test_exact_ties_and_cutoff(self):
        row = self.row.copy()
        row[3] = (3, -3.0)
        row[-1] = (19, -19.0)
        actual = row.copy()
        actual[2], actual[3] = actual[3], actual[2]
        for cutoff in (19, 40):
            actual[-1] = (cutoff, -19.0)
            result = self.compare(row, actual, strict=cutoff == 19)
            self.assertEqual(result["mean_kl"], 0)
            self.assertEqual(result["p99_abs_logprob_diff"], 0)
        with self.assertRaisesRegex(ValueError, "support or order mismatch"):
            self.compare(row, actual)
        for strict in (True, False):
            with self.assertRaisesRegex(ValueError, "support or order mismatch"):
                self.compare(self.row, self.row[:-1] + [(30, -20.0)], strict=strict)

    def test_reject_rank_one_even_when_tied(self):
        row = [(0, -2.0), *self.row[1:]]
        with self.assertRaisesRegex(ValueError, "support or order mismatch"):
            self.compare(row, [row[1], row[0], *row[2:]])

    def test_reject_non_ties_and_changed_strict_support(self):
        a = self.row
        for b in (
            [a[0], a[2], a[1], *a[3:]],
            [a[0], (2, -2.0), (1, -3.0), *a[3:]],
            [*a[:-2], (30, -19.0), a[-1]],
            [*a[:-1], (30, -20.000001)],
        ):
            with self.assertRaisesRegex(ValueError, "support or order mismatch"):
                self.compare(a, b)
        flat = [(i, -1.0) for i in range(20)]
        with self.assertRaisesRegex(ValueError, "support or order mismatch"):
            self.compare(flat, flat[:-1] + [(30, -1.0)])


class CompileTests(unittest.TestCase):
    def test_scoped_memo_and_sparse_side_table(self):
        f = test_wave1.Transactions()
        f.setUp()
        self.addCleanup(f.f.stack.close)
        self.addCleanup(f.tx.close)
        f.compiled()
        hook = f.worker.hook
        self.addCleanup(lambda: hook.build_cache.owner.cleanup())
        original = Mock(return_value=["out"])

        class SideTable:
            constant_args = {0: "boot"}
            lock = Lock()

            def add_constant_args(self, args):
                idx = len(self.constant_args)
                self.constant_args[idx] = args
                return idx

        side = SideTable()
        wrap = NS(identify_mutated_tensors=original, kernel_side_table=side)
        jit = NS(fn=lambda x: x, src="initial", hash=None)
        kernel = NS(fn=jit, configs=[NS(kwargs={"BLOCK": 16})])
        run = f.f.runner._dummy_run.side_effect

        def compile_graph(n):
            identify = wrap.identify_mutated_tensors
            self.assertIsNot(identify, original)
            out = type("FakeTensor", (), {"ndim": 2, "dtype": "bf16", "shape": (2, 4), "stride": lambda self: (4, 1), "device": "cpu"})()
            result = identify(kernel, {"out": out}, {})
            self.assertEqual(result, ["out"])
            result.clear()
            side.add_constant_args({"value": jit.src})
            run(n)

        f.f.runner._dummy_run.side_effect = compile_graph
        with patch.dict(sys.modules, {compiler._TRITON_WRAP: wrap}):
            banks = []
            for i in range(3):
                if i == 2:
                    f.worker.banks.release_bank(banks[0])
                    self.assertEqual(set(side.constant_args), {0, 2})
                    jit.src = "changed"
                bank = Bank(str(i))
                banks.append(bank)
                hook.invalidate_regions([str(i)], [])
                self.assertIs(wrap.identify_mutated_tensors, original)
                hook.attach_resources(bank)
                hook.commit(str(i))
                self.assertEqual(original.call_count, (1, 1, 2)[i])
            self.assertEqual(side.constant_args[2], {"value": "initial"})
            self.assertEqual(side.constant_args[1], {"value": "changed"})
            for bank in banks[1:]:
                f.worker.banks.release_bank(bank)
            jit.fn = lambda x: x + 1

            def fail(n):
                compile_graph(n)
                raise RuntimeError("compile failed")

            f.f.runner._dummy_run.side_effect = fail
            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                hook.invalidate_regions(["abort"], [])
            self.assertEqual(original.call_count, 3)
            self.assertIs(wrap.identify_mutated_tensors, original)
            self.assertEqual(side.constant_args, {0: "boot"})

    def test_metadata_and_scalar_keys_bypass_and_bound(self):
        original = Mock(return_value=[])
        wrap = NS(identify_mutated_tensors=original)
        cache = {}
        jit = NS(fn=lambda: None)
        with HookStack() as stack:
            compiler._guard_triton(stack, wrap, cache)
            identify = wrap.identify_mutated_tensors
            for block in (16, 16, 32):
                sym = type("SymInt", (), {})()
                param = type("Parameter", (), {"ndim": 2, "dtype": "bf16", "shape": (2, 4), "stride": lambda self: (4, 1), "device": "cpu"})()
                identify(jit, {"x": 1, "n": sym, "w": param}, {"x": ("stable", ([block],))})
            self.assertEqual(original.call_count, 2)
            for _ in range(2):
                identify(jit, {"x": object()}, {})
                identify(jit, {}, {"x": object()})
            self.assertEqual(original.call_count, 6)
            for i in range(300):
                identify(jit, {"x": i}, {})
            self.assertEqual(len(cache), 256)

    def test_transient_diagnostics(self):
        tls = NS(traced_frame_infos=[object()])
        utils = NS(compilation_time_metrics={"compile": [1]})
        with patch.dict(
            sys.modules,
            {
                "torch._dynamo.eval_frame": NS(DynamoTLS=tls),
                "torch._dynamo.utils": utils,
            },
        ):
            compiler._prune_transient_compiler_caches()
        self.assertEqual(tls.traced_frame_infos, [])
        self.assertEqual(utils.compilation_time_metrics, {})

    def test_rss_reuses_mallinfo(self):
        with (
            patch.object(runtime.ctypes, "CDLL", side_effect=AssertionError),
            patch.object(runtime, "_mallinfo2", return_value=runtime.MallInfo(uordblks=42)),
        ):
            for _ in range(2):
                self.assertEqual(runtime.rss_anatomy()["mallinfo2"]["uordblks"], 42)


class LaunchTests(unittest.TestCase):
    def test_cache_limit_defaults_and_overrides(self):
        client = HotSwapClient(None, ranks=[0], mode="compat")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            for value in (None, "2048"):
                env = {}
                os.environ.pop("ACLNN_CACHE_LIMIT", None)
                if value:
                    env["ACLNN_CACHE_LIMIT"] = os.environ["ACLNN_CACHE_LIMIT"] = value
                expected = value or "128"
                launched = client.launch_env(env, root, "secret")
                self.assertEqual(launched["ACLNN_CACHE_LIMIT"], expected)
                for cmd in (
                    common.docker("test", [0], root, env, ["true"]),
                    ring_manager.plan(0, root)["docker"],
                ):
                    self.assertEqual(
                        [s for s in cmd if s.startswith("ACLNN_CACHE_LIMIT=")],
                        ["ACLNN_CACHE_LIMIT=" + expected],
                    )
