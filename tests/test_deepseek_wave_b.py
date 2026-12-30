"""Offline reproductions of the dual DP4 DeepSeek serving paths."""

from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.dual4_ds41_rsi import ring_manager, run_ds_hw, worker
from tools.v2_950dt_verify import online, probes
from vllm_ascend_hotswap.adapters.compiler import _boot_region
from vllm_ascend_hotswap.adapters.control import AsyncVllmAscendHotSwapAdapter
from vllm_ascend_hotswap.adapters.numeric import speculation, spec_totals
from vllm_ascend_hotswap.adapters.vllm_ascend import first_input_norm
from vllm_ascend_hotswap.core.types import ConsistencyError
from vllm_ascend_hotswap.core.witness import numeric_coverage


class BootRegions(unittest.TestCase):
    def test_unused_destination_matches_bytecode(self):
        with TemporaryDirectory() as root:
            module = NS(_compiled_bytecode=b"base", aot_compiled_fn=None)
            expected = _boot_region(module, 2)
            self.assertEqual(expected["domain"], "boot_bytecode")
            for path in (Path(root), Path(root) / "rank_0_0/model"):
                module._aot_compilation_path = path
                self.assertEqual(_boot_region(module, 2), expected)
                module.was_aot_compile_fn_loaded_from_disk = False
                self.assertEqual(_boot_region(module, 2), expected)
            path.parent.mkdir()
            path.write_bytes(b"artifact")
            present = _boot_region(module, 2)
            self.assertEqual(present["domain"], "boot_aot")
            path.write_bytes(b"changed")
            self.assertNotEqual(_boot_region(module, 2), present)
            with patch("hashlib.file_digest", side_effect=FileNotFoundError):
                with self.assertRaisesRegex(ConsistencyError, "unreadable boot AOT"):
                    _boot_region(module, 2)

    def test_active_missing_or_unreadable_fails_closed(self):
        with TemporaryDirectory() as root:
            for attrs in (dict(was_aot_compile_fn_loaded_from_disk=True), dict(aot_compiled_fn=object())):
                for path in (Path(root), Path(root) / "model"):
                    with self.assertRaisesRegex(ConsistencyError, "unreadable boot AOT"):
                        _boot_region(NS(_aot_compilation_path=path, **attrs), 0)
        for error in (PermissionError(), OSError("I/O")):
            with patch.object(Path, "open", side_effect=error):
                with self.assertRaisesRegex(ConsistencyError, "unreadable boot AOT"):
                    _boot_region(NS(_aot_compilation_path="model"), 0)


READER = "vllm.v1.metrics.reader"
CONFIG = NS(speculative_config=NS(method="ngram"), parallel_config=NS(data_parallel_size=4))


def counters(draft, accepted):
    return [
        NS(name="vllm:spec_decode_num_" + name + "_tokens" + suffix, value=value)
        for _ in range(4)
        for name, value, suffix in (("draft", draft, "_total"), ("accepted", accepted, ""))
    ]


class Telemetry(unittest.IsolatedAsyncioTestCase):
    def test_real_client_only_and_local_reader_first(self):
        class AsyncLLM:
            __module__ = "vllm.v1.engine.async_llm"
            vllm_config = CONFIG

        reader = Mock(return_value=counters(5, 3))
        with patch.dict(sys.modules, {READER: NS(get_metrics_snapshot=reader)}):
            self.assertEqual(spec_totals(speculation(AsyncLLM(), [{}])), (20, 12))
            local = NS(vllm_config=CONFIG, engine_core=NS(), get_metrics=lambda: counters(4, 2))
            self.assertEqual(spec_totals(speculation(local, [{}])), (16, 8))
            self.assertIsNone(speculation(NS(engine_core=NS()), [{}]))
            with self.assertRaisesRegex(ConsistencyError, "missing speculation telemetry"):
                speculation(NS(vllm_config=CONFIG), [{}])
            reader.assert_called_once_with()
        with patch.dict(sys.modules, {READER: None}):
            with self.assertRaisesRegex(ConsistencyError, "missing speculation telemetry"):
                speculation(AsyncLLM(), [{}])
        with self.assertRaisesRegex(ConsistencyError, "incomplete speculation counters"):
            spec_totals(counters(1, 1)[:1])

    async def test_empty_restore_collects_ranks_without_metrics(self):
        client = NS(engine_core=NS(), vllm_config=CONFIG, get_metrics=Mock(side_effect=AssertionError))
        adapter = AsyncVllmAscendHotSwapAdapter(client, NS())
        adapter.rpc = AsyncMock(return_value=[NS(step_ms=())] * 4)
        env = NS(tx_id="tx")
        report = await adapter.witness(env, "restored", "Base", NS(effective_tier=2), probes=[])
        adapter.rpc.assert_awaited_once_with("restored", env)
        client.get_metrics.assert_not_called()
        self.assertEqual(
            (len(report.ranks), report.probes, report.restore_accuracy_passed), (4, (), False)
        )

    async def test_empty_async_reading_cannot_disable_speculation(self):
        client = NS(engine_core=NS(), vllm_config=CONFIG, get_metrics=AsyncMock(return_value=None))
        adapter = AsyncVllmAscendHotSwapAdapter(client, NS())
        with (
            patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
            self.assertRaisesRegex(ConsistencyError, "missing speculation telemetry"),
        ):
            await adapter.witness(NS(tx_id="tx"), "active", "v", NS(effective_tier=2), probes=[{}])

    async def test_dp4_http_reference_to_async_ranked_witness(self):
        client = Golden()
        rows = inventory()
        _, sizes, base = run_ds_hw.dp4_probes(client, rows)
        self.assertEqual(sizes, [1, 2, 4, 8, 16])
        self.assertEqual(
            client.calls, [(4, 5, None), (8, 5, None), (16, 16, 20), (32, 5, None), (64, 5, None)]
        )
        self.assertTrue(all(p["speculative"] for p in base))
        self.assertEqual([p["id"] for p in base if "expected_top20" in p], ["bs16"])

        async def generate(prompt, params, request):
            self.assertEqual((params.logprobs, params.max_tokens), (20, 16))
            row = {i: NS(rank=i, logprob=-float(i)) for i in range(20, 0, -1)}
            yield NS(outputs=[NS(token_ids=[1] * 16, logprobs=[row] * 16)])

        adapter = AsyncVllmAscendHotSwapAdapter(NS(engine_core=NS(), generate=generate), NS())
        adapter.prefix_cache = False
        adapter.rpc = AsyncMock(return_value=[NS(step_ms=())] * 4)
        read = Mock(side_effect=[counters(10, 4), counters(15, 7)])
        with patch.dict(
            sys.modules, {"vllm": NS(SamplingParams=NS), READER: NS(get_metrics_snapshot=read)}
        ):
            report = await adapter.witness(
                NS(tx_id="tx"), "restored", "Base", NS(effective_tier=2), probes=[base[2]]
            )
        self.assertEqual(read.call_count, 2)
        self.assertTrue(report.restore_accuracy_passed and numeric_coverage(report.probes, strict=True))
        (p,) = report.probes
        self.assertEqual(
            (p.spec_proposed_tokens, p.spec_accepted_tokens, p.spec_accept_rate), (20, 12, 0.6)
        )


def inventory():
    return [
        dict(
            rank=i,
            version="Base",
            logical_state=dict(dp_size=4, tp_size=1, ep_enabled=True),
            capabilities=dict(
                compilation_mode="3", descriptors={str(n): [3 * n, n] for n in (1, 2, 4, 8, 16)}
            ),
        )
        for i in range(4)
    ]


class Golden:
    model = "ds"

    def __init__(self):
        self.calls = []

    def open(self, path, args):
        n, count = len(args["prompt"]), args["max_tokens"]
        self.calls.append((n, count, args.get("logprobs")))
        row = {f"token_id:{i}": -float(i) for i in range(20, 0, -1)}
        return StringIO(
            json.dumps(
                dict(
                    choices=[
                        dict(index=i, token_ids=[1] * count, logprobs=dict(top_logprobs=[row] * count))
                        for i in reversed(range(n))
                    ]
                )
            )
        )


class Rings(unittest.TestCase):
    def test_both_ngram_rings_and_mismatched_inventory(self):
        for i in range(2):
            flags = ring_manager.plan(i, Path.cwd())["flags"]
            self.assertIn("--enable-expert-parallel", flags)
            self.assertEqual(flags[flags.index("--data-parallel-size") + 1], "4")
            self.assertEqual(
                json.loads(flags[flags.index("--speculative-config") + 1])["method"], "ngram"
            )
        rows = inventory()
        rows[-1]["capabilities"]["descriptors"].pop("16")
        with self.assertRaisesRegex(RuntimeError, "inconsistent DP4"):
            run_ds_hw.dp4_probes(Golden(), rows)

    def test_incomplete_golden_rejected(self):
        client = NS(
            model="ds",
            open=lambda *_: StringIO(json.dumps(dict(choices=[dict(index=0, token_ids=[1] * 16)] * 16))),
        )
        with self.assertRaisesRegex(RuntimeError, "missing golden rows"):
            online.http_probes(client, [16])

    def test_ring_candidate_uses_first_unfused_rms_norm(self):
        module = NS(__name__="vllm_ascend.ops.layernorm")
        method = """    def forward_oot(self, x, residual=None):
        if residual is not None:
            return torch_npu.npu_add_rms_norm(x, residual), residual
        return torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
"""
        source = "class AscendRMSNorm:\n" + method
        exec(source, vars(module))
        cls = module.AscendRMSNorm
        first = cls()
        self.assertIs(
            first_input_norm([("model.norm", cls()), ("model.layers.0.input_layernorm", first)])[1], first
        )
        ring = worker.RingWorker()
        ring._hybridrsi = NS(identity=NS(rank=0))
        with (
            patch.dict(os.environ, VAHS_SHADOW_FACTORY="factory"),
            patch.object(worker.HybridRsiVllmExtension, "hybridrsi_control", return_value={}),
            patch.object(worker, "hsb_memory", return_value={}),
            patch.object(worker, "atomic") as write,
            patch.object(probes, "import_module", return_value=module),
            patch.object(
                probes.inspect,
                "getsource",
                side_effect={cls: source, cls.forward_oot: method}.__getitem__,
            ),
        ):
            ring.hybridrsi_control("install")
        path, candidates = write.call_args_list[0].args
        self.assertEqual(path, Path("candidates.json"))
        self.assertEqual(len(candidates), 5)
        self.assertEqual(len({candidates[i]["new_source"] for i in (0,1,4)}),3)
        for candidate in [*candidates[:2], candidates[4]]:
            self.assertEqual(candidate["module_name"], module.__name__)
            self.assertIn("npu_rms_norm(((x * ", candidate["new_source"])
            self.assertIn("npu_add_rms_norm(x, residual)", candidate["new_source"])
