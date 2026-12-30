"""Offline Wave 0 plan, receipt and safety checks. No Docker daemon or lease."""

import asyncio
import contextlib
import struct
import sys
from types import SimpleNamespace as NS
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.v2_950dt_verify import generalized_cases as cases, run_generalized_8c as runner
from vllm_ascend_hotswap import AdapterCapabilities, ModulePatch, plan_patch

host = runner.host
LABEL = "vahs-123456789abc"


def write_shard(path, tensors):
    header = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    for name, blob in tensors.items():
        start = len(data)
        data.extend(blob)
        header[name] = dict(dtype="U8", shape=[len(blob)], data_offsets=[start, len(data)])
    raw = json.dumps(header, sort_keys=True).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


class Wave(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "out"

    def test_disjoint(self):
        spec = runner.plan(self.root, LABEL)
        slots = spec["slots"]
        self.assertEqual([s["card"] for s in slots], list(range(8)))
        for key in ("work", "cache", "name"):
            self.assertEqual(len({s[key] for s in slots}), 8)
        ports = [p for s in slots for p in s["ports"].values()]
        self.assertEqual(len(ports), len(set(ports)))
        for i, s in enumerate(slots):
            args = s["docker"]
            self.assertIn("vahs.campaign=" + LABEL, args)
            self.assertIn(f"VAHS_ALLOWED_DEVICES={i}", args)
            self.assertEqual(
                [a for a in args if a.startswith("--device=/dev/davinci") and a[-1].isdigit()],
                [f"--device=/dev/davinci{i}"],
            )
            self.assertIn(s["cache"] + ":/cache", args)
            self.assertEqual(s["mode"], 0 if i in (2, 6) else 3)
            self.assertEqual(s["layers"], [4, 2, 4, 4, 2, 4, 4, 3][i])
        self.assertEqual(slots[6]["plugin_mode"], 3)

    def test_dry_run(self):
        buf = io.StringIO()
        with patch.object(host, "lease", side_effect=AssertionError), contextlib.redirect_stdout(buf):
            self.assertEqual(
                runner.main(
                    [
                        "--out",
                        str(self.root),
                        "--lease-minutes",
                        "30",
                        "--cards",
                        "1,4",
                        "5",
                        "--only",
                        runner.SLOTS[4][0],
                        "--dry-run",
                    ]
                ),
                0,
            )
        spec = json.loads(buf.getvalue())
        self.assertEqual([s["card"] for s in spec["slots"]], [4])
        self.assertEqual((spec["work_s"], spec["reserve_s"]), (1199, 600))
        self.assertFalse(self.root.exists())
        self.assertEqual(runner.plan(self.root, LABEL, lease_minutes=660)["work_s"], 2100)

    def test_invalid(self):
        for kw in (
            dict(cards=[8]),
            dict(cards=[1, 1]),
            dict(only=["wrong"]),
            dict(cards=[0], only=[runner.SLOTS[1][0]]),
            dict(lease_minutes=10),
        ):
            with self.assertRaises(RuntimeError):
                runner.plan(self.root, LABEL, **kw)

    def test_moe_prefix(self):
        cfg = dict(
            num_hidden_layers=48,
            first_k_dense_replace=1,
            n_routed_experts=256,
            compress_ratios=[0, 4, 128] * 16,
            kv_source_layer_ids=[1],
        )
        reduced, n = cases.reduced_config(cfg, True)
        self.assertEqual((n, reduced["num_hidden_layers"], reduced["first_k_dense_replace"]), (3, 3, 1))
        self.assertEqual(reduced["compress_ratios"], [0, 4, 128])
        self.assertEqual(cfg["num_hidden_layers"], 48)
        for invalid in (
            dict(first_k_dense_replace=3),
            dict(first_k_dense_replace=-1),
            dict(n_routed_experts=0),
            dict(num_hidden_layers=2),
            dict(moe_layer_freq=4),
        ):
            with self.assertRaises(RuntimeError):
                cases.reduced_config(cfg | invalid, True)

    def test_hybrid_attention_prefix(self):
        text = dict(num_hidden_layers=8, layer_types=["linear_attention"] * 3 + ["full_attention"] * 5)
        cfg, n = cases.reduced_config(dict(text_config=text))
        self.assertEqual(n, 4)
        self.assertEqual(len(cfg["text_config"]["layer_types"]), 4)
        self.assertEqual(cases.reduced_config(dict(num_hidden_layers=64))[1], 2)

    def test_grouped_proofs(self):
        rows = [dict(id="bs1"), dict(id="bs2"), dict(id="top20")]
        active, checks = cases.grouped(rows, dict(a=[3, 1], b=[3, 2], c=[6, 2]))
        self.assertEqual(active, [1])
        self.assertEqual(len(checks), 9)
        self.assertEqual(len({p["id"] for p in checks}), 9)
        self.assertTrue(
            all(p["excluded_probe"] == ["b", "c"] for p in checks if "excluded_descriptor" in p)
        )

    def test_real_planner_counts(self):
        src = "class Op:\n    def forward_oot(self,x): return torch_npu.npu_swiglu(x)\n"
        caps = AdapterCapabilities(
            "test", "FULL_DECODE_ONLY", "3", False, (1, 2, 4), True, supports_compiler_invalidation=True
        )
        with patch.object(
            cases.suites, "equivalent", return_value=ModulePatch("activation", "activation.py", src, src)
        ):
            for n in (2, 4, 8, 16):
                change = cases.intent(modules=(cases.multi(n),))
                plan = plan_patch(change, caps)
                self.assertTrue(plan.requires_compiler_invalidation)
                self.assertEqual(len(plan.executable_targets), n)

    def test_parallel_and_seal_on_failure(self):
        spec = runner.plan(self.root, LABEL)
        barrier = threading.Barrier(8, timeout=8)

        def start(args, **kw):
            i = int(args[-2])
            work = Path(spec["slots"][i]["work"])
            barrier.wait()
            host.atomic(
                work / "result.json",
                dict(ok=i != 7, card=i, error="engine constraint" if i == 7 else None),
            )
            (work / "probe.bin").write_bytes(bytes([i]))
            return str(i)

        class Wait(contextlib.nullcontext):
            def __init__(self, *args, **kwargs):
                super().__init__()

            returncode = 0

            def __enter__(self):
                return self

            def communicate(self, timeout):
                return "0", None

            def poll(self):
                return 0

        def preflight(path, cards, min_lease):
            self.assertEqual(min_lease, 2701)
            host.atomic(path.parent / "revisions.json", {})

        with (
            patch.object(host, "preflight_campaign", preflight),
            patch.object(host, "lease", return_value="active"),
            patch.object(host, "campaign_ids", return_value=[]),
            patch.object(host, "revisions", return_value={}),
            patch.object(host, "smi", return_value={"0": "No process in device."}),
            patch.object(runner.subprocess, "check_output", start),
            patch.object(runner.subprocess, "Popen", Wait),
        ):
            self.assertFalse(runner.run(self.root, spec))
        summary = json.loads((self.root / "generalized_summary.json").read_text())
        self.assertEqual(sum(row["ok"] for row in summary["cards"]), 7)
        self.assertIn("engine constraint", summary["cards"][7]["error"])
        manifest = {}
        for line in (self.root / "SHA256SUMS").read_text().splitlines():
            sha, path = line.split("  ", 1)
            manifest[path] = sha
            self.assertEqual(sha, host.file_sha(self.root / path))
        self.assertIn("generalized_summary.json", manifest)
        self.assertEqual(sum(k.endswith("probe.bin") for k in manifest), 8)

    def test_missing_receipt(self):
        spec = runner.plan(self.root, LABEL, [3])
        self.assertFalse(runner.summarize(self.root, spec, {})["ok"])

    def test_denied_preflight_never_inspects_devices_or_launches(self):
        spec = runner.plan(self.root, LABEL)
        with (
            patch.object(host, "preflight_campaign", side_effect=RuntimeError("no lease")),
            patch.object(host, "smi") as smi,
            patch.object(host, "campaign_ids") as ids,
            patch.object(runner.subprocess, "check_output") as launch,
        ):
            self.assertFalse(runner.run(self.root, spec))
            smi.assert_not_called()
            ids.assert_not_called()
            launch.assert_not_called()
        summary = json.loads((self.root / "generalized_summary.json").read_text())
        self.assertTrue(all(not row["ok"] and "no lease" in row["error"] for row in summary["cards"]))
        self.assertIn("generalized_summary.json", (self.root / "SHA256SUMS").read_text())

    def test_numeric_chunk_kept_and_scoped(self):
        numeric = dict(id="top20", request=dict(batch=16), expected_top20=["independent"])
        base = [dict(id="bs1"), dict(id="bs4"), numeric]
        desc = {"a": [4, 1], "b": [4, 4], "c": [12, 4]}
        active, checks = cases.grouped(base, desc, 4)
        self.assertEqual(active, [1])
        self.assertEqual(checks[2]["excluded_probe"], ["b", "c"])
        self.assertEqual(checks[2]["expected_top20"], numeric["expected_top20"])
        self.assertNotIn("excluded_probe", numeric)
        staggered = cases.grouped(base, desc, 16)[1][2]
        self.assertNotIn("excluded_descriptor", staggered)
        self.assertEqual(staggered["excluded_probe"], ["b", "c"])
        from vllm_ascend_hotswap.adapters.vllm_ascend import excluded_window

        self.assertEqual(excluded_window(staggered), ("b", "c"))
        uniform = {"a": [1, 1], "b": [4, 4]}
        self.assertNotIn("excluded_probe", cases.grouped(base, uniform, 16)[1][2])
        base[2] = dict(numeric, speculative=True)
        self.assertEqual(cases.grouped(base, uniform, 16)[1][2]["excluded_probe"], ["b"])

    def test_checkpoint_overlay_preserves_source(self):
        src = self.root.parent / "model"
        src.mkdir()
        config = dict(num_hidden_layers=64, first_k_dense_replace=1, n_routed_experts=128)
        host.atomic(src / "config.json", config)
        write_shard(src / "model.safetensors", {"layers.1.weight": b"test"})
        (src / "weights").write_bytes(b"immutable")
        self.root.mkdir()
        with contextlib.chdir(self.root):
            target = Path(cases.checkpoint(str(src), 7))
            self.assertEqual(cases.overrides(), dict(num_hidden_layers=3))
            self.assertEqual(json.loads((target / "config.json").read_text())["num_hidden_layers"], 3)
            self.assertTrue((target / "weights").samefile(src / "weights"))
        self.assertEqual(json.loads((src / "config.json").read_text()), config)

    def test_blue43_qwen3_w8a8(self):
        for window in (64, 1):
            cfg = dict(model_type="qwen3", num_hidden_layers=64, max_window_layers=window)
            reduced, n = cases.reduced_config(cfg)
            self.assertEqual(
                (n, reduced["num_hidden_layers"], reduced["max_window_layers"]), (2, 2, min(2, window))
            )
            self.assertEqual(cfg["max_window_layers"], window)

    def test_blue43_qwen35_prefixes(self):
        from tools.v2_950dt_verify.run_stage_a import SMALL

        self.assertEqual(runner.SLOTS[6][1], SMALL)
        self.assertEqual(SMALL, "/data/weight/Qwen3.5-4B")
        block = ["linear_attention"] * 3 + ["full_attention"]
        for model, depth in (("Qwen3.8-27B", 64), ("Qwen3.5-4B", 32)):
            with self.subTest(model=model):
                cfg = dict(
                    model_type="qwen3_5",
                    text_config=dict(
                        num_hidden_layers=depth,
                        full_attention_interval=4,
                        layer_types=block * (depth // 4),
                        mtp_num_hidden_layers=1,
                    ),
                )
                reduced, n = cases.reduced_config(cfg)
                text = reduced["text_config"]
                self.assertEqual((n, text["num_hidden_layers"], text["mtp_num_hidden_layers"]), (4, 4, 0))
                self.assertEqual(text["layer_types"], block)
                self.assertEqual(cfg["text_config"]["mtp_num_hidden_layers"], 1)

    def test_blue43_deepseek_v41(self):
        text = dict(
            num_hidden_layers=40,
            n_routed_experts=256,
            compress_ratios=[0, 0, 2] + [2] * 40,
            num_nextn_predict_layers=3,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer_id=20,
            engram_layer_ids=[1, 14],
            engram_num_embeddings=[384006168, 384016682],
            dspark_target_layer_ids=[37, 38, 39],
        )
        cfg = dict(model_type="deepseek_v41", text_config=text)
        reduced, n = cases.reduced_config(cfg, True)
        self.assertEqual(n, 3)
        self.assertEqual(
            reduced["text_config"],
            dict(
                text,
                num_hidden_layers=3,
                compress_ratios=[0, 0, 2],
                num_nextn_predict_layers=0,
                kv_source_layer_ids=[2],
                index_source_layer_ids=[2],
                candidate_source_layer_id=2,
                engram_layer_ids=[1],
                engram_num_embeddings=[384006168],
                dspark_target_layer_ids=[],
            ),
        )
        self.assertEqual(len(text["compress_ratios"]), 43)
        for ids, expected in (([1, 8], 1), ([8], 2)):
            subset, _ = cases.reduced_config(
                dict(text, kv_source_layer_ids=ids, compress_ratios=[0] * 40), True
            )
            self.assertEqual(subset["candidate_source_layer_id"], expected)
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            cases.reduced_config(dict(text, engram_num_embeddings=[1]), True)

    def test_engram_depth_and_kv_guard(self):
        cfg = dict(
            num_hidden_layers=40,
            n_routed_experts=256,
            engram_layer_ids=[3, 14],
            engram_num_embeddings=[101, 202],
            compress_ratios=[0, 0, 0, 2],
            kv_source_layer_ids=[3],
        )
        reduced, n = cases.reduced_config(cfg, True)
        self.assertEqual(
            (n, reduced["engram_layer_ids"], reduced["engram_num_embeddings"]), (4, [3], [101])
        )
        reduced, n = cases.reduced_config(dict(cfg, engram_layer_ids=[5, 14]), True)
        self.assertEqual((n, reduced["engram_layer_ids"], reduced["engram_num_embeddings"]), (3, [], []))
        for sources in ([], [8]):
            with self.assertRaisesRegex(RuntimeError, "KV source"):
                cases.reduced_config(dict(cfg, kv_source_layer_ids=sources), True)

    def check_shard(self, path, expected):
        with path.open("rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            self.assertEqual(size % 8, 0)
            header = json.loads(f.read(size))
            self.assertEqual(header.pop("__metadata__"), {"format": "pt"})
            self.assertEqual(set(header), set(expected))
            start = 0
            for name, blob in expected.items():
                end = start + len(blob)
                self.assertEqual(
                    header[name], dict(dtype="U8", shape=[len(blob)], data_offsets=[start, end])
                )
                self.assertEqual(f.read(len(blob)), blob)
                start = end
            self.assertEqual(f.read(), b"")

    def test_single_file_binary_prefix(self):
        src = self.root.parent / "single"
        src.mkdir()
        host.atomic(src / "config.json", dict(num_hidden_layers=8, mtp_num_hidden_layers=1))
        name = "model.safetensors"
        large = b"abcdefgh" * ((1 << 20) + 1)
        tensors = {
            "model.embed_tokens.weight": b"embed",
            "model.layers.2.weight": b"remove",
            "layers.1.engram.weight": large,
            "language_model.model.layers.5.weight": b"reject",
            "model.mtp.layers.0.weight": b"reject",
            "mtp.weight": b"reject",
            "model.language_model.layers.7.norm": b"reject",
            "layers.10.weight": b"reject",
            "language_model.model.layers.0.weight": b"first",
            "lm_head.weight": b"head",
        }
        write_shard(src / name, tensors)
        self.root.mkdir()
        with contextlib.chdir(self.root):
            target = Path(cases.checkpoint(src, 1))
        self.assertFalse((target / name).is_symlink())
        self.check_shard(
            target / name,
            {
                "model.embed_tokens.weight": b"embed",
                "layers.1.engram.weight": large,
                "language_model.model.layers.0.weight": b"first",
                "lm_head.weight": b"head",
            },
        )
        self.check_shard(src / name, tensors)

    def test_index_and_shard_selection(self):
        src = self.root.parent / "multi"
        src.mkdir()
        host.atomic(
            src / "config.json",
            dict(
                text_config=dict(
                    num_hidden_layers=40,
                    n_routed_experts=256,
                    engram_layer_ids=[1, 14],
                    engram_num_embeddings=[7, 9],
                    mtp_num_hidden_layers=0,
                )
            ),
        )
        kept = {"model.layers.0.q": b"q", "layers.1.engram.weight": b"engram"}
        boundary = {
            "layers.20.weight": b"X",
            "model.layers.2.k": b"key",
            "layers.3.weight": b"Y",
            "model.mtp.foo": b"Z",
            "lm_head.weight": b"lm",
        }
        dropped = {"layers.4.o": b"no", "mtp.output": b"no"}
        mapping = {}
        for filename, tensors in (
            ("keep.safetensors", kept),
            ("mix.safetensors", boundary),
            ("drop.safetensors", dropped),
        ):
            write_shard(src / filename, tensors)
            mapping.update(dict.fromkeys(tensors, filename))
        write_shard(src / "orphan.safetensors", dropped)
        index = "model.safetensors.index.json"
        host.atomic(src / index, dict(metadata=dict(total_size=999), weight_map=mapping))
        self.root.mkdir()
        with contextlib.chdir(self.root):
            target = Path(cases.checkpoint(src, 7))
        self.assertTrue((target / "keep.safetensors").is_symlink())
        self.assertTrue((target / "keep.safetensors").samefile(src / "keep.safetensors"))
        self.assertFalse((target / "mix.safetensors").is_symlink())
        self.assertEqual(
            {f.name for f in target.glob("*.safetensors")}, {"keep.safetensors", "mix.safetensors"}
        )
        self.check_shard(target / "keep.safetensors", kept)
        subset = {"model.layers.2.k": b"key", "lm_head.weight": b"lm"}
        self.check_shard(target / "mix.safetensors", subset)
        self.assertEqual(
            json.loads((target / index).read_text()),
            dict(metadata=dict(total_size=12), weight_map={k: mapping[k] for k in kept | subset}),
        )
        self.assertEqual(json.loads((src / index).read_text())["weight_map"], mapping)

    def test_malformed_shard_fails_closed(self):
        file = self.root.parent / "short.safetensors"
        write_shard(file, {"a": b"abc"})
        with self.assertRaisesRegex(RuntimeError, "weight map mismatch"):
            cases._filter_shard(file, self.root, 2, False, {"b"})
        file.write_bytes(file.read_bytes()[:-1])
        with self.assertRaisesRegex(RuntimeError, "shard length"):
            cases._filter_shard(file, self.root, 2, False)
        self.assertFalse(self.root.exists())

    def test_runtime_sizes(self):
        candidates = [NS(num_tokens=3 * n, num_reqs=n) for n in (1, 2, 3)] + [NS(num_tokens=1)]
        runner = NS(get_model=lambda: None, cudagraph_manager=NS(_candidates={"full": candidates}))
        with patch.dict(sys.modules, torch=NS()):
            result = cases.probes.probe(NS(model_runner=runner, rank=0), "runtime")
        self.assertEqual(result, dict(cuda_graph_bs=[1, 2, 3]))

    def test_speculative_logits_only(self):
        for spec, n, ok in ((None, 4, True), (None, 5, False), (True, 7, True), (True, 3, False)):
            model = NS()
            worker = NS(
                model_runner=NS(get_model=lambda: model),
                rank=0,
                vahs_missing=False,
                vahs_original=Mock(),
                vahs_logits=[],
                vllm_config=NS(speculative_config=spec),
            )
            logits = Mock(ndim=2, shape=(n, 42))
            torch = Mock()
            torch.cat.return_value.float.return_value.cpu.return_value = logits
            with patch.dict(sys.modules, torch=torch), self.subTest(spec=spec, n=n):
                with contextlib.nullcontext() if ok else self.assertRaises(RuntimeError):
                    cases.probes.probe(worker, "logits_end", "test.bin")
                self.assertEqual(logits.numpy.return_value.tofile.called, ok)

    def test_eager_proof_by_mode(self):
        session = NS(rpc=Mock(), negative=AsyncMock(return_value=dict(error="GRAPH_DISCONTINUITY")))
        for compiled, calls, replays, ok in (
            (True, 0, 0, True),
            (False, 0, 0, False),
            (False, 2, 0, True),
            (True, 0, 1, False),
        ):
            counts = dict(forced=1, decode_python_calls=calls, bucket_replays=replays)
            with (
                patch.object(cases, "read", return_value=counts),
                patch.object(cases, "atomic"),
                patch.object(cases.suites, "equivalent"),
            ):
                with contextlib.nullcontext() if ok else self.assertRaises(RuntimeError):
                    asyncio.run(cases.eager_negative(session, compiled=compiled))

    def test_ttl_poll(self):
        client = Mock()
        client.open.side_effect = [
            io.StringIO(json.dumps(dict(state=state, pending=pending)))
            for state, pending in (("VERIFIED_TRIAL", True), ("RESTORED", True), ("RESTORED", False))
        ]
        with patch.object(cases.time, "sleep"):
            self.assertFalse(cases.wait_restored(client, "tx")["pending"])
        self.assertEqual(client.open.call_count, 3)
        with patch.object(cases.time, "monotonic", side_effect=[0, 61]), self.assertRaises(TimeoutError):
            cases.wait_restored(client, "tx")

    def test_custom_w8a8_index_filename(self):
        src = self.root.parent / "w8a8"
        src.mkdir()
        host.atomic(src / "config.json", dict(num_hidden_layers=64, max_window_layers=64))
        kept = {"model.embed_tokens.weight": b"em", "model.layers.0.q": b"q0"}
        mixed = {"model.layers.1.k": b"k1", "model.layers.2.v": b"v2", "lm_head.weight": b"lm"}
        write_shard(src / "quant_model_weight_w8a8-00001-of-00002.safetensors", kept)
        write_shard(src / "quant_model_weight_w8a8-00002-of-00002.safetensors", mixed)
        mapping = {
            **dict.fromkeys(kept, "quant_model_weight_w8a8-00001-of-00002.safetensors"),
            **dict.fromkeys(mixed, "quant_model_weight_w8a8-00002-of-00002.safetensors"),
        }
        index = "quant_model_weight_w8a8.safetensors.index.json"
        host.atomic(src / index, dict(metadata=dict(total_size=999), weight_map=mapping))
        self.root.mkdir()
        with contextlib.chdir(self.root):
            target = Path(cases.checkpoint(src, 1))
        self.assertTrue((target / index).is_file())
        self.assertFalse((target / "model.safetensors.index.json").exists())
        out = json.loads((target / index).read_text())
        self.assertEqual(set(out["weight_map"]), set(kept) | {"model.layers.1.k", "lm_head.weight"})
