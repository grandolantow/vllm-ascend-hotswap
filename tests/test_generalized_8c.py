"""Offline Wave 0 plan, receipt and safety checks. No Docker daemon or lease."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools.v2_950dt_verify import generalized_cases as cases, run_generalized_8c as runner
from vllm_ascend_hotswap import AdapterCapabilities, ModulePatch, plan_patch

host = runner.host
LABEL = "vahs-123456789abc"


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
            self.assertEqual(s["mode"], 0 if i == 2 else 3)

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
        self.assertNotIn("excluded_probe", cases.grouped(base, desc, 16)[1][2])

    def test_checkpoint_overlay_preserves_source(self):
        src = self.root.parent / "model"
        src.mkdir()
        config = dict(num_hidden_layers=64, first_k_dense_replace=1, n_routed_experts=128)
        host.atomic(src / "config.json", config)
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
            subset, _ = cases.reduced_config(dict(text, kv_source_layer_ids=ids), True)
            self.assertEqual(subset["candidate_source_layer_id"], expected)
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            cases.reduced_config(dict(text, engram_num_embeddings=[1]), True)
