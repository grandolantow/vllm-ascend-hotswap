"""Offline campaign contracts. Never start an accelerator, lock client or container."""

import asyncio
from contextlib import chdir, contextmanager
from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tools.v2_950dt_verify import common, live, metrics, probes, redrsi_cases as cases
from tools.v2_950dt_verify import run_campaign_60m as campaign, reuse, shadow_factory, suites
from tools.dual4_ds41_rsi import run_ds_hw
from vllm_ascend_hotswap import ConsistencyError, ModulePatch
from vllm_ascend_hotswap.adapters import vllm_ascend as va, compiler, compiler_bank
from vllm_ascend_hotswap.adapters.hooks import HookStack


class Campaign(unittest.TestCase):
    def test_shadow_device_per_rank(self):
        from vllm_ascend_hotswap.adapters.shadow_compiler import shadow_device

        plan = self.dry()
        for slot in (plan["wave_a"]["w1_tp2_suite"], *plan["wave_b"]):
            devices = ",".join(map(str, slot["cards"]))
            self.assertIn("VAHS_SHADOW_DEVICE=" + devices, slot["docker"])
            with patch.dict(
                os.environ,
                VAHS_SHADOW_DEVICE=devices,
                VAHS_ALLOWED_DEVICES=devices,
                ASCEND_RT_VISIBLE_DEVICES=devices,
            ):
                self.assertEqual([shadow_device(r) for r in range(len(slot["cards"]))], slot["cards"])
                with self.assertRaises(ConsistencyError):
                    shadow_device(len(slot["cards"]))
                os.environ["VAHS_SHADOW_DEVICE"] = "99"
                with self.assertRaises((ValueError, ConsistencyError)):
                    shadow_device(0)

    def test_stock_default_plugins(self):
        with (
            patch.dict(os.environ, VLLM_PLUGINS="ascend", VAHS_ENABLED="1", PYTHONPATH="suite"),
            patch.object(subprocess, "Popen", side_effect=InterruptedError) as popen,
        ):
            with self.assertRaises(InterruptedError):
                live.stock(None)
            env = popen.call_args.kwargs["env"]
            self.assertFalse({"VLLM_PLUGINS", "VAHS_ENABLED", "PYTHONPATH"}.intersection(env))
            self.assertIn("-I", popen.call_args.args[0])

    def dry(self, *args):
        return json.loads(
            subprocess.check_output([sys.executable, campaign.__file__, "--dry-run", *args])
        )

    def test_dry_timing_and_overnight(self):
        plan = self.dry("--wave-a-s", "300", "--work-s", "900", "--limit-s", "1050")
        self.assertEqual(plan["cutoffs_s"], dict(wave_a=300, work=900, teardown=1050))
        self.assertEqual(plan["min_lease_s"], 1501)
        overnight = self.dry("--lease-minutes", "660")
        self.assertEqual(overnight["cutoffs_s"]["teardown"], 39600)
        self.assertGreater(overnight["cutoffs_s"]["work"], 38000)
        self.assertGreaterEqual(overnight["min_lease_s"] - overnight["cutoffs_s"]["work"], 601)

    def test_slots(self):
        arms = self.dry()["wave_a"]
        for arm, hw, tp in (
            ("bench", "20", 2),
            ("soak", "12B", 2),
            ("lazy_q27", "05", 1),
            ("lazy_q32", "05", 1),
            ("w1_tp2_suite", "14", 2),
        ):
            self.assertIn(hw, arms[arm]["hw"])
            self.assertEqual(len(arms[arm]["cards"]), tp)
            self.assertEqual(arms[arm]["docker"][-2:], ["sequence", arm])
        self.assertEqual(arms["w1_tp2_suite"]["reference"], "cold_native_tp2")
        self.assertEqual(len(arms["cold_native_tp2"]["cards"]), 2)
        self.assertNotEqual(arms["lazy_q27"]["model"], arms["lazy_q32"]["model"])
        self.assertEqual(live.roles("lazy_q32"), ["base_reference", "stock0", "stock1", "lazy_q32"])
        self.assertEqual(live.roles("soak"), ["base_reference", "aa_reference", "soak"])

    def test_status_wall_clock_budget(self):
        clock = [0]

        def timeout(cmd, text, timeout):
            clock[0] += timeout
            raise subprocess.TimeoutExpired(cmd, timeout)

        with (
            patch.object(common.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(common.subprocess, "check_output", side_effect=timeout),
            patch.dict(os.environ, RSI_JOB="job"),
        ):
            with self.assertRaises(subprocess.TimeoutExpired):
                common.lease(minimum=901, budget=7)
        self.assertEqual(clock[0], 7)

    def test_cutoff_and_strict_reserve(self):
        with (
            patch.dict(os.environ, RSI_JOB="job", VAHS_WORK_DEADLINE="1000"),
            patch.object(common.time, "monotonic", return_value=900),
            patch.object(common.subprocess, "check_output") as status,
        ):
            for ttl, valid in ((100, False), (700, False), (701, True)):
                status.return_value = f"Active Lease : job (id=s00886374, expires_in={ttl})"
                if valid:
                    common.lease()
                else:
                    with self.assertRaises(RuntimeError):
                        common.lease()
            status.reset_mock()
            os.environ["VAHS_WORK_DEADLINE"] = "899"
            with self.assertRaises(RuntimeError):
                common.lease()
            status.assert_not_called()

    def test_default_no_reuse(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(sys, "argv", ["campaign", "--out", d + "/new"]),
            patch.dict(os.environ, RSI_JOB="RSI-local"),
            patch.object(common, "lease"),
            patch.object(campaign, "run") as run,
            patch("os.umask"),
        ):
            campaign.main()
            self.assertIsNone(run.call_args.kwargs["reuse_refs"])


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "prior"
        self.dst = Path(tmp.name) / "new"
        self.rev = dict(head="a" * 40, main="b" * 40)
        self.env = dict(image_digest="sha256:" + "c" * 64)
        self.slots = {"cold_native_tp2": dict(model="/model", track="t6", cards=[4, 5])}
        self.work = self.src / "cold_native_tp2"
        self.hw = self.src / "HW-01"
        for name, data in (
            ("revisions", self.rev),
            ("HW-01/environment", self.env),
            ("HW-01/compatibility", {"ok": True}),
            ("HW-01/budget", {"ok": True}),
        ):
            common.atomic(self.src / (name + ".json"), data)
        refs = []
        for label in ("v1_exact", "v2_causal_scale", "v3_retiled_exact"):
            self.lib = self.hw / "native" / (label + ".so")
            self.lib.parent.mkdir(exist_ok=True)
            self.lib.write_bytes(label.encode())
            refs.append(
                dict(name=label, path="/native/" + self.lib.name, sha256=common.file_sha(self.lib))
            )
        common.atomic(self.hw / "native/manifest.json", refs)
        self.data = dict(
            ok=True,
            model_id="/model",
            logits="cold_native_tp2.bin",
            canaries=[1],
            topology=dict(model="/model", tp=2),
        )
        self.summary = self.work / "cold_native_tp2.json"
        common.atomic(self.summary, self.data)
        self.logits = self.work / self.data["logits"]
        self.logits.write_bytes(b"logits")
        self.trace = self.work / "kernel_details.csv"
        self.trace.write_bytes(b"profile")
        reuse.record_slot(self.work, self.work.name, self.slots[self.work.name])
        self.seal()

    def seal(self):
        (self.src / "SHA256SUMS").write_text(
            "".join(
                f"{common.file_sha(p)}  {p.relative_to(self.src)}\n"
                for p in self.src.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS"
            )
        )

    def copy(self):
        return reuse.validated_copy(self.src, self.dst, self.slots, self.rev, self.env)

    def test_valid_and_complete(self):
        self.assertEqual(self.copy(), set(self.slots))
        self.assertEqual((self.dst / self.lib.relative_to(self.src)).read_bytes(), self.lib.read_bytes())

    def test_missing_or_modified_files(self):
        for p in (self.lib, self.logits, self.trace, self.summary, self.hw / "native/manifest.json"):
            orig = p.read_bytes()
            for missing in (True, False):
                with self.subTest(name=p.name, missing=missing):
                    if missing:
                        p.unlink()
                    else:
                        p.write_bytes(b"x")
                    with self.assertRaises(RuntimeError):
                        self.copy()
                    self.assertFalse(self.dst.exists())
                    p.write_bytes(orig)

    def test_revision_model_image(self):
        for target, key in (
            (self.rev, "head"),
            (self.rev, "main"),
            (self.env, "image_digest"),
            (self.slots[self.work.name], "model"),
            (self.slots[self.work.name], "cards"),
        ):
            with patch.dict(target, {key: "mismatch"}), self.assertRaises(RuntimeError):
                self.copy()

    def test_resealed_missing_logits_and_unverified_path(self):
        self.logits.unlink()
        self.seal()
        with self.assertRaises(RuntimeError):
            self.copy()
        self.logits.symlink_to(self.lib)
        self.seal()
        with self.assertRaises(RuntimeError):
            self.copy()

    def test_resealed_truncated_39e2cda(self):
        common.atomic(self.src / "revisions.json", dict(self.rev, head="39e2cda" + "0" * 33))
        self.lib.unlink()
        self.logits.unlink()
        while len(list(p for p in self.src.rglob("*") if p.is_file())) < 19:
            common.atomic(self.src / f"{len(list(self.src.iterdir()))}.json", {"ok": True})
        self.seal()
        with self.assertRaisesRegex(RuntimeError, "revision"):
            self.copy()

    def test_profiler_receipt_required(self):
        self.data["trace"] = ["/work/missing/trace_view.json"]
        common.atomic(self.summary, self.data)
        self.seal()
        with self.assertRaisesRegex(RuntimeError, "missing slot artifact"):
            self.copy()


class AscendRMSNorm:
    def forward_oot(self, x, *, residual=None):
        if x < 0:
            raise ValueError("failed kernel")
        return x if residual is None else x + residual


NORM = """class AscendRMSNorm:
    def forward_oot(self,x,residual=None):
        if residual is not None:
            return torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
        return torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
"""


class Norm(unittest.TestCase):
    def test_targets(self):
        suffix = "layers.0.input_layernorm"
        junk = [
            (p + "." + suffix, object())
            for p in ("vision", "visual", "mtp_model", "model.draft", "speculator")
        ]
        with self.assertRaises(ConsistencyError):
            va.first_input_norm(junk)
        with self.assertRaises(ConsistencyError):
            va.first_input_norm(junk + [(suffix, 1), ("model." + suffix, 2)])
        self.assertEqual(va.first_input_norm(junk + [(suffix, 1)])[1], 1)

    def test_fused_and_unfused_kwargs_failure(self):
        module = ModulePatch("norm", "norm.py", NORM, NORM)
        with patch.object(probes, "source", return_value=(None, None, module)):
            fused = probes.fused_norm()
            self.assertIn("npu_add_rms_norm(((x * 2.0) / 2.0)", fused.new_source)
            self.assertIn("out[0] * 2.0", probes.fused_norm(True).new_source)
        for layer, edit in enumerate((module, fused)):
            sites = [AscendRMSNorm(), AscendRMSNorm()]
            w = object.__new__(va.VllmWorker)
            w.model = NS(
                named_modules=lambda: [
                    (f"model.layers.{i}.input_layernorm", s) for i, s in enumerate(sites)
                ]
            )
            w.runner = w.binder = None
            w.plan = NS(requires_compiler_invalidation=True)
            w.intent = NS(modules=[edit])
            w.clean = False
            events = []
            with HookStack() as stack, patch.object(va, "compiled_touch", return_value=events.append):
                w._patch_one(stack, __name__ + ".AscendRMSNorm.forward_oot", 1)
                norm = sites[layer]
                residual = 2 if layer else None
                with self.assertRaises(TypeError):
                    norm.forward_oot(1, 2)
                with self.assertRaises(ValueError):
                    norm.forward_oot(-1, residual=residual)
                norm.forward_oot(2, residual=None if layer else 1)
                sites[1 - layer].forward_oot(2, residual=residual)
                self.assertEqual(events, [])
                norm.forward_oot(x=3, residual=residual)
                self.assertEqual(events, [1])

    def test_trace_boundaries(self):
        good = dict(aclnnAddRmsNormQuant=1001, split_qkv_rmsnorm_rope=501)
        for extra in (
            {},
            {"_triton_rope": 1},
            {"aclnnAddRmsNormQuant": 1000},
            {"split_qkv_rmsnorm_rope": 500},
        ):
            profile = dict(traces=[{}, dict(duration_us=good | extra)])
            if extra:
                with self.assertRaises(RuntimeError):
                    metrics.fusion_trace(profile)
            else:
                metrics.fusion_trace(profile)


class Evidence(unittest.TestCase):
    def test_non_hw11_switch_keeps_slow_verified_rollback(self):
        row = NS(
            verdict=live.Verdict.RECOMPILED_VERIFIED,
            witness=NS(ok=True, ranks=[0]),
            phase_timings=NS(switch_ms=140),
            tx_id="slow",
            reasons=[],
        )
        s = NS(
            arm="w2_q32_suite",
            base=[{"id": "full"}],
            tp=1,
            check_cleanliness=Mock(),
            tx=NS(rollback=AsyncMock(return_value=row), head="Base", pending=False),
        )
        score = dict(
            rollback_correctness_ok=True,
            rollback_sla_600ms_ok=False,
            hw11_ok=False,
            elapsed_ms=3200,
            switch_ms=140,
            witness_ms=3000,
        )
        with (
            patch.object(live, "atomic"),
            patch.object(live, "to_wire", return_value={"capture_profile_ms": [{}]}),
            patch.object(metrics, "rollback_metrics", return_value=score) as measured,
        ):
            rb = asyncio.run(live.Session.switch(s))
            self.assertEqual({k: rb[k] for k in score}, score)
            self.assertEqual(measured.call_args.args[2], s.base)
            measured.return_value = dict(score, rollback_correctness_ok=False)
            with self.assertRaisesRegex(RuntimeError, "correctness"):
                asyncio.run(live.Session.switch(s))

    def test_bank_persists_ten_before_sla_failure(self):
        slow = dict(hw11_ok=False, rollback_sla_600ms_ok=False, rollback_correctness_ok=True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch.object(suites, "equivalent", return_value=BAD),
            patch.object(
                suites,
                "pair",
                AsyncMock(return_value={"rollback": dict(receipt={}, elapsed_ms=3200, **slow)}),
            ) as pair,
            patch.object(metrics, "rollback_metrics", return_value=slow),
        ):
            with self.assertRaisesRegex(RuntimeError, "HW-11"):
                asyncio.run(suites.bank(NS(base=[])))
            self.assertEqual(pair.await_count, 10)
            for name in ("scores", "receipts"):
                self.assertEqual(len(json.loads(Path("HW-11/" + name + ".json").read_text())), 10)

    def test_ds_sla_failure_runs_last_and_preserves_grouped_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            common.atomic(work / "cold_reference.json", {})
            common.atomic(work / "candidates.json", [dict(new_source=str(i)) for i in range(5)])
            ranks = [
                dict(rank=i, compiler_witness=dict(compiler_source="snapshot_restore")) for i in range(4)
            ]
            receipt = dict(
                verdict="RECOMPILED_VERIFIED",
                version="Base",
                witness=dict(ok=True, ranks=ranks, plan_b_ir_equivalent=True, clean_graph_verified=True),
            )
            base = [dict(id="bs8", prompts=["p"] * 8)]
            calls = []

            def control(action, **kw):
                if action == "tx_apply":
                    source = kw["intent"]["modules"][0]["new_source"]
                    if source in ("2", "3"):
                        return dict(error="logit drift" if source == "2" else "invalid recompile")
                    if kw["intent"].get("launch_updates"):
                        probes = kw["probes"]
                        self.assertEqual(len(probes), 7)
                        self.assertTrue(all(p["excluded_probe"] == ("a", "b") for p in probes))
                    calls.append("apply")
                if action == "tx_status":
                    return dict(head="Base", pending=False)
                if action == "tx_rollback":
                    calls.append("rollback")
                if action == "tx_prewarm":
                    return dict(verdict="PREWARMED")
                if action == "get_sched":
                    n = 2048 if calls[-1] == "apply" else 4096
                    return dict(results=[dict(dp_rank=i, max_num_batched_tokens=n) for i in range(4)])
                return receipt

            def compile_next(change):
                calls.append("shadow")
                return []

            server = NS(control=control, shadow_compile=compile_next)
            with (
                patch.object(run_ds_hw.rings, "client", return_value=server),
                patch.object(
                    run_ds_hw, "independent_base", return_value=({"a": [2, 2], "b": [6, 2]}, [1, 2], base)
                ),
                patch.object(suites, "verify_shadow"),
                patch.object(
                    run_ds_hw,
                    "rollback_metrics",
                    return_value=dict(
                        rollback_correctness_ok=True,
                        rollback_sla_600ms_ok=False,
                        hw11_ok=False,
                        elapsed_ms=3200,
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "HW-11"):
                    run_ds_hw.execute(work, dict(work=tmp, ring="ring0"), float("inf"))
            self.assertEqual(calls.count("shadow"), 3)
            self.assertEqual(calls[-21:], ["shadow"] + ["apply", "rollback"] * 10)
            self.assertEqual(len(list((work / "HW-11").glob("*-rollback.json"))), 10)

    def test_top20_round_trip_and_each_contamination_restore(self):
        ranked = tuple(
            tuple(tuple((i, -float(i)) for i in range(20)) for _ in range(16)) for _ in range(16)
        )
        probes = [dict(id="top20", expected_top20=ranked)]
        qt = [[{str(k): v for k, v in row} for row in prompt] for prompt in ranked]
        s = NS(
            base=json.loads(json.dumps(probes)),
            canaries=Mock(return_value=probes),
            original="cold",
            rpc=Mock(return_value=[{"rejected": True}]),
            logits=Mock(),
            qt=Mock(return_value=qt),
        )
        self.assertEqual(live.Session.cold_qt(s), qt)
        with patch.object(suites, "atomic"), patch.object(metrics, "difference", return_value=0):
            self.assertEqual(len(suites.cache_negatives(s)), 4)
            self.assertEqual(s.canaries.call_count, 4)
            self.assertEqual(s.logits.call_count, 4)
            qt[-1][-1]["19"] -= 1e-5
            with self.assertRaises(RuntimeError):
                live.Session.cold_qt(s)
            s.canaries.return_value = []
            with self.assertRaises(RuntimeError):
                suites.cache_negatives(s)

    def test_all_lazy_repeats_keep_steady_coverage(self):
        def steady():
            return dict(hbm_mb=100, tokens=list(range(256)), kernels=7, tpot_ms=[1] * 5)

        async def switch(change=None):
            return dict(
                receipt=dict(
                    witness=dict(clean_graph_verified=bool(change and change.recapture_clean_graph)),
                    phase_timings=dict(pause_to_resume_ms=1),
                )
            )

        s = NS(
            steady=Mock(side_effect=steady),
            topology=dict(mode=0),
            switch=switch,
            reference=lambda name: dict(steady(), topology={}, process=name),
        )
        with patch.object(live, "atomic"):
            proof = asyncio.run(live.Session.lazy(s))
        self.assertEqual(s.steady.call_count, 21)
        for plan in ("planA", "planB"):
            self.assertEqual(len(proof[plan]["samples"]), 5)
            for sample in proof[plan]["samples"]:
                for phase in ("H1", "H2"):
                    self.assertEqual(len(sample[phase]["tokens"]), 256)
                    self.assertEqual(len(sample[phase]["tpot_ms"]), 5)

    def test_no_serving_or_tp1_reference(self):
        s = NS(topology=dict(model="q27", tp=2, sizes=[1, 2, 4], mode=3))
        row = dict(ok=True, process=10, topology=s.topology)
        with (
            patch.object(live, "process_id", return_value=10),
            patch.object(live, "read", return_value=row),
        ):
            with self.assertRaises(RuntimeError):
                live.Session.reference(s, "base")
            row.update(process=11, topology=dict(s.topology, tp=1))
            with self.assertRaises(RuntimeError):
                live.Session.reference(s, "cold_native")
            row.update(topology=s.topology)
            self.assertIs(live.Session.reference(s, "cold_native_tp2"), row)

    def test_distinct_cache_roots(self):
        env = dict.fromkeys(
            ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "ASCEND_CACHE_PATH", "TRITON_CACHE_DIR"),
            "/cache",
        )
        with (
            patch.dict(os.environ, env),
            patch.object(Path, "mkdir"),
            patch.object(subprocess, "run") as run,
        ):
            live.sequence("t1", "lazy_q27")
        calls = run.call_args_list
        self.assertEqual(len(calls), 4)
        for key in env:
            self.assertEqual(len({c.kwargs["env"][key] for c in calls}), 4)

    def test_independent_noise(self):
        a = dict(process=1, topology={"tp": 1}, tpot_ms=[100] * 5)
        self.assertAlmostEqual(metrics.aa_noise(a, dict(a, process=2, tpot_ms=[102] * 5)), 0.02)
        for b in (a, dict(a, process=2, topology={"tp": 2}), dict(a, process=2, tpot_ms=[1])):
            with self.assertRaises(RuntimeError):
                metrics.aa_noise(a, b)

    def test_ds_reference_workers(self):
        desc = {"first": [1, 1], "second": [2, 2]}
        rows = [
            dict(
                rank=i,
                logical_state=dict(dp_size=4, tp_size=1, ep_enabled=True),
                version="Base",
                incarnation=dict(worker_uuid=str(i)),
                capabilities=dict(descriptors=desc, compilation_mode="3"),
            )
            for i in range(4)
        ]
        plan = dict(model="ds", flags=["--dp=4"], image="frozen")
        ref = dict(plan, workers=list("abcd"), descriptors=desc, sizes=[1, 2], base=[1])
        self.assertEqual(run_ds_hw.independent_base(plan, rows, ref)[2], [1])
        for key, value in (("workers", list("1abc")), ("flags", ["--dp=1"]), ("sizes", [1])):
            with self.assertRaises(RuntimeError):
                run_ds_hw.independent_base(plan, rows, dict(ref, **{key: value}))

    def test_real_artifact_replacement_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "boot.aot"
            wrapper = NS(_aot_compilation_path=path, forward=lambda: None)
            hook = object.__new__(compiler.NativeCompilerCacheHook)
            config = object()
            active = []

            @contextmanager
            def current(cfg):
                self.assertIs(cfg, config)
                active.append(cfg)
                try:
                    yield
                finally:
                    self.assertIs(torch.compiler.load_compiled_function, load)
                    active.pop()

            def load(f, **kw):
                self.assertEqual(active, [config])
                return lambda: f.name

            torch = NS(compiler=NS(load_compiled_function=load))
            counter = NS(compilation_counter=NS(num_aot_artifacts_loaded=0))
            with (
                patch.object(compiler_bank, "wrappers", return_value=(wrapper,)),
                patch.object(probes, "compiler_hook", return_value=hook),
                patch.dict(
                    sys.modules,
                    {
                        "torch": torch,
                        "vllm.compilation.counter": counter,
                        "vllm.config": NS(set_current_vllm_config=current),
                    },
                ),
            ):
                for _ in range(2):
                    with self.assertRaises(RuntimeError):
                        probes.boot_artifact(None)
                    path.touch()
                path.write_bytes(b"known AOT payload")
                for case in ("boot_directory", "replacement", "load_attempt", "stale_callable"):
                    row = probes.contamination(NS(model_runner=None, vllm_config=config), case)
                    self.assertFalse(active)
                    self.assertEqual(row["boot_sha256"] != row["staged_sha256"], case == "replacement")
                    self.assertEqual(path.read_bytes(), b"known AOT payload")
                self.assertEqual(counter.compilation_counter.num_aot_artifacts_loaded, 0)

    def test_timing_hook_detaches(self):
        manager = NS(run_fullgraph=lambda: 42)
        worker = NS(rank=0, model_runner=NS(get_model=lambda: None, cudagraph_manager=manager))
        original = manager.run_fullgraph
        event = NS(record=lambda: None, elapsed_time=lambda e: 2.0)
        torch = NS(npu=NS(Event=lambda **kw: event, synchronize=lambda: None))
        with patch.dict(sys.modules, torch=torch):
            probes.probe(worker, "steps_begin")
            self.assertEqual(manager.run_fullgraph(), 42)
            self.assertEqual(probes.probe(worker, "steps_end"), [2])
        self.assertIs(manager.run_fullgraph, original)

    def test_actual_steps_and_error_cleanup(self):
        def request():
            return 1

        session = NS(tp=2, tpot=request, rpc=Mock(side_effect=[None, [[3] * 64, [4] * 64]]))
        row = suites.evaluation(session, 1)
        self.assertEqual(row["step_ms"], [4] * 64)
        session.tpot = Mock(side_effect=ValueError("failed"))
        session.rpc.reset_mock()
        session.rpc.side_effect = [None, [[], []]]
        with self.assertRaises(ValueError):
            suites.evaluation(session, 1)
        self.assertEqual(session.rpc.call_args.args, ("steps_end",))

    def test_overlap_never_uses_installation_probes(self):
        proof = dict(start=1, end=3, jobs=[dict(started=1, finished=3)])

        def run(steps):
            receipt = dict(
                phase_timings=dict(recompile_ms=2000, pause_to_resume_ms=10, invalidate_ms=1),
                witness=dict(probes=[dict(step_ms=[0])]),
            )
            return dict(
                times=[1],
                wall=4,
                step_ms=[steps] * 64,
                run=dict(apply=dict(receipt=receipt, elapsed_ms=2000)),
            )

        runs = {"async": run(3), "serial": run(2)}
        self.assertEqual(metrics.overlap_pair(proof, runs)["step"], 1.5)
        runs["async"]["step_ms"] = []
        with self.assertRaises(RuntimeError):
            metrics.overlap_pair(proof, runs)


class Shadow(unittest.TestCase):
    def test_per_job_fallback_budget(self):
        ranks = [dict(rank=0, compiler_witness=dict(compiler_artifact_digest_after="fx"))]
        job = dict(
            rank=0,
            fx_digest="fx",
            state="READY",
            shadow_backend="npu_context",
            bundles=["a"],
            fallback_count=1,
            fallback_reason="device context required",
            peak_reserved_bytes=2048 * 2**20,
        )
        suites.verify_shadow([job], ranks, 1)
        cpu = dict(job, shadow_backend="cpu_fake", fallback_count=0, peak_reserved_bytes=0,
                   fallback_reason=None)
        suites.verify_shadow([cpu], ranks, 1)
        for invalid in (dict(cpu, fallback_count=1), dict(cpu, peak_reserved_bytes=1)):
            with self.assertRaises(RuntimeError):
                suites.verify_shadow([invalid], ranks, 1)
        for extra in (
            dict(fallback_count=2),
            dict(peak_reserved_bytes=2048 * 2**20 + 1),
            dict(fallback_reason="syntax error"),
            dict(shadow_backend="sync"),
        ):
            with self.assertRaises(RuntimeError):
                suites.verify_shadow([dict(job, **extra)], ranks, 1)
        suites.verify_shadow(
            [dict(job, rank=i) for i in range(4)],
            [dict(ranks[0], rank=i) for i in range(4)],
            4,
        )

    def test_group_registry_and_ascend_cleanup(self):
        state = NS(_GROUPS={})
        ascend = NS(_MC2=None, _MLP_TP=None, _TP=None)
        spec = dict(parallel=dict(tp=1, dp=4, ep=True, rank=2, dp_rank=2, tp_rank=0, ep_rank=2))
        spec["ascend_groups"] = {"_TP": [2]}
        modules = {
            "vllm.distributed": NS(parallel_state=state),
            "vllm.platforms": NS(current_platform=NS()),
            "vllm_ascend.distributed.parallel_state": ascend,
        }
        with patch.dict(sys.modules, modules), HookStack() as stack:
            shadow_factory.install_parallel(spec, stack)
            self.assertEqual(len(state._GROUPS), 9)
            self.assertEqual(ascend._MC2.device_group.size(), 4)
            self.assertEqual(ascend._MLP_TP.cpu_group.size(), 1)
            self.assertIs(state._GROUPS["ep:0"](), state._EP)
            self.assertIs(state._GROUPS["mc2:0"](), ascend._MC2)
        self.assertEqual(vars(state), {"_GROUPS": {}})
        self.assertEqual(vars(ascend), {"_MC2": None, "_MLP_TP": None, "_TP": None})

    def test_distributed_shapes(self):
        for tp, dp, ep in ((2, 1, False), (1, 4, True)):
            for rank in range(tp * dp):
                spec = dict(
                    rank=rank,
                    tp=tp,
                    dp=dp,
                    ep=ep,
                    tp_rank=rank % tp,
                    dp_rank=rank // tp,
                    ep_rank=rank if ep else 0,
                )
                groups = shadow_factory.rank_groups(spec)
                self.assertEqual(groups["_TP"].world_size, tp)
                self.assertEqual(groups["_DP"].world_size, dp)
                self.assertEqual(groups["_EP"].rank_in_group, spec["ep_rank"])
                self.assertTrue(groups["_PP"].is_first_rank and groups["_PP"].is_last_rank)
                with self.assertRaises(RuntimeError):
                    shadow_factory.rank_groups(dict(spec, tp_rank=tp))

    @unittest.skipUnless(find_spec("torch"), "requires CPU PyTorch")
    def test_fake_parameter_shapes_without_groups_or_weights(self):
        # Real CPU FakeTensorMode with an in-memory distributed model constructor.
        subprocess.run(
            [
                sys.executable,
                "-c",
                r"""
import torch,sys,tempfile
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
from tools.v2_950dt_verify import shadow_factory as factory
from vllm_ascend_hotswap.adapters.hooks import HookStack
from torch._subclasses.fake_tensor import FakeTensorMode
state=NS()
def model(vllm_config):
    from vllm.platforms import current_platform
    assert current_platform.current_device()==torch.device("cpu")
    p=vllm_config.parallel_config
    assert p.rank==state._WORLD.rank_in_group and p.data_parallel_size==state._DP.world_size
    layer=torch.nn.Linear(32,32//state._TP.world_size,bias=False)
    def post():
        layer.weight=torch.nn.Parameter(layer.weight.t())
    layer.process_weights_after_loading=post
    return layer
def engine(**kw):
    assert kw["data_parallel_size"]==state._DP.world_size
    if state._DP.world_size == 1:
        assert not {"data_parallel_rank", "data_parallel_rank_local", "data_parallel_size_local"} & kw.keys()
    else:
        assert kw["data_parallel_rank"]==kw["data_parallel_rank_local"]==state._DP.rank_in_group
        assert kw["data_parallel_size_local"]==state._DP.world_size
    return NS(create_engine_config=lambda:NS(parallel_config=NS(),model_config=NS(
        hf_config=NS(to_dict=lambda:{}),dtype=torch.float32)))
modules={"vllm.engine.arg_utils":NS(EngineArgs=engine),"vllm.distributed":NS(parallel_state=state),
         "vllm.platforms":NS(current_platform=NS()),
         "vllm.model_executor.model_loader.utils":NS(initialize_model=model),
         "vllm.config":NS(set_current_vllm_config=lambda cfg:nullcontext()),
         "vllm.compilation.backends":NS(VllmBackend=lambda cfg:cfg)}
with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,modules),patch.dict("os.environ",ASCEND_RT_VISIBLE_DEVICES=""):
    Path(d,"config.json").write_text("{}")
    for tp,dp,ep in ((2,1,False),(1,4,True)):
        for r in range(tp*dp):
            spec=dict(parallel=dict(tp=tp,dp=dp,ep=ep,rank=r,tp_rank=r%tp,dp_rank=r//tp,ep_rank=r if ep else 0),
                factory_config=dict(model=d,tensor_parallel_size=tp,enable_expert_parallel=ep),model={},
                parameters={"weight":dict(shape=[32//tp,32],stride=[32,1],dtype="torch.float32")})
            with HookStack() as stack,FakeTensorMode() as fake:
                factory.install_parallel(spec,stack)
                fn,args,_,backend=factory.build(spec,fake)
                assert fn.__self__.weight.fake_mode is fake and args[0].fake_mode is fake
                assert not torch.distributed.is_initialized()
                comm=state._EP.device_communicator
                assert comm.combine(comm.dispatch(*args)[0]) is args[0]
                assert state._TP.broadcast(comm.all_to_all(args[0])) is args[0]
                spec["factory_config"]["quantization"]="ascend" if tp==2 else "deepseek_v4_fp8"
                spec["parameters"]["weight"].update(shape=[32,32//tp],stride=[1,32])
                fn,_,_,_=factory.build(spec,fake)
                assert fn.__self__.weight.fake_mode is fake and fn.__self__.weight.stride()==(1,32)
                spec["parameters"]["weight"]["shape"]=[33,32]
                try: factory.build(spec,fake)
                except RuntimeError as exc: assert "parameter mismatch" in str(exc)
                else: raise AssertionError("bad local shape")
            assert not vars(state)
""",
            ],
            check=True,
        )

    def test_per_rank_and_per_candidate(self):
        s = NS(tp=2, tx=NS(cancel_prepare=AsyncMock()))
        changes = []

        def edit(i, norm):
            return ModulePatch("a", "a.py", "x=0", f"x={i + 1}")

        async def reference(s, change):
            changes.append(change.modules[0].new_source)
            ranks = [
                dict(rank=i, compiler_witness=dict(compiler_artifact_digest_after=f"{len(changes)}-{i}"))
                for i in range(2)
            ]
            return dict(apply=dict(receipt=dict(witness=dict(ranks=ranks))))

        async def shadow(s, change):
            jobs = [
                dict(
                    rank=i,
                    fx_digest=f"{len(changes)}-{i}",
                    shadow_backend="npu_context",
                    fallback_count=1,
                    fallback_reason="device context required",
                    peak_reserved_bytes=2048 * 2**20,
                    state="READY",
                    bundles=["unit"],
                )
                for i in range(2)
            ]
            return dict(jobs=jobs, fx=[[dict(fx=j["fx_digest"])] for j in jobs])

        with (
            patch.object(suites, "equivalent", side_effect=edit),
            patch.object(suites, "pair", reference),
            patch.object(suites, "shadow", shadow),
            patch.object(suites, "atomic"),
        ):
            asyncio.run(suites.shadow_matrix(s, False))
        self.assertEqual(len(set(changes)), 3)
        self.assertEqual(s.tx.cancel_prepare.await_count, 3)

    def test_shadow_failure_cannot_pass(self):
        ranks = [
            dict(rank=i, compiler_witness=dict(compiler_artifact_digest_after=str(i))) for i in range(4)
        ]
        jobs = [
            dict(rank=i, fx_digest=str(i), state="READY", shadow_backend="cpu_fake", bundles=["x"],
                 fallback_count=0, peak_reserved_bytes=0)
            for i in range(4)
        ]
        for invalid in (
            jobs[:-1],
            jobs[:3] + [jobs[0]],
            jobs[:3] + [dict(jobs[3], fx_digest="0")],
            jobs[:3] + [dict(jobs[3], bundles=[])],
            jobs[:3] + [dict(jobs[3], state="FAILED")],
        ):
            with self.assertRaises(RuntimeError):
                suites.verify_shadow(invalid, ranks, 4)


SILU = """class AscendSiluAndMul:
    def forward_oot(self, x):
        return torch_npu.npu_swiglu(x)
"""
BAD = ModulePatch("activation", "activation.py", SILU, SILU.replace("swiglu(x)", "swiglu(x) * 0.99"))


class Server:
    generation = "test"
    observing = False
    staged = False
    cancelled = False
    committed = None
    ticks = 0

    def completion(self, prompt, n):
        self.ticks += 98 if self.staged else 100
        return [7] * n

    def ranks(self, **extra):
        return [
            dict(
                rank=i,
                incarnation=dict(
                    rank=i,
                    worker_uuid=str(i),
                    device_uuid="dev",
                    pid=i + 1,
                    proc_start_time=1,
                    container_ns="ns",
                    node_uuid="node",
                    param_pointers_digest="ptr",
                ),
                **extra,
            )
            for i in range(2)
        ]

    def control(self, action, tx_id=None, **kw):
        if action == "ping":
            return dict(results=self.ranks(ok=True, dp_rank=0, generation=self.generation))
        if action == "tx_inspect":
            self.committed = None
            return self.ranks(version="Base", logical_state=dict(version="Base"), op="inspect")
        if action == "tx_stage":
            src = kw["intent"]["modules"][0]["new_source"]
            if "0.99" in src:
                return dict(error="Top-20 support or order mismatch")
            if "if True" in src:
                return dict(error="invalid recompile")
            self.staged = True
            return dict(
                tx_id=tx_id,
                state="VERIFIED_TRIAL",
                committed_version="Base",
                serving_version="hot",
                witness=dict(ok=True, ranks=self.ranks(version="hot", pending_tx=tx_id)),
            )
        if action == "tx_observe_start":
            self.observing = True
            return dict(tx_id=tx_id, observing=True)
        if action == "tx_observe_stop":
            self.observing = False
            return dict(
                tx_id=tx_id,
                observing=False,
                ranks=self.ranks(
                    version="hot",
                    graph_replays=63,
                    decode_python_calls=0,
                    symbol_bucket_markers={"op": {"1": 63}},
                ),
            )
        if action == "tx_abort":
            self.staged = False
            return dict(
                tx_id=tx_id,
                state="RESTORED",
                committed_version="Base",
                serving_version="Base",
                restored=dict(ok=True, restore_accuracy_passed=True, ranks=self.ranks()),
                evidence_ref=None,
            )
        if action == "tx_commit":
            self.staged = False
            self.committed = dict(
                tx_id=tx_id,
                state="COMMITTED",
                committed_version="hot",
                serving_version="hot",
                evidence_ref=kw["evidence_ref"],
            )
            return self.committed
        if action == "tx_status":
            if not tx_id:
                return dict(head="Base", pending=self.staged)
            record = {}
            if self.committed:
                record = dict(
                    decision="commit",
                    receipt=self.committed,
                    state="COMMITTED",
                    evidence_ref=self.committed["evidence_ref"],
                )
            return dict(
                tx_id=tx_id,
                trial_open=self.staged,
                recovery_required=False,
                pending=False,
                committed_version="hot",
                serving_version="hot",
                record=record,
            )
        if action == "tx_prepare_next":
            assert self.staged and kw["intent"]["modules"] and not self.observing
            return self.ranks(state="RUNNING")
        if action == "tx_cancel_prepare":
            self.cancelled = True
            return self.ranks(state="CANCELLED", bundles=[])
        if action == "tx_prepare_status":
            return (
                self.ranks(state="CANCELLED", bundles=[])
                if self.cancelled
                else self.ranks(state="READY", bundles=["real-compile"], fx_digest="fx")
            )
        raise AssertionError(action)


class RedRSI(unittest.TestCase):
    def test_explicit_numeric_error(self):
        for error in (
            "rank mismatch",
            "stale epoch",
            "drift",
            "mismatch",
            "incorrect token count",
            "missing Top-20",
            "KL parser failed",
            "rank mismatch KL=0",
            "invalid recompile",
            "probe timeout",
        ):
            self.assertFalse(cases.expected_rejection(2, dict(error=error)))
        for error in (
            "KL drift",
            "Top-20 support or order mismatch",
            "logit mismatch",
            "numerical parity failed",
        ):
            self.assertTrue(cases.expected_rejection(2, dict(error=error)))
            self.assertFalse(cases.expected_rejection(3, dict(error=error)))

    def test_equivalence_no_extra_ops(self):
        source = cases.same_kernel(BAD).new_source
        self.assertEqual(source.count("npu_swiglu"), 1)
        self.assertNotIn(" * ", source)
        calls = []
        ns = dict(torch_npu=NS(npu_swiglu=lambda x, dim=-1, /: calls.append(dim)))
        exec(source, ns)
        for ndim in (2, 3):
            ns["AscendSiluAndMul"]().forward_oot(NS(ndim=ndim))
        self.assertEqual(calls, [1, 2])

    def test_frozen_evaluate_r1_to_r8_with_real_failing_git_hook(self):
        server = Server()
        cold = []

        def verify(i):
            cold.append(i)
            return True

        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch.object(cases, "policy", return_value=lambda root: 0),
            patch.object(cases.probes, "source", return_value=(None, None, BAD)),
            patch.object(cases, "equivalent", return_value=replace(BAD, new_source=SILU + "# successor")),
            patch.object(cases, "time", NS(monotonic=lambda: server.ticks, sleep=Mock())),
            patch.object(cases, "evaluate", wraps=cases.evaluate) as evaluate,
        ):
            cases.run(lambda: server, [dict(prompts=["golden"])], [7] * 64, verify)
            self.assertEqual(evaluate.call_count, 8)
            self.assertEqual(cold, [7, 1])
            rows = {i: json.loads(Path(f"HW-19/R{i}.json").read_text()) for i in range(1, 9)}
            self.assertEqual(len({r["tx_id"] for r in rows.values()}), 8)
            self.assertEqual(rows[1]["minimum_gain_pct"], 1.2)
            self.assertEqual(rows[1]["matched"], [98000] * 3)
            self.assertEqual(rows[1]["full"], [98000] * 5)
            self.assertNotIn("baseline_injection", rows[1])
            self.assertEqual(rows[4]["decision"], "Full Benchmark")
            self.assertEqual(rows[5]["intent"]["launch_updates"], {"max_num_batched_tokens": 512})
            self.assertIn("HW19_R6_REFUSAL", rows[6]["git"]["stderr"])
            self.assertEqual(rows[6]["parent"], rows[6]["git"]["head"])
            self.assertEqual(rows[6]["tx_abort"]["state"], "RESTORED")
            self.assertEqual(rows[7]["calls"][-2:], ["tx_commit", "tx_status"])
            self.assertTrue(rows[8]["successor"]["modules"])
            self.assertTrue(server.cancelled)
            for i in (1, 4, 5, 6, 7, 8):
                self.assertEqual(rows[i]["calls"].count("tx_observe_stop"), 1)
                self.assertFalse(rows[i]["tx_observe_stop"]["observing"])

    def test_honest_r1_miss_preserves_r2_to_r8(self):
        server = Server()

        def no_gain(*args):
            server.ticks += 100
            return [7] * 64

        server.completion = no_gain
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch.object(cases, "policy", return_value=lambda root: 1.2),
            patch.object(cases.probes, "source", return_value=(None, None, BAD)),
            patch.object(cases, "equivalent", return_value=BAD),
            patch.object(cases, "time", NS(monotonic=lambda: server.ticks, sleep=Mock())),
        ):
            with self.assertRaisesRegex(RuntimeError, "R1 failed: Full Benchmark"):
                cases.run(lambda: server, [dict(prompts=["golden"])], [7] * 64, lambda i: True)
            for i in range(1, 9):
                row = json.loads(Path(f"HW-19/R{i}.json").read_text())
                self.assertTrue(row["tx_id"] and row["decision"])
                if i == 1:
                    self.assertEqual(row["baseline"], row["full"])
                    self.assertNotIn("tx_commit", row)
                    self.assertEqual(row["tx_abort"]["state"], "RESTORED")

    def test_resident_hook_blocks_timing(self):
        consumer = object.__new__(cases.Consumer)
        consumer.observing = True
        with self.assertRaisesRegex(RuntimeError, "hooks"):
            consumer.measure("full", 5)
