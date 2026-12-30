"""Offline regressions for the v21_0925 campaign. No device or remote calls."""

import importlib.util
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tools.v2_950dt_verify import metrics, probes, redrsi_cases, suites, run_campaign_60m as campaign
from tools.v2_950dt_verify.live import intent
from vllm_ascend_hotswap.adapters import vllm_ascend as va
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.core.tiering import plan_patch
from vllm_ascend_hotswap.core.types import AdapterCapabilities, ConsistencyError, PhaseTimings, to_wire

if __package__:
    from . import test_wave1
else:
    import test_wave1


class AscendRMSNorm:
    def forward_oot(self, x, residual=None):
        if residual is not None:
            return x + residual, residual
        return x * 2


class AscendGemmaRMSNorm(AscendRMSNorm):
    def forward_oot(self, x, residual=None):
        return super().forward_oot(x, residual)


def sites(cls):
    first, qk, last, vision = [cls() for _ in range(4)]
    for m in (first, qk, last, vision):
        m._forward_method = m.forward_oot
    rows = [
        ("model.norm", last),
        ("visual.layers.0.input_layernorm", vision),
        ("model.layers.0.self_attn.q_norm", qk),
        ("model.layers.0.input_layernorm", first),
    ]
    worker = object.__new__(va.VllmWorker)
    worker.model = NS(named_modules=lambda: iter(rows))
    worker.runner = worker.binder = None
    worker.plan = NS(requires_compiler_invalidation=True)
    worker.clean = False
    return worker, first, qk, last, vision


def cpu_aot():
    import torch
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func
    from vllm_ascend_hotswap.adapters.markers import ROUTES, compiled_touch, validate_storage

    op = compiled_touch()
    hits = torch.zeros(1, dtype=torch.int64)
    validate_storage(({"attention": {"1": hits}}, {}))
    captured = []

    def run(x):
        op(0)
        return x.sin()

    def lower(gm, inputs):
        gm.graph.eliminate_dead_code()
        gm.recompile()
        calls = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        assert calls.count(op) == 1 and not any("with_effects" in str(c) for c in calls)
        assert not any(k in str(c) for c in calls for k in ("clone", "copy", "contiguous"))
        captured.append(pickle.dumps(gm))
        return make_boxed_func(gm.forward)

    x = torch.ones(2)
    with patch.dict(ROUTES, {0: hits}):
        # Inspect the actual post-functionalization graph and execute both
        # the boxed FX graph and the optimized CPU backend twice.
        for backend in (aot_autograd(fw_compiler=lower), "inductor"):
            compiled = torch.compile(run, backend=backend, fullgraph=True)
            for _ in range(2):
                before = hits.item()
                torch.testing.assert_close(compiled(x), x.sin())
                assert hits.item() == before + 1
        assert len(captured) == 1


def cpu_dynamo():
    import torch
    from vllm_ascend_hotswap.adapters.markers import ROUTES, compiled_touch

    worker, first, qk, last, _ = sites(AscendRMSNorm)
    graphs = []

    def backend(gm, inputs):
        graphs.append(list(gm.graph.nodes))
        return gm.forward

    def run(x):
        hidden = first._forward_method(x)
        hidden = qk._forward_method(hidden)
        hidden, _ = last._forward_method(hidden, x)
        return hidden

    # Control: the old void tail is not by itself proof of a None model return.
    marker = compiled_touch()

    def old_tail(x):
        result = last._forward_method(qk._forward_method(first._forward_method(x)), x)
        marker(0)
        return result[0]

    x = torch.ones((1, 8))
    assert torch.equal(torch.compile(old_tail, backend=backend, fullgraph=True)(x), x * 5)
    assert [n for n in graphs[0] if n.op == "call_function"][-1].target is marker
    graphs.clear()
    hits = torch.zeros(1, dtype=torch.int64)
    with HookStack() as stack, patch.dict(ROUTES, {0: hits}):
        worker._patch_one(stack, __name__ + ".AscendRMSNorm.forward_oot", 0)
        compiled = torch.compile(run, backend=backend, fullgraph=True)
        for i in (1, 2):
            x = torch.full((1, 8), float(i))
            assert torch.equal(compiled(x), x * 5)
        assert hits.item() == 2 and len(graphs) == 1
        calls = [n for n in graphs[0] if n.op == "call_function"]
        assert calls[0].target is compiled_touch() and not calls[0].users
        assert calls[-1].target is not compiled_touch() and graphs[0][-1].op == "output"


class Norms(unittest.TestCase):
    def test_pickle_safe_impure_registration(self):
        from vllm_ascend_hotswap.adapters import markers

        effects = set()
        operator = len  # Pickleable stand-in for an OpOverload.

        def custom_op(name, *, mutates_args, schema):
            self.assertEqual(
                (name, mutates_args, schema), ("vahs_witness::mark_slot", (), "(int slot_id) -> ()")
            )
            return lambda impl: NS(register_fake=lambda fn: fn, impl=impl)

        torch = NS(
            library=NS(custom_op=custom_op),
            fx=NS(node=NS(has_side_effect=effects.add)),
            ops=NS(vahs_witness=NS(mark_slot=NS(default=operator))),
        )
        with patch.dict(sys.modules, torch=torch), patch.dict(vars(markers.compiled_touch), clear=True):
            op = markers.compiled_touch()
            # A dead pure node disappears. The registered void op stays even
            # with no output users, including after serialization.
            nodes = pickle.loads(pickle.dumps([(op, 0), (abs, 0)]))
            self.assertEqual([fn for fn, users in nodes if users or fn in effects], [operator])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
    def test_real_aot_pickle_dce_and_inductor(self):
        env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
        if sys.platform == "darwin":
            env["DYLD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (env.get("DYLD_LIBRARY_PATH"), "/usr/lib"))
            )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys;sys.path.insert(0,'tests');import test_950dt_remediation as t;t.cpu_aot()",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            env=env,
        )

    def test_marker_site_and_contract(self):
        for cls in (AscendRMSNorm, AscendGemmaRMSNorm):
            worker, first, qk, last, vision = sites(cls)
            events = []
            original = cls.forward_oot
            with HookStack() as stack, patch.object(va, "compiled_touch", return_value=events.append):
                worker._patch_one(stack, __name__ + "." + cls.__name__ + ".forward_oot", 0)
                self.assertEqual(last._forward_method(2, 3), (5, 3))
                self.assertEqual(first._forward_method(2, residual=3), (5, 3))
                self.assertEqual(qk._forward_method(2), 4)
                self.assertEqual(vision._forward_method(2), 4)
                self.assertEqual(events, [])
                self.assertEqual(first._forward_method(2, None), 4)
                self.assertEqual(events, [0])
            self.assertIs(first._forward_method.__func__, original)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
    def test_real_dynamo(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys;sys.path.insert(0,'tests');import test_950dt_remediation as t;t.cpu_dynamo()",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_live_norm_not_final_or_gated(self):
        layernorm = NS(AscendRMSNorm=AscendRMSNorm, AscendGemmaRMSNorm=AscendGemmaRMSNorm)
        with patch.object(probes, "import_module", return_value=layernorm):
            for cls in (AscendGemmaRMSNorm, AscendRMSNorm):
                model = sites(cls)[0].model
                self.assertEqual(
                    probes.live_norm(model),
                    dict(name=cls.__name__, path="model.layers.0.input_layernorm"),
                )
            with self.assertRaises(ConsistencyError):
                probes.live_norm(NS(named_modules=lambda: [("model.norm", AscendRMSNorm())]))
            with self.assertRaises(RuntimeError):
                probes.live_norm(NS(named_modules=lambda: [("model.layers.0.input_layernorm", object())]))

    def test_tp2_patterns_and_unfused_edits(self):
        caps = AdapterCapabilities(
            "vllm_ascend", "FULL_DECODE_ONLY", "3", False, (1, 2, 4), supports_compiler_invalidation=True
        )
        modules = {}
        sources = {}
        for name, op in {**probes.NORM_OPS, "AscendSiluAndMul": "torch_npu.npu_swiglu"}.items():
            silu = name == "AscendSiluAndMul"
            key = "vllm_ascend.ops." + ("activation" if silu else "layernorm")
            mod = modules.setdefault(key, ModuleType(key))
            method = "    def forward_oot(self, x, residual=None):\n"
            if silu:
                method += "        return torch_npu.npu_swiglu(x)\n"
            else:
                method += "        if residual is not None:\n            return torch_npu.npu_add_rms_norm(x, residual), residual\n"
                method += f"        return {op}(x, self.weight, self.variance_epsilon)\n"
            src = f"class {name}:\n" + method
            exec(src, vars(mod))
            cls = getattr(mod, name)
            sources[cls] = src
            sources[cls.forward_oot] = method
        with (
            patch.dict(sys.modules, modules),
            patch.object(probes.inspect, "getsource", side_effect=sources.__getitem__),
        ):
            for name, op in probes.NORM_OPS.items():
                variants = suites.patterns(name)
                self.assertEqual(set(variants), {"independent", "same", "cross", "triton"})
                norm = variants["independent"][1]
                self.assertIn(op + "(((x * 2.0) / 2.0)", norm.new_source)
                self.assertIn("npu_add_rms_norm(x, residual)", norm.new_source)
                for case, changes in variants.items():
                    plan = plan_patch(intent(modules=changes), caps)
                    self.assertTrue(plan.requires_compiler_invalidation, case)
                    self.assertEqual(len(plan.executable_targets), 2, case)
                    self.assertEqual(plan.affected_buckets, (1, 2, 4))
                    if case == "independent":
                        self.assertIn(
                            norm.module_name + "." + name + ".forward_oot", plan.executable_targets
                        )
                drift = probes.source(name)[2]
                self.assertIn("npu_add_rms_norm(x, residual)", drift.new_source)
                self.assertEqual(drift.new_source.count("+ 1e-2"), 1)


class Rollback(unittest.IsolatedAsyncioTestCase):
    async def test_actual_active_window(self):
        base = test_wave1.Transactions()
        base.setUp()
        self.addCleanup(base.f.stack.close)
        self.addCleanup(base.tx.close)
        base.compiled()
        await base.tx.apply(base.intent)
        clock = 0
        witness = base.tx._witness

        async def measured(stage, *args, **kw):
            nonlocal clock
            if stage == "active":
                clock += 2_500_000_000
            return await witness(stage, *args, **kw)

        with (
            patch.object(base.tx, "_witness", measured),
            patch("vllm_ascend_hotswap.core.tx.monotonic_ns", side_effect=lambda: clock),
        ):
            row = await base.tx.rollback()
        self.assertTrue(row.phase_timings.phase_sum_valid)
        wire = to_wire(row)
        self.assertEqual(wire["elapsed_ms"], 2500)
        self.assertEqual(wire["phase_timings"]["witness_ms"], 2500)
        missing = metrics.rollback_metrics(wire, 2630, [dict(id="bs4"), dict(id="top20")])
        self.assertFalse(missing["rollback_correctness_ok"])
        for elapsed in (2630, 3200):
            score = metrics.rollback_metrics(wire, elapsed)
            self.assertEqual((score["switch_ms"], score["witness_ms"]), (0, 2500))
            self.assertTrue(score["rollback_correctness_ok"])
            self.assertFalse(score["rollback_sla_600ms_ok"] or score["hw11_ok"])
            with self.assertRaises(RuntimeError):
                metrics.snapshot_switch_ms(wire, elapsed)

        wire["phase_timings"] = to_wire(PhaseTimings(wall_ms=130))
        wire["elapsed_ms"] = wire["switch_ms"] = 130
        self.assertEqual(metrics.snapshot_switch_ms(wire, 599.99), 130)
        with self.assertRaises(RuntimeError):
            metrics.snapshot_switch_ms(wire, 600)
        with patch.dict(wire["phase_timings"], switch_ms=-1), self.assertRaises(RuntimeError):
            metrics.snapshot_switch_ms(wire, 500)
        for target, changes in (
            (wire, dict(version="other")),
            (wire, dict(capture_profile_ms=[{"acl_capture_ms": 1}])),
            (wire["witness"], dict(probes=wire["witness"]["probes"][:1])),
            (wire["witness"]["probes"][-1], dict(mean_kl=1e-7)),
            (wire["witness"]["ranks"][0]["compiler_witness"], dict(compiler_source="fresh_compile")),
            (wire["witness"]["ranks"][0]["compiler_witness"], dict(backend_compilations_delta=1)),
        ):
            with patch.dict(target, changes):
                score = metrics.rollback_metrics(wire, 500)
                self.assertTrue(score["rollback_sla_600ms_ok"])
                self.assertFalse(score["rollback_correctness_ok"] or score["hw11_ok"])
                with self.assertRaises(RuntimeError):
                    metrics.snapshot_switch_ms(wire, 500)


class Campaign(unittest.TestCase):
    def test_rejection(self):
        for reason in ("Top-20 support or order mismatch", "support", "order", "mismatch", "drift", "KL"):
            self.assertTrue(redrsi_cases.expected_rejection(2, dict(reasons=[reason])))
        self.assertFalse(redrsi_cases.expected_rejection(2, dict(error="stale epoch")))
        self.assertFalse(redrsi_cases.expected_rejection(2, dict(state="VERIFIED_TRIAL", error="drift")))
        self.assertFalse(redrsi_cases.expected_rejection(3, dict(error="Top-20 mismatch")))

    def test_reuse_all_nine_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "prior", Path(tmp) / "new"
            arms = [row[0] for row in campaign.SLOTS]
            for arm in arms:
                p = src / arm
                p.mkdir(parents=True)
                (p / (arm + ".json")).write_text('{"ok":true}')
                (p / "stale.sqlite").touch()
                (p / "stale.sqlite-wal").touch()
            (src / "runtime" / "restart.json").write_text('{"ok":true}')
            self.assertEqual(campaign.reuse_slots(src, dst, arms), set(arms))
            self.assertFalse(list(dst.rglob("*.sqlite*")))
            self.assertEqual(len(list(dst.rglob("*.json"))), 10)

    def test_failed_results_not_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "prior", Path(tmp) / "new"
            p = src / "runtime"
            p.mkdir(parents=True)
            (p / "runtime.json").write_text('{"ok":true}')
            (p / "control.sqlite").touch()
            (p / "dirty").touch()
            for bad in (None, '{"ok":false}', "bad", "null", '{"ok":1}', json.dumps({"ok": "true"})):
                if bad:
                    (p / "restart.json").write_text(bad)
                self.assertFalse(campaign.reuse_slots(src, dst, ["runtime"]))
                self.assertFalse(dst.exists())
