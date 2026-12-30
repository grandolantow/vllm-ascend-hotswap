"""Round 4 regressions. No device runtime, model weights or network required."""

from collections import Counter
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

from tools.v2_950dt_verify import probes, shadow_factory
from vllm_ascend_hotswap import ConsistencyError
from vllm_ascend_hotswap.adapters import compiler, shadow_compiler
from vllm_ascend_hotswap.adapters.fingerprint import Semantic
from vllm_ascend_hotswap.core.graph_bank import Bank

if __package__:
    from . import test_v2
else:
    import test_v2


def real_symbolic_cycle():
    import gc
    import torch
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch._subclasses.fake_tensor import FakeTensorMode

    prior = ShapeEnv()
    prior.guards.append("boot")
    owners = Counter()
    resources = compiler.CompileResources([], torch._dynamo, owners)
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    size = env.create_unbacked_symint()
    with mode:
        fake = torch.empty((size,))
    node = torch.fx.Graph().placeholder("x")
    node.meta["val"] = fake
    env.tracked_fakes = [fake]
    env.fake_tensor_cache["key"] = fake
    mode.dispatch_cache = {"key": fake}
    envref, fakeref = weakref.ref(env), weakref.ref(fake)
    foreign = torch.fx.Graph().placeholder("outside")
    foreign.meta["external"] = True
    gm = NS(graph=node.graph)
    resources.track_graph(gm)
    resources.finish([])
    shared = compiler.CompileResources([], torch._dynamo, owners)
    shared.track_graph(gm)
    shared.finish([])
    assert not resources._prior_cycle_ids
    bank = Bank("resident")
    resources.attach(bank)
    resources()
    assert node.meta["val"] is fake and size.node.shape_env is env
    assert mode.shape_env is env and env.tracked_fakes[0] is fake
    later = ShapeEnv()
    later.guards.append("other bank")
    bank.release_hooks.pop()()
    assert not resources._cycle_refs
    assert env.tracked_fakes and mode.dispatch_cache
    shared()
    assert not owners
    assert env.tracked_fakes == [fake] and env.fake_tensor_cache["key"] is fake
    assert mode.dispatch_cache["key"] is fake
    assert mode.shape_env is env and size.node.shape_env is env
    assert node.meta["val"] is fake and foreign.meta == {"external": True}
    assert mode.fake_tensor_converter is not None
    assert prior.guards == ["boot"] and later.guards == ["other bank"]
    # Drop this caller-owned cycle explicitly, then retire an orphaned one.
    env.tracked_fakes.clear()
    env.fake_tensor_cache.clear()
    mode.dispatch_cache.clear()
    del env, mode, size, fake, node, gm
    gc.collect()
    assert envref() is None and fakeref() is None

    def orphan():
        journal = compiler.CompileResources([], torch._dynamo, owners)
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        with mode:
            fake = torch.empty((env.create_unbacked_symint(),))
        env.tracked_fakes = [fake]
        env.fake_tensor_cache["key"] = fake
        mode.dispatch_cache = {"key": fake}
        journal.track_graph(NS(graph=NS(nodes=[NS(meta={"val": fake})])))
        journal.finish([])
        return journal, weakref.ref(env), weakref.ref(mode), weakref.ref(fake)

    for keep in ("env", "mode", "cache"):
        journal, envref, moderef, fakeref = orphan()
        if keep == "cache":
            held = moderef().dispatch_cache
        else:
            held = envref() if keep == "env" else moderef()
        gc.collect()
        journal()
        assert envref().tracked_fakes[0] is fakeref()
        assert envref().fake_tensor_cache["key"] is fakeref()
        assert moderef().dispatch_cache["key"] is fakeref()
        if keep == "cache":
            assert moderef().dispatch_cache is held
        moderef().dispatch_cache.clear()
        envref().fake_tensor_cache.clear()
        envref().tracked_fakes.clear()
        del held

    journal, envref, moderef, fakeref = orphan()
    gc.collect()
    assert envref() is not None and moderef() is not None and fakeref() is not None
    journal()
    assert envref() is None and moderef() is None and fakeref() is None


class CycleOwnership(unittest.TestCase):
    def test_cpu_symbolic_cycle(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys;sys.path.insert(0,'tests');from test_wave0_round4 import real_symbolic_cycle;real_symbolic_cycle()",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
            check=True,
        )

    def test_eviction_finalizers_belong_to_one_compile(self):
        def evict_fake_tensor_cache_key(*, key):
            raise AssertionError("detach must not execute callbacks")

        evict_fake_tensor_cache_key.__module__ = "torch._subclasses.fake_tensor"

        def register(fn):
            fin = weakref.finalize(self, partial(fn, key=object()))
            self.addCleanup(fin.detach)
            return fin

        prior = register(evict_fake_tensor_cache_key)
        first = compiler.CompileResources([], NS(utils=NS()), Counter())
        owned = register(evict_fake_tensor_cache_key)

        def foreign(**kw):
            pass

        foreign.__name__ = "evict_fake_tensor_cache_key"
        unrelated = register(foreign)
        first.finish([])
        bank = Bank("shared")
        first.attach(bank)
        first()
        self.assertTrue(owned.alive)
        second = compiler.CompileResources([], NS(utils=NS()), Counter())
        other = register(evict_fake_tensor_cache_key)
        second.finish([])
        bank.release_hooks.pop()()
        self.assertFalse(owned.alive)
        self.assertTrue(prior.alive and unrelated.alive and other.alive)
        second()
        self.assertFalse(other.alive)
        self.assertTrue(prior.alive and unrelated.alive)


class DecodeSuffix(unittest.TestCase):
    def test_measured_dimensions_and_each_bookkeeping_kernel(self):
        prefix = [f"p{i}" for i in range(130)]
        step = [f"k{i}" for i in range(85)]
        for kernel in (
            "_apply_write_kernel",
            "_zero_kv_blocks_kernel",
            "aclnnInplaceZero_ZerosLikeAiCore_ZerosLike",
            "aclnnInplaceFillScalar_FillAiCore_Fill",
        ):
            start = prefix[:3] + [kernel] * 3 + prefix[3:]
            self.assertEqual(probes.decode_kernels([start], [prefix + step * 16]), [[85] * 16])
            self.assertEqual(probes.decode_kernels([prefix], [start + step * 16]), [[85] * 16])

    def test_reject_wrong_order_unknown_kernel_excess_and_nonperiodic_tail(self):
        zero = "_zero_kv_blocks_kernel"
        tail = ["a", "b"] * 16
        for start, trace in (
            (["p", "q"], ["q", "p"] + tail),
            (["p", "unlisted"], ["p"] + tail),
            ([zero] * 17 + ["p"], ["p"] + tail),
            (["p", zero], ["p"] + tail[:-1] + ["bad"]),
        ):
            with self.subTest(start=start), self.assertRaisesRegex(RuntimeError, "prefill trace changed"):
                probes.decode_kernels([start], [trace])

    def test_ambiguous_periods_rejected_but_exact_prefix_has_priority(self):
        zero = "_zero_kv_blocks_kernel"
        trace = ["p"] + [zero] * 32
        # Both widths 1 and 2 leave legal initialization prefixes.
        with self.assertRaisesRegex(RuntimeError, "prefill trace changed"):
            probes.decode_kernels([["p", "_apply_write_kernel"]], [trace])
        self.assertEqual(probes.decode_kernels([["p"]], [trace]), [[2] * 16])
        with self.assertRaisesRegex(RuntimeError, "unresolved step boundaries"):
            probes.decode_kernels([["p", zero]], [trace])


class ShadowConstruction(unittest.TestCase):
    def test_conflicting_path_precision_cannot_select_w8a8(self):
        for precision in ("FP8", "W4A16", "BF16", "FP16"):
            path = f"/models/W8A8/DeepSeek-{precision}"
            self.assertFalse(compiler.is_w8a8(NS(), path))
            self.assertFalse(compiler.is_w8a8(NS(model_config=NS(model=path))))
        self.assertTrue(compiler.is_w8a8(NS(), "/models/W8A8/Qwen"))
        self.assertTrue(compiler.is_w8a8(NS(quant_type="W8A8"), "/models/BF16"))

    def test_both_shadows_skip_nz_only_during_post_load_even_on_failure(self):
        original = Mock(return_value=True)
        utils = NS(_should_trans_nz=original)
        model = NS(parameters=lambda: [], buffers=lambda: [])

        def process():
            self.assertFalse(utils._should_trans_nz("weight", dtype="int8"))
            if fail:
                raise RuntimeError("layout failed")

        model.process_weights_after_loading = process
        with patch.dict(sys.modules, {"vllm_ascend.utils": utils, "torch": NS(no_grad=nullcontext)}):
            for device, fail in (("cpu", False), ("cpu", True), ("npu", False), ("npu", True)):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "layout failed"):
                        shadow_factory._post_load(model, None, object(), device)
                else:
                    shadow_factory._post_load(model, None, object(), device)
                self.assertIs(utils._should_trans_nz, original)
        original.assert_not_called()

    def test_adapt_patch_precedes_parameter_inventory(self):
        events = []

        def adapt_patch(*, is_global_patch):
            events.append(("adapt", is_global_patch))

        properties = {"_NUM_AICORE": 32, "_NUM_VECTORCORE": 64, "_UB_SIZE_BYTES": 196608}
        triton = NS(init_device_properties_triton=Mock())

        def initialize_model(vllm_config):
            self.assertEqual({k: getattr(triton, k) for k in properties}, properties)
            expected = [("adapt", False), "fusion", ("custom", cfg)]
            if os.getenv("ASCEND_RT_VISIBLE_DEVICES"):
                expected.append("enable")
            self.assertEqual(events, expected)
            events.append("init")
            weight = NS(fake_mode=fake, shape=(2,), stride=lambda: (1,), dtype="float32")
            return NS(forward=lambda: None, named_parameters=lambda: [("ascend_conv1d_weight", weight)])

        fake = object()
        cfg = NS(model_config=NS(dtype="float32", hf_config=NS(to_dict=lambda: {})))
        torch = NS(
            device=nullcontext,
            get_default_dtype=lambda: "default",
            set_default_dtype=Mock(),
            int32="int32",
            int64="int64",
            zeros=Mock(),
            arange=Mock(),
        )
        modules = {
            "torch": torch,
            "vllm_ascend.utils": NS(
                adapt_patch=adapt_patch,
                register_ascend_customop=lambda config: events.append(("custom", config)),
                enable_custom_op=lambda: events.append("enable"),
            ),
            "vllm_ascend.ops.triton.triton_utils": triton,
            "vllm_ascend.ops": NS(register_dummy_fusion_op=lambda: events.append("fusion")),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm.engine.arg_utils": NS(EngineArgs=object),
            "vllm.model_executor.model_loader.utils": NS(initialize_model=initialize_model),
            "vllm.compilation.backends": NS(VllmBackend=lambda cfg: cfg),
        }
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, modules),
            patch.object(shadow_factory, "_parallel_config", return_value=cfg),
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=""),
        ):
            Path(root, "config.json").write_text("{}")
            spec = dict(
                factory_config=dict(model=root, tensor_parallel_size=1, enable_expert_parallel=False),
                parallel=dict(tp=1, ep=False),
                model={},
                triton_device_properties=properties,
                parameters={"ascend_conv1d_weight": dict(shape=[2], stride=[1], dtype="float32")},
            )
            self.assertIs(shadow_factory._build(spec, fake)[-1], cfg)
            self.assertEqual(events, [("adapt", False), "fusion", ("custom", cfg), "init"])

            events.clear()

            class Backend:
                def __init__(self, config, *, use_aot_compile=False):
                    self.aot = use_aot_compile

            modules["vllm.compilation.backends"].VllmBackend = Backend
            with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0"):
                self.assertTrue(shadow_factory._build(spec, fake)[-1].aot)
            self.assertEqual(events[-2:], ["enable", "init"])
            triton.init_device_properties_triton.assert_not_called()

    def test_device_properties_are_positive_ints_and_only_npu_fills_gaps(self):
        f = test_v2.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        module = "vllm_ascend.ops.triton.triton_utils"
        live = NS(_NUM_AICORE=32, _NUM_VECTORCORE=True, _UB_SIZE_BYTES=-1, handle=object())
        with patch.dict(sys.modules, {module: live}):
            spec = shadow_compiler.specification(f.w, f.intent, f.w.fence.term, f.w.fence.epoch)
        self.assertEqual(spec["triton_device_properties"], {"_NUM_AICORE": 32})
        shadow = NS(_NUM_VECTORCORE=-1, _UB_SIZE_BYTES=-1, init_device_properties_triton=Mock())
        spec["triton_device_properties"].update(_NUM_VECTORCORE=True, handle=42)
        with patch.dict(sys.modules, {module: shadow}):
            shadow_factory._seed_triton_properties(spec, "cpu")
            self.assertEqual(shadow._NUM_AICORE, 32)
            self.assertEqual(shadow._NUM_VECTORCORE, -1)
            self.assertFalse(hasattr(shadow, "handle"))
            shadow.init_device_properties_triton.assert_not_called()
            shadow_factory._seed_triton_properties(spec, "npu")
            shadow.init_device_properties_triton.assert_called_once_with()
            shadow._NUM_VECTORCORE, shadow._UB_SIZE_BYTES = 64, 196608
            shadow_factory._seed_triton_properties(spec, "npu")
            shadow.init_device_properties_triton.assert_called_once_with()

    def test_spec_prefers_nested_multimodal_limits_and_copies_mapping(self):
        f = test_v2.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        model = f.cfg.model_config

        def spec():
            return shadow_compiler.specification(f.w, f.intent, f.w.fence.term, f.w.fence.epoch)[
                "factory_config"
            ]

        self.assertTrue(spec()["language_model_only"])
        model.language_model_only = False
        model.multimodal_config = NS(limit_per_prompt={})
        self.assertFalse(spec()["language_model_only"])
        self.assertNotIn("limit_mm_per_prompt", spec())
        limits = {"image": 0, "video": 2}
        model.multimodal_config = NS(language_model_only=True, limit_per_prompt=MappingProxyType(limits))
        config = spec()
        self.assertTrue(config["language_model_only"])
        limits["video"] = 9
        self.assertEqual(config["limit_mm_per_prompt"], {"image": 0, "video": 2})


class SyncHandles(unittest.TestCase):
    def test_portable_handles_and_opaque_neighbors(self):
        for module in ("torch.npu.streams", "torch_npu.npu.streams", "torch.cuda.streams"):
            for name in ("Event", "Stream"):
                cls = type(name, (), {"__module__": module})
                first, second = cls(), cls()
                first.handle, second.handle = 1, 2
                semantic = Semantic()
                self.assertEqual(semantic(first), (module, name))
                self.assertEqual(semantic(first), semantic(second))
        for module, name in (
            ("torch_npu.npu", "Opaque"),
            ("torch_special", "Event"),
            ("torch.other", "StreamPool"),
        ):
            with self.assertRaises(ConsistencyError):
                Semantic()(type(name, (), {"__module__": module})())
