"""Round 6 CPU regressions. Isolate real PyTorch from the serving mocks."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from vllm_ascend_hotswap.adapters import compiler, numeric, shadow_worker
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.core.types import ConsistencyError, ModulePatch


def real_fx_metadata():
    import torch
    from torch.fx.immutable_collections import immutable_dict, immutable_list
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch._subclasses.fake_tensor import FakeTensorMode

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        args = {"x": torch.empty(4), "n": env.create_unbacked_symint()}
    jit = NS(fn=lambda: None)
    original = Mock(return_value=["x"])
    wrap = NS(identify_mutated_tensors=original)
    config = NS(compilation_config=NS(cache_dir=None))
    hook = compiler.NativeCompilerCacheHook(NS(vllm_config=config), None, ())
    with HookStack() as stack:
        compiler._guard_triton(stack, wrap, hook._mutation_cache)
        for block in (16, 16, 32):
            meta = immutable_dict({"x": ("stable", (immutable_list([block]),))})
            key = compiler._mutation_key(jit, args, meta)
            assert wrap.identify_mutated_tensors(jit, args, meta) == ["x"]
            assert key in hook._mutation_cache
        assert original.call_count == len(hook._mutation_cache) == 2


def real_shadow_aot(forward_only=False, lazy=False):
    import torch
    from torch._dynamo.aot_compile import AOTCompiledFunction
    from torch._dynamo.aot_compile_types import SerializableCallable
    from torch._guards import detect_fake_mode

    ops = ModuleType("lazy_shadow_ops")
    exec(
        """
_CUSTOM_OP_ENABLED = None
def enable_custom_op():
    global _CUSTOM_OP_ENABLED
    if _CUSTOM_OP_ENABLED is None:
        _CUSTOM_OP_ENABLED = True
    return _CUSTOM_OP_ENABLED
""",
        vars(ops),
    )
    source = "def operation(x): return x + 1"
    exec(source, vars(ops))
    edit = ModulePatch(ops.__name__, "ops.py", source, "def operation(x): return x + enable_custom_op()")
    spec = dict(
        identity={"clean_flag": True},
        w8a8=False,
        intent={"native_artifacts": [], "modules": [vars(edit)] if lazy else []},
    )

    class ForwardOnly(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.sin()

    class Model(torch.nn.Module):
        vllm_config = None

        def forward(self, x):
            return ForwardOnly.apply(x) if forward_only else x + 1

    class BackendResult(SerializableCallable):
        def __init__(self, gm):
            self.gm = gm

        def __call__(self, *args):
            return self.gm(*args)

        @classmethod
        def serialize_compile_artifacts(cls, fn):
            raise AssertionError("serialization outside test scope")

        @classmethod
        def deserialize_compile_artifacts(cls, data):
            raise AssertionError("deserialization outside test scope")

    modes = []

    def backend(gm, inputs):
        assert not torch.is_grad_enabled()
        modes.append(detect_fake_mode())
        if lazy:
            assert ops._CUSTOM_OP_ENABLED is None
            assert ops.operation(1) == 2
            assert ops._CUSTOM_OP_ENABLED is True
        return BackendResult(gm)

    def factory(spec, fake):
        assert detect_fake_mode() is fake
        modes.append(fake)
        return Model().forward, (torch.empty(4, requires_grad=forward_only),), {}, backend

    observer = NS(
        attach=Mock(),
        regions={"cpu": 1},
        serialized_regions={"cpu": 2},
        matches={},
        nodes=1,
        slots=0,
        slot_regions={},
    )
    modules = {
        ops.__name__: ops,
        "cpu_factory": NS(build=factory),
        "vllm.compilation.wrapper": NS(TorchCompileWithNoGuardsWrapper=Model),
        "vllm.config": NS(set_current_vllm_config=nullcontext),
    }
    with (
        patch.dict(os.environ, VAHS_SHADOW_FACTORY="cpu_factory:build"),
        patch.dict(sys.modules, modules),
        patch.object(shadow_worker, "ScopedVllmBackendObserver", return_value=observer),
        patch.object(AOTCompiledFunction, "save_compiled_function") as save,
    ):
        assert torch.is_grad_enabled()
        if lazy:
            with HookStack() as stack:
                cold = shadow_worker.bind_candidate(spec, Model(), stack)
        result = shadow_worker.compile_unit(spec, False)
        assert result["serialized_regions"] == {"cpu": 2}
        if lazy:
            assert ops._CUSTOM_OP_ENABLED is True
            from vllm_ascend_hotswap.adapters.patching import binding_digest, stage_python

            warmed = binding_digest(stage_python([edit], tuple(Model().modules()), deferred_checks=[]))
            assert cold != warmed
            assert result["binding_digest"] == warmed
        assert torch.is_grad_enabled()
        save.assert_called_once_with("clean-unit.aot")
    assert len(modes) == 2 and modes[1] is not None and modes[0] is not modes[1]


def real_forward_only_aot():
    real_shadow_aot(forward_only=True)


def real_lazy_binding_aot():
    real_shadow_aot(lazy=True)


class ShadowTests(unittest.TestCase):
    def run_cpu(self, fn):
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, 'tests'); from test_wave0_round6 import {fn}; {fn}()",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
            check=True,
        )

    def test_marked_inner_wrapper_aot_reload(self):
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(
                [sys.executable, "-c", "import wave0_shadow_aot; wave0_shadow_aot.run()"],
                cwd=root,
                env=dict(
                    os.environ,
                    TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                    PYTHONPATH=os.pathsep.join(str(p) for p in Path(__file__).resolve().parents[:2]),
                ),
                check=True,
            )

    def test_real_fx_metadata(self):
        self.run_cpu("real_fx_metadata")

    def test_binding_digest_after_lazy_initialization(self):
        self.run_cpu("real_lazy_binding_aot")

    def test_real_shadow_aot(self):
        self.run_cpu("real_shadow_aot")

    def test_forward_only_autograd_function_in_shadow(self):
        self.run_cpu("real_forward_only_aot")

    def test_fx_containers_have_the_same_key_as_builtin_metadata(self):
        module = "torch.fx.immutable_collections"
        frozen_dict = type("immutable_dict", (dict,), {"__module__": module})
        frozen_list = type("immutable_list", (list,), {"__module__": module})
        jit = NS(fn=lambda: None)
        args = {
            "x": type("FakeTensor", (), {"ndim": 2, "dtype": "bf16", "shape": (2, 4), "stride": lambda self: (4, 1), "device": "cpu"})(),
            "n": type("SymInt", (), {})(),
        }
        self.assertEqual(
            compiler._mutation_key(jit, args, frozen_dict(x=frozen_list([4]))),
            compiler._mutation_key(jit, args, {"x": [4]}),
        )

    def test_reject_foreign_metadata(self):
        class ForeignDict(dict):
            pass

        class ForeignList(list):
            pass

        for value in (ForeignDict(), {"x": ForeignList()}, {1: []}):
            with self.assertRaisesRegex(TypeError, "unsafe Triton signature"):
                compiler._mutation_key(NS(fn=lambda: None), {}, value)

    def test_triton_capability_scope(self):
        for device, package in ((False, False), (False, True), (True, True)):
            original = Mock(return_value=False)
            triton = NS(has_triton=original, has_triton_package=Mock(return_value=package))
            dynamo = NS(has_triton=original)
            modules = {"torch.utils": NS(_triton=triton), "torch._dynamo.utils": dynamo}
            with patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, "abort"), HookStack() as stack:
                    shadow_worker._enable_shadow_triton(stack, device)
                    for owner in (triton, dynamo):
                        self.assertIs(owner.has_triton(), package and not device)
                    raise RuntimeError("abort")
                for owner in (triton, dynamo):
                    self.assertIs(owner.has_triton, original)


class RankedTests(unittest.TestCase):
    def setUp(self):
        self.row = {i: NS(rank=i, logprob=-float(i)) for i in range(20, 0, -1)}
        self.expected = tuple((i, -float(i)) for i in range(1, 21))

    def ranked(self, row):
        return numeric.ranked([NS(logprobs=[row])])[0][0]

    def test_normal_and_outside_top20(self):
        self.assertEqual(self.ranked(self.row), self.expected)
        row = {99: NS(rank=25, logprob=-25.0), **self.row}
        self.assertEqual(self.ranked(row), self.expected)

    def test_exact_first_place_tie(self):
        row = {99: NS(rank=1, logprob=-1.0), **self.row}
        self.assertEqual(self.ranked(row), ((99, -1.0), *self.expected[:19]))

    def test_invalid_sample_or_tail(self):
        duplicate = {**self.row, 20: NS(rank=19, logprob=-20.0)}
        for row in (
            duplicate,
            dict(list(self.row.items())[1:]),
            {99: NS(rank=21, logprob=-21.0), **duplicate},
            {99: NS(rank=2, logprob=-1.0), **self.row},
            {99: NS(rank=1, logprob=-1.000001), **self.row},
            {99: NS(rank=None, logprob=-21.0), **self.row},
            {**self.row, 99: NS(rank=21, logprob=-21.0)},
        ):
            with self.assertRaisesRegex(ConsistencyError, r"missing or duplicate Top-20 ranks: \["):
                self.ranked(row)
