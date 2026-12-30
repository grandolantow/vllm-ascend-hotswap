"""Real CPU AOT round trip, isolated from the serving test doubles."""

from contextlib import contextmanager, nullcontext
import os
import pickle
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch._dynamo.aot_compile_types import SerializableCallable
from torch._guards import detect_fake_mode

from vllm_ascend_hotswap.adapters import shadow_worker


class Activation(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._forward_method = self.forward_oot

    def forward(self, x):
        return self._forward_method(x)

    def forward_oot(self, x):
        return x.sin()


class Inner(torch.nn.Module):
    _dynamic_arg_dims = {"x": 0, "positions": [-1], "optional": 0, "flag": 0}

    def __init__(self):
        super().__init__()
        self.activation = Activation()

    def forward(self, x, positions, optional=None, flag=False):
        return self.activation(x) + positions


class Outer(torch.nn.Module):
    vllm_config = object()

    def __init__(self):
        super().__init__()
        self.inner = Inner()

    def forward(self, x, **kwargs):
        raise AssertionError("outer module must never be compiled")


class CpuGraph(SerializableCallable):
    def __init__(self, gm):
        self.gm = gm

    def __call__(self, *args):
        return self.gm(*args)

    @classmethod
    def serialize_compile_artifacts(cls, fn):
        return pickle.dumps(fn.gm)

    @classmethod
    def deserialize_compile_artifacts(cls, data):
        return cls(pickle.loads(data))


def run():
    state = NS(partitioned=False)

    @contextmanager
    def partition(cfg):
        assert cfg is Outer.vllm_config
        state.partitioned = True
        try:
            yield
        finally:
            state.partitioned = False

    def backend(gm, inputs):
        assert state.partitioned and not torch.is_grad_enabled()
        assert detect_fake_mode() is not None
        assert any(isinstance(arg, torch.SymInt) for arg in inputs)
        return CpuGraph(gm)

    def factory(spec, fake):
        state.model = Outer()
        state.args = (torch.empty(4), torch.empty(4))
        return (
            state.model.forward,
            (state.args[0],),
            dict(positions=state.args[1], optional=None, flag=False),
            backend,
        )

    def bind(spec, model, stack):
        assert model is state.model
        original = Activation.forward_oot
        offset = 3

        def marked(self, x):
            return original(self, x) + offset

        stack.patch(Activation, "forward_oot", marked)
        layer = model.inner.activation
        stack.patch(layer, "_forward_method", layer.forward_oot)
        return []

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
        "cpu_factory": NS(build=factory),
        "vllm.config": NS(set_current_vllm_config=nullcontext),
        "vllm.compilation.wrapper": NS(TorchCompileWithNoGuardsWrapper=Inner),
        "vllm.compilation.decorators": NS(maybe_use_cudagraph_partition_wrapper=partition),
    }
    with (
        patch.dict(os.environ, VAHS_SHADOW_FACTORY="cpu_factory:build"),
        patch.dict(sys.modules, modules),
        patch.object(shadow_worker, "ScopedVllmBackendObserver", return_value=observer),
        patch.object(shadow_worker, "_stage_candidate", bind),
    ):
        shadow_worker.compile_unit({"identity": {"clean_flag": False}, "w8a8": False}, False)
    assert not state.partitioned and Activation.forward_oot.__name__ == "forward_oot"
    assert all(t._dynamo_dynamic_indices == {0} for t in state.args)
    target = Outer().inner
    with open("unit.aot", "rb") as artifact, torch.no_grad():
        loaded = torch.compiler.load_compiled_function(artifact, f_globals=target.forward.__globals__)
        loaded.disable_guard_check()
        x = torch.arange(7, dtype=torch.float32)
        result = loaded(target, x, positions=x, optional=None, flag=False)
        torch.testing.assert_close(result, x.sin() + 3 + x)
