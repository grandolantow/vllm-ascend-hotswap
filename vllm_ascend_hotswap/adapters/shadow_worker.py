"""Fresh interpreter. The model-specific factory is selected by the operator, never by RPC."""

import json
import os
from pathlib import Path
import sys
from importlib import import_module
from .compiler import ScopedVllmBackendObserver, validate_w8a8_fusions
from .hooks import HookStack
from ..core.types import ModulePatch, ConsistencyError
from .fingerprint import binding_digest


def bind_candidate(spec, model, stack):
    """Apply the same staged bindings and slot numbering as the live compiler."""
    from types import SimpleNamespace
    from ..core.binding import HotBinder, stage_modules
    from .vllm_ascend import VllmWorker

    if spec["intent"]["native_artifacts"]:
        raise ConsistencyError("native DSO registration requires synchronous compilation")
    patches = [ModulePatch(**m) for m in spec["intent"]["modules"]]
    for patch in patches:
        import_module(patch.module_name)
    staged = stage_modules(patches, instances=tuple(model.modules()), rebind_module_aliases=True, deferred_checks=[])
    code = binding_digest(staged)
    binder = HotBinder()
    binder.prepare("shadow", staged)
    binder.activate("shadow")
    stack.callback(binder.finish, "shadow", False)
    if not spec["identity"]["clean_flag"]:

        class Capture:
            _operator_groups = VllmWorker._operator_groups
            _patch_one = VllmWorker._patch_one
            runner = None
            clean = False
            plan = SimpleNamespace(requires_compiler_invalidation=True)

        capture = Capture()
        capture.intent=SimpleNamespace(modules=patches)
        capture.model, capture.binder = model, binder
        for slot, symbol in enumerate(spec["targets"]):
            capture._patch_one(stack, symbol, slot)
    return code


def compile_unit(spec, device):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    if device:
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        torch.npu.reset_peak_memory_stats()
    module, name = os.environ["VAHS_SHADOW_FACTORY"].split(":")
    fx = ScopedVllmBackendObserver(None)

    def forbidden(*args, **kw):
        raise RuntimeError("shadow compiler may not open weights, KV or distributed groups")

    with FakeTensorMode() as fake, HookStack() as stack:
        for obj, key in (
            (torch, "load"),
            (torch.distributed, "init_process_group"),
            (torch.distributed, "new_group"),
        ):
            stack.patch(obj, key, forbidden)
        factory_module = import_module(module)
        if hasattr(factory_module,"install_parallel"):
            factory_module.install_parallel(spec,stack)
        factory = getattr(factory_module, name)
        fx.attach(stack)
        fn, args, kwargs, backend = factory(spec, fake)
        from torch.utils._pytree import tree_leaves

        model = getattr(fn, "__self__", None)
        if not isinstance(model, torch.nn.Module):
            raise ConsistencyError("shadow factory must return the bound model forward")
        binding = bind_candidate(spec, model, stack)
        if any(
            getattr(t, "fake_mode", None) is not fake for t in (*model.parameters(), *model.buffers())
        ):
            raise ValueError("real model tensor in shadow")
        if fn.__name__ == "forward":
            fn = model.forward

        if any(
            isinstance(x, torch.Tensor) and getattr(x, "fake_mode", None) is not fake
            for x in tree_leaves((args, kwargs))
        ):
            raise ValueError("non-fake tensor")
        from vllm.config import set_current_vllm_config

        with (
            set_current_vllm_config(model.vllm_config),
            torch._dynamo.config.patch(enable_aot_compile=True),
        ):
            compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            unit = compiled.aot_compile((args, kwargs))
        if spec["w8a8"]:
            validate_w8a8_fusions(fx.matches)
        if not fx.regions:
            raise RuntimeError("missing VllmBackend FX evidence")
        unit.save_compiled_function("clean-unit.aot" if spec["identity"]["clean_flag"] else "unit.aot")
        peak_reserved_bytes = torch.npu.max_memory_reserved() if device else 0
        if peak_reserved_bytes > 2048 * 2**20:
            raise RuntimeError("shadow memory budget exceeded")
        if not device and getattr(getattr(torch, "npu", None), "is_initialized", lambda: False)():
            raise RuntimeError("CPU shadow opened device")
        return dict(
            peak_reserved_bytes=peak_reserved_bytes,
            binding_digest=binding,
            regions=fx.regions,
            matches=fx.matches,
            nodes=fx.nodes,
            slots=fx.slots,
            slot_regions={str(k): sorted(v) for k, v in fx.slot_regions.items()},
        )


def needs_context(error):
    import re

    return isinstance(error, RuntimeError) and bool(
        re.search(
            r"\b(?:npugraph_ex|CANN)\b.{0,80}(?:requires (?:an? )?(?:NPU |device )?context|ACL_ERROR_RT_CONTEXT_NULL|context (?:is )?not initialized)\b",
            str(error),
            re.I,
        )
    )


if __name__ == "__main__":
    os.chdir(sys.argv[2])
    try:
        spec = json.loads(Path("spec.json").read_text())
        device = sys.argv[1] == "device"
        result = compile_unit(spec, device)
        Path("fx.json").write_text(json.dumps(result))
        if spec["clean_pair"]:
            # Keep both variants on one backend and allow just one context retry per job.
            import torch

            torch._dynamo.reset()
            spec["identity"]["clean_flag"] = True
            result = compile_unit(spec, device)
            Path("clean-fx.json").write_text(json.dumps(result))
    except Exception as exc:
        if needs_context(exc):
            Path("context-required").write_text(str(exc))
            sys.exit(42)
        raise
