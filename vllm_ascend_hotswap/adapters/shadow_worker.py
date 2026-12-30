"""Fresh interpreter. The model-specific factory is selected by the operator, never by RPC."""

from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import sys
from importlib import import_module
from .compiler import ScopedVllmBackendObserver, reset_targets, validate_w8a8_fusions
from .hooks import HookStack
from ..core.types import ModulePatch, ConsistencyError
from .fingerprint import binding_digest


def bind_candidate(spec, model, stack, *, draft=None):
    """Bind a candidate and return its immediate digest for standalone callers."""
    return binding_digest(_stage_candidate(spec, model, stack, draft=draft))


def _stage_candidate(spec, model, stack, *, draft=None):
    """Apply the same staged bindings and slot numbering as the live compiler."""
    from ..core.binding import HotBinder
    from .patching import stage_python, marker_injector

    if spec["intent"]["native_artifacts"]:
        raise ConsistencyError("native DSO registration requires synchronous compilation")
    patches = [ModulePatch(**m) for m in spec["intent"]["modules"]]
    for patch in patches:
        import_module(patch.module_name)
    instances = tuple(model.modules())
    if draft is not None:
        instances += tuple(draft.modules())
    staged = stage_python(patches, instances, deferred_checks=[])
    binder = HotBinder()
    binder.prepare("shadow", staged)
    binder.activate("shadow")
    stack.callback(binder.finish, "shadow", False)
    if not spec["identity"]["clean_flag"]:
        injector = marker_injector(model, draft, binder, patches, compiled=True, clean=False)
        # Check marker cleanup against candidate methods before restoring Base.
        marker_stack = stack.enter_context(HookStack())
        injector.patch_target(marker_stack, spec["targets"])
    return staged


def _enable_shadow_triton(stack, device):
    """Let Dynamo recognize Triton kernels without probing a device driver."""
    if device:
        return
    from torch.utils import _triton

    if _triton.has_triton_package():
        for owner in (_triton, sys.modules.get("torch._dynamo.utils")):
            if hasattr(owner, "has_triton"):
                stack.patch(owner, "has_triton", lambda: True)


def _shadow_forward(model, args, kwargs):
    import torch

    wrappers, _ = reset_targets(model, None)
    if len(wrappers) != 1:
        return model.forward
    target = wrappers[0]
    dynamic = getattr(target, "_dynamic_arg_dims", None)
    if dynamic:
        signature = inspect.signature(type(target).forward)
        bound = signature.bind_partial(target, *args, **kwargs)
        for name, dims in dynamic.items():
            arg = bound.arguments.get(name)
            if isinstance(arg, torch.Tensor) and dims is not None:
                # vLLM can specify the token axis as -1. Dynamo tests positive indices.
                axes = (dims,) if isinstance(dims, int) else dims
                indices = [axis + arg.ndim if axis < 0 else axis for axis in axes]
                if any(not 0 <= axis < arg.ndim for axis in indices):
                    raise ConsistencyError(f"invalid dynamic dimensions for {name}")
                torch._dynamo.mark_dynamic(arg, indices)
    return target.forward


def _npu_initialized():
    npu = getattr(sys.modules.get("torch"), "npu", None)
    return getattr(npu, "is_initialized", lambda: False)()


def compile_unit(spec, device):
    try:
        return _compile_unit(spec, device)
    finally:
        if not device and _npu_initialized():
            raise RuntimeError("CPU shadow opened device")


def _probe_npugraph_context(spec):
    """Query the calling thread's ACL context without initializing a runtime or device."""
    factory = spec.get("factory_config", {})
    compilation = factory.get("compilation_config") or {}
    additional = factory.get("additional_config") or {}
    ascend = additional.get("ascend_compilation_config") or {}
    backend = str(compilation.get("backend") or spec.get("identity", {}).get("backend") or "")
    is_ascend = any(s in backend.lower() for s in ("ascendcompiler", "npugraph_ex"))
    if backend not in ("", "None") and not is_ascend:
        return
    enabled = ascend.get(
        "enable_npugraph_ex", additional.get("enable_npugraph_ex", compilation.get("enable_npugraph_ex"))
    )
    if enabled is False or (enabled is None and not is_ascend):
        return
    try:
        import acl
    except ModuleNotFoundError as exc:
        if exc.name != "acl":
            raise
        return
    # acl.rt.get_context is a read-only query. Leave other statuses to the
    # actual backend rather than turning an unknown error into a device retry.
    context, status = acl.rt.get_context()
    if status == 100001:
        raise RuntimeError(
            "npugraph_ex requires NPU context: acl.rt.get_context ACL_ERROR_UNINITIALIZE (100001)"
        )
    if status == 107002 or (status == 0 and not context):
        raise RuntimeError(f"acl.rt.get_context: ACL_ERROR_RT_CONTEXT_NULL ({status})")


def _compile_unit(spec, device):
    if not device:
        _probe_npugraph_context(spec)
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

    with HookStack() as stack:
        for obj, key in (
            (torch, "load"),
            (torch.distributed, "init_process_group"),
            (torch.distributed, "new_group"),
        ):
            stack.patch(obj, key, forbidden)
        factory_module = import_module(module)
        if hasattr(factory_module, "install_parallel"):
            factory_module.install_parallel(spec, stack)
        factory = getattr(factory_module, name)
        fx.attach(stack)
        with FakeTensorMode() as fake:
            fn, args, kwargs, backend = factory(spec, fake)
            from torch.utils._pytree import tree_leaves

            model = getattr(fn, "__self__", None)
            if not isinstance(model, torch.nn.Module):
                raise ConsistencyError("shadow factory must return the bound model forward")
            staged = _stage_candidate(spec, model, stack)
            if any(
                getattr(t, "fake_mode", None) is not fake for t in (*model.parameters(), *model.buffers())
            ):
                raise ValueError("real model tensor in shadow")
            if fn.__name__ == "forward":
                fn = _shadow_forward(model, args, kwargs)

            if any(
                isinstance(x, torch.Tensor) and getattr(x, "fake_mode", None) is not fake
                for x in tree_leaves((args, kwargs))
            ):
                raise ValueError("non-fake tensor")

        # Dynamo installs its own backend fake mode during AOT tracing.
        _enable_shadow_triton(stack, device)
        from vllm.config import set_current_vllm_config

        try:
            from vllm.compilation.decorators import maybe_use_cudagraph_partition_wrapper
        except ImportError as exc:
            if exc.name not in ("vllm", "vllm.compilation", "vllm.compilation.decorators"):
                raise
            maybe_use_cudagraph_partition_wrapper = nullcontext

        options = {
            "guard_filter_fn": getattr(
                torch.compiler, "skip_all_guards_unsafe", lambda guards: [False for _ in guards]
            )
        }
        with (
            set_current_vllm_config(model.vllm_config),
            maybe_use_cudagraph_partition_wrapper(model.vllm_config),
            torch._dynamo.config.patch(enable_aot_compile=True),
            torch.no_grad(),
        ):
            compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False, options=options)
            unit = compiled.aot_compile((args, kwargs))
        # Tracing can initialize globals referenced by the candidate's helpers.
        binding = binding_digest(staged)
        if spec["w8a8"]:
            validate_w8a8_fusions(fx.matches)
        if not fx.regions:
            raise RuntimeError("missing VllmBackend FX evidence")
        unit.save_compiled_function("clean-unit.aot" if spec["identity"]["clean_flag"] else "unit.aot")
        peak_reserved_bytes = torch.npu.max_memory_reserved() if device else 0
        if peak_reserved_bytes > 2048 * 2**20:
            raise RuntimeError("shadow memory budget exceeded")
        return dict(
            peak_reserved_bytes=peak_reserved_bytes,
            binding_digest=binding,
            regions=fx.regions,
            serialized_regions=fx.serialized_regions,
            finalize_lowering=not bool(
                getattr(sys.modules.get("vllm.envs"), "VLLM_USE_MEGA_AOT_ARTIFACT", False)
            ),
            matches=fx.matches,
            nodes=fx.nodes,
            slots=fx.slots,
            slot_regions={str(k): sorted(v) for k, v in fx.slot_regions.items()},
        )


def needs_context(error):
    import re

    if not isinstance(error, RuntimeError) or "cpu shadow opened device" in str(error).lower():
        return False
    return bool(
        re.search(
            r"\b(?:npugraph_ex|CANN)\b.{0,80}(?:requires (?:an? )?(?:NPU |device )?context|context (?:is )?not initialized)\b"
            r"|\baclInit.{0,80}(?:107001|Invalid device ID)\b|\bACL_ERROR_RT_CONTEXT_NULL\b",
            str(error),
            re.I,
        )
    )


if __name__ == "__main__":
    os.chdir(sys.argv[2])
    device = sys.argv[1] == "device"
    try:
        spec = json.loads(Path("spec.json").read_text())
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
        if not device and _npu_initialized():
            raise RuntimeError("CPU shadow opened device") from exc
        if needs_context(exc):
            Path("context-required").write_text(str(exc))
            sys.exit(42)
        raise
