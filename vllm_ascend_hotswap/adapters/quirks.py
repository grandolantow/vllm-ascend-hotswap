"""Platform-specific views and guards. Device libraries are resolved only on use."""

import os
from importlib import import_module
from typing import Any, Callable

from ..core.types import ConsistencyError, RecoveryRequired

WRAPPER_STATE_FIELDS = (
    "_compiled_callable",
    "_compiled_bytecode",
    "compiled",
    "first_compile",
    "compiled_codes",
    "_allow_aot_compile",
    "aot_compiled_fn",
    "was_aot_compile_fn_loaded_from_disk",
    "_aot_compilation_path",
    "_aot_cache_dir",
)


def iter_compile_wrappers(models, *, reset=False):
    """Deduplicate by identity before any reset can mutate the recursive walk."""
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    seen = set()
    for model in models:
        if model is None:
            continue
        walk = getattr(model, "modules", None)
        if reset:
            children = walk() if callable(walk) else None
            try:
                children = iter(children)
            except TypeError:
                children = ()  # Non-iterable result from a plain mock.
        else:
            children = walk() if walk is not None else ()
        for module in (model, *children):
            if id(module) in seen:
                continue
            seen.add(id(module))
            if isinstance(module, TorchCompileWithNoGuardsWrapper) or (
                not reset and hasattr(module, "_allow_aot_compile")
            ):
                yield module


def reset_targets(model, draft):
    """Reset real wrappers, plus guard a non-wrapper root with an AOT policy."""
    if not callable(getattr(type(draft), "modules", None)):
        draft = None
    wrappers = list(iter_compile_wrappers((model, draft), reset=True))
    targets = wrappers.copy()
    if all(m is not model for m in wrappers) and hasattr(model, "_allow_aot_compile"):
        targets.append(model)
    return wrappers, targets


def snapshot_targets(runner):
    """Resident seals include every policy-bearing child, even non-wrappers."""
    return tuple(
        iter_compile_wrappers(
            (runner.get_model(), getattr(getattr(runner, "speculator", None), "model", None))
        )
    )


VLLM_CACHE_ROOT = "VLLM_CACHE_ROOT"
VLLM_ENV_KEYS = (
    VLLM_CACHE_ROOT,
    "VLLM_USE_AOT_COMPILE",
    "VLLM_DISABLE_COMPILE_CACHE",
    "VLLM_USE_MEGA_AOT_ARTIFACT",
    "ASCEND_CACHE_PATH",
    "TORCHINDUCTOR_CACHE_DIR",
)


def compiler_overrides(cache_dir, local_dir, inductor_dir):
    root, aot, disable, mega, ascend, inductor = VLLM_ENV_KEYS
    return {
        disable: ("1", True),
        aot: ("0", False),
        mega: ("0", False),
        root: (cache_dir, cache_dir),
        ascend: (local_dir, local_dir),
        inductor: (inductor_dir, inductor_dir),
    }


_MISSING = object()


def patch_vllm_envs(overrides: dict[str, tuple[str, Any]]) -> Callable[[], None]:
    """vLLM may already have cached typed values via module __getattr__."""
    cached = vars(import_module("vllm.envs"))
    saved = [
        (mapping, k, mapping.get(k, _MISSING)) for k in overrides for mapping in (os.environ, cached)
    ]

    def restore():
        for mapping, key, value in saved:
            if value is _MISSING:
                mapping.pop(key, None)
            else:
                mapping[key] = value
        for mapping, key, value in saved:
            actual = mapping.get(key, _MISSING)
            if actual != value if mapping is os.environ else actual is not value:
                raise RecoveryRequired(f"leaked compiler setting {key}")

    try:
        for key, (text, typed) in overrides.items():
            os.environ[key] = text
            cached[key] = typed
    except BaseException:
        restore()
        raise
    return restore


def sample_tensor_bytes(raw, torch, limit=65536):
    """Sample up to `limit` raw storage bytes without triggering ACLNN format casts on NZ/C0_16."""
    dev = getattr(raw, "device", None)
    dev_type = getattr(dev, "type", None)
    if dev_type == "npu":
        try:
            import ctypes

            import acl
        except ImportError:
            acl = None
        if acl is not None:
            st = raw.untyped_storage()
            nbytes = int(st.nbytes())
            offset = min(int(raw.storage_offset()) * int(raw.element_size()), nbytes)
            n = min(nbytes - offset, limit)
            if n <= 0:
                if raw.numel() > 0:
                    raise RuntimeError("empty NPU storage for non-empty parameter")
                return b""
            ptr = int(st.data_ptr())
            if ptr == 0:
                raise RuntimeError("null NPU storage pointer for non-empty parameter")
            buf = (ctypes.c_ubyte * n)()
            ret = acl.rt.memcpy(ctypes.addressof(buf), n, ptr + offset, n, 2)
            if ret != 0:
                raise RuntimeError(f"acl.rt.memcpy D2H weight sample failed: rc={ret}")
            return bytes(buf)
    elif dev_type == "cpu":
        st = raw.untyped_storage()
        nbytes = int(st.nbytes())
        offset = min(int(raw.storage_offset()) * int(raw.element_size()), nbytes)
        n = min(nbytes - offset, limit)
        return bytes(st[offset : offset + n]) if n > 0 else b""
    # Keep rank >= 2 before .to("cpu") so CANN aclnnNpuFormatCast(NZ->ND) preserves Nz-dim == ND-dim + 2.
    sample = (
        raw.reshape(-1)[:limit].to("cpu").contiguous()
        if len(raw.shape) <= 1
        else raw.to("cpu").reshape(-1)[:limit].contiguous()
    )
    return sample.view(torch.uint8).numpy().tobytes()


def is_decode_only():
    try:
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
    except (ImportError, AssertionError, AttributeError, RuntimeError):
        return True  # Unknown mode cannot excuse an eager fallback.

    def decode(meta):
        if isinstance(meta, (tuple, list)):
            return all(map(decode, meta))
        if (
            isinstance(meta, dict)
            and not {"num_prefills", "num_prefill_tokens", "is_prefill", "decode_only"} & meta.keys()
        ):
            return all(map(decode, meta.values()))
        get = meta.get if isinstance(meta, dict) else lambda k: getattr(meta, k, None)
        if get("decode_only") is False:
            return False
        return not any(get(k) for k in ("num_prefills", "num_prefill_tokens", "is_prefill"))

    return decode(metadata)


def edited_fused_norm(patches):
    import ast

    def calls(src):
        return [
            ast.dump(node)
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("npu_add_rms_norm", "npu_add_rms_norm_bias")
        ]

    return any(calls(m.original_source) != calls(m.new_source) for m in patches)


def first_input_norm(group, layer=0):
    """Select the same text decoder site for live capture, shadow and diagnostics."""
    matches = [
        (path, module)
        for path, module in group
        if ("." + path).endswith(f".layers.{layer}.input_layernorm")
        and not any(
            part.startswith(("vision", "visual", "mtp", "draft", "speculat", "multi_token"))
            or part.endswith(("_mtp", "_vision"))
            for part in path.lower().split(".")
        )
    ]
    if len(matches) != 1:
        raise ConsistencyError(f"no unique text decoder layer-{layer} input norm")
    return matches[0]


def find_text_attention(model):
    return next(
        m
        for path, m in model.named_modules()
        if path.endswith(".self_attn") and not set(path.split(".")) & {"vision", "visual", "vision_model"}
    )
