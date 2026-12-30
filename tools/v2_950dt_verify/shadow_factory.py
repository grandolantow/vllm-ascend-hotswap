"""Metadata-only construction inside shadow_worker.compile_unit's FakeTensorMode."""

import dataclasses
from importlib import import_module
import inspect
import os
import weakref
from pathlib import Path
from .common import require


class ShapeProcessGroup:
    def __init__(self, group):
        self._rank, self._size = group.rank_in_group, group.world_size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


def _fake_only(value):
    from torch._subclasses.fake_tensor import FakeTensor

    require(isinstance(value, FakeTensor), "real tensor in shadow collective")
    return value


class ShapeCommunicator:
    """Shape-preserving dispatch for a balanced, weightless MoE trace."""

    def all_to_all(self, x, *args, **kwargs):
        return _fake_only(x)

    def dispatch(self, hidden_states, router_logits, is_sequence_parallel=False, extra_tensors=None):
        pair = (_fake_only(hidden_states), _fake_only(router_logits))
        if extra_tensors is None:
            return pair
        return (*pair, [_fake_only(t) for t in extra_tensors])

    def combine(self, hidden_states, *args, **kwargs):
        return _fake_only(hidden_states)


class ShapeGroup:
    """Rank-local group metadata. Collectives use only vLLM fake dispatch."""

    def __init__(self, name, ranks, rank):
        self.ranks = list(ranks)
        self.rank = rank
        self.local_rank = rank
        self.rank_in_group = self.ranks.index(rank)
        self.world_size = len(self.ranks)
        self.is_first_rank = self.rank_in_group == 0
        self.is_last_rank = self.rank_in_group == self.world_size - 1
        self.first_rank = self.ranks[0]
        self.last_rank = self.ranks[-1]
        self.unique_name = name + ":0"
        self.device_group = ShapeProcessGroup(self)
        self.cpu_group = ShapeProcessGroup(self)
        self.device_communicator = ShapeCommunicator()

    def broadcast(self, input_, src=0):
        require(0 <= src < self.world_size, "invalid shadow broadcast rank")
        return _fake_only(input_)

    def all_reduce(self, x):
        if self.world_size == 1:
            return x
        import torch

        return torch.ops.vllm.all_reduce(x, group_name=self.unique_name)

    def all_gather(self, x, dim=-1):
        if self.world_size == 1:
            return x
        import torch

        return torch.ops.vllm.all_gather(x, dim, self.world_size, group_name=self.unique_name)

    def reduce_scatter(self, x, dim=-1):
        if self.world_size == 1:
            return x
        import torch

        return torch.ops.vllm.reduce_scatter(x, dim, self.world_size, group_name=self.unique_name)


def rank_groups(p):
    tp, dp, r = p["tp"], p["dp"], p["rank"]
    require(
        tp > 0
        and dp > 0
        and 0 <= r < tp * dp
        and (p["dp_rank"], p["tp_rank"]) == divmod(r, tp)
        and p["ep_rank"] == (r if p["ep"] else 0),
        "shadow rank mismatch",
    )
    world = range(tp * dp)
    groups = dict(
        world=world,
        tp=range(r - r % tp, r - r % tp + tp),
        dp=range(r % tp, tp * dp, tp),
        pp=[r],
        ep=world if p["ep"] else [r],
        dcp=[r],
        pcp=[r],
    )
    return {"_" + name.upper(): ShapeGroup(name, ranks, r) for name, ranks in groups.items()}


def _cpu_device():
    import torch

    return torch.device("cpu")


def _guard_cpu_device(stack):
    if not os.getenv("ASCEND_RT_VISIBLE_DEVICES"):
        from vllm.platforms import current_platform

        if getattr(current_platform, "current_device", None) is not _cpu_device:
            stack.patch(current_platform, "current_device", _cpu_device)


def install_parallel(spec, stack):
    _guard_cpu_device(stack)
    from vllm.distributed import parallel_state

    def register(state, name, group):
        require(getattr(state, name, None) is None, "live distributed group in shadow")
        stack.patch(state, name, group)
        registered = set()
        for owner in (parallel_state, state):
            for attr in ("_GROUPS", "_groups"):
                registry = getattr(owner, attr, None)
                if registry is None or id(registry) in registered:
                    continue
                registered.add(id(registry))
                require(group.unique_name not in registry, "shadow group name collision")
                registry[group.unique_name] = (
                    group if isinstance(registry, weakref.WeakValueDictionary) else weakref.ref(group)
                )
                stack.callback(registry.pop, group.unique_name, None)

    groups = rank_groups(spec["parallel"])
    for name, group in groups.items():
        register(parallel_state, name, group)

    module = "vllm_ascend.distributed.parallel_state"
    try:
        ascend = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and (module == exc.name or module.startswith(exc.name + ".")):
            return
        raise
    # Prefer actual rank inventories. Older versions expose only the
    # uninitialized module globals for the optional Ascend subgroups.
    inventory = spec.get("ascend_groups", {})
    names = {
        "_MC2",
        "_MLP_TP",
        "_ATTN_TP",
        "_EMBED_TP",
        "_LMHEAD_TP",
        "_OTP",
        "_FLASHCOMM2_OTP",
        "_FLASHCOMM2_ODP",
        "_MOE_TP",
        "_MOE_EP",
    }
    for name in sorted((names & vars(ascend).keys()) | inventory.keys()):
        if name in groups:
            continue
        base = groups["_EP" if name in ("_MC2", "_MOE_EP") and spec["parallel"]["ep"] else "_TP"]
        ranks = inventory.get(name, base.ranks)
        require(
            len(set(ranks)) == len(ranks)
            and set(ranks) <= set(groups["_WORLD"].ranks)
            and base.rank in ranks,
            "invalid Ascend group inventory",
        )
        register(ascend, name, ShapeGroup(name[1:].lower(), ranks, base.rank))


def _parallel_config(args_cls, config, p):
    fields = dict(
        data_parallel_size=p["dp"],
        data_parallel_size_local=p["dp"],
        data_parallel_rank=p["dp_rank"],
        data_parallel_rank_local=p["dp_rank"],
        rank=p["rank"],
    )
    signature = inspect.signature(args_cls).parameters
    variadic = any(param.kind == param.VAR_KEYWORD for param in signature.values())
    # Explicit DP ranks opt EngineArgs into external load balancing, invalid
    # for DP=1. Keep the complete fields for post-construction validation.
    flags = {
        k: v
        for k, v in fields.items()
        if (k in signature or variadic) and (p["dp"] > 1 or k in ("data_parallel_size", "rank"))
    }
    args = args_cls(**config, load_format="dummy", **flags)
    cfg = args.create_engine_config()
    pc = cfg.parallel_config
    # Some EngineArgs versions defer the local rank to the worker. Rebuild
    # dataclass-derived fields before constructing any rank-local layers.
    if dataclasses.is_dataclass(pc):
        overrides = {
            f.name: fields[f.name]
            for f in dataclasses.fields(pc)
            if f.init and f.name in fields and getattr(pc, f.name) != fields[f.name]
        }
        if overrides:
            pc = cfg.parallel_config = dataclasses.replace(pc, **overrides)
    else:
        for key, value in fields.items():
            setattr(pc, key, value)
    require(
        all(getattr(pc, k, v) == v for k, v in fields.items())
        and getattr(pc, "tensor_parallel_size", p["tp"]) == p["tp"]
        and getattr(pc, "world_size_across_dp", p["dp"] * p["tp"]) == p["dp"] * p["tp"],
        "derived parallel config drift",
    )
    return cfg


def _ascend_utils():
    try:
        return import_module("vllm_ascend.utils")
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm_ascend", "vllm_ascend.utils"):
            raise
        return None


def _post_load(model, cfg, fake, device):
    """Run quantizer layout transforms on metadata only. Never call load_weights."""
    import torch
    from vllm_ascend_hotswap.adapters.hooks import HookStack

    def check_fake():
        require(
            all(getattr(t, "fake_mode", None) is fake for t in (*model.parameters(), *model.buffers())),
            "real quantized tensor in shadow",
        )

    check_fake()
    with torch.no_grad(), HookStack() as stack:
        utils = _ascend_utils()
        if utils is not None:
            # Even device shadows use FakeTensors. NZ format cast has no fake kernel.
            stack.patch(utils, "_should_trans_nz", lambda *args, **kwargs: False)
        hook = getattr(model, "process_weights_after_loading", None)
        if callable(hook):
            hook()
        else:
            utils = import_module("vllm.model_executor.model_loader.utils")
            process = getattr(utils, "process_weights_after_loading", None)
            if callable(process):
                process(model, cfg.model_config, torch.device(device))
            else:
                for layer in model.modules():
                    process = getattr(
                        getattr(layer, "quant_method", None), "process_weights_after_loading", None
                    )
                    if callable(process):
                        process(layer)
    check_fake()


def build(spec, fake):
    from vllm_ascend_hotswap.adapters.hooks import HookStack

    with HookStack() as stack:
        _guard_cpu_device(stack)
        return _build(spec, fake)


def _seed_triton_properties(spec, device):
    from vllm_ascend_hotswap.adapters.shadow_compiler import TRITON_DEVICE_PROPERTIES

    module = "vllm_ascend.ops.triton.triton_utils"
    try:
        utils = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == module or module.startswith(exc.name + ".")):
            return
        raise
    properties = spec.get("triton_device_properties", {})
    for name in TRITON_DEVICE_PROPERTIES:
        value = properties.get(name)
        if type(value) is int and value > 0:
            setattr(utils, name, value)
    if device == "npu" and any(getattr(utils, k, -1) <= 0 for k in TRITON_DEVICE_PROPERTIES):
        utils.init_device_properties_triton()


def _build(spec, fake):
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.compilation.backends import VllmBackend
    from vllm_ascend_hotswap.core.types import digest

    config = spec["factory_config"]
    path = Path(config["model"])
    require(path.is_dir() and (path / "config.json").is_file(), "local model config required")
    parallel = spec["parallel"]
    require(
        config["tensor_parallel_size"] == parallel["tp"]
        and config["enable_expert_parallel"] == parallel["ep"],
        "parallel config drift",
    )
    # No model loader, checkpoints, KV allocation or device process group.
    cfg = _parallel_config(EngineArgs, config, parallel)
    require(digest(cfg.model_config.hf_config.to_dict()) == digest(spec["model"]), "model config drift")
    device = "npu" if os.getenv("ASCEND_RT_VISIBLE_DEVICES") else "cpu"
    with set_current_vllm_config(cfg), torch.device(device):
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(cfg.model_config.dtype)
            utils = _ascend_utils()
            if utils is not None:
                utils.adapt_patch(is_global_patch=False)
                try:
                    ops = import_module("vllm_ascend.ops")
                except ModuleNotFoundError as exc:
                    if exc.name not in ("vllm_ascend", "vllm_ascend.ops"):
                        raise
                else:
                    register_dummy = getattr(ops, "register_dummy_fusion_op", None)
                    if callable(register_dummy):
                        register_dummy()
                register_custom = getattr(utils, "register_ascend_customop", None)
                if callable(register_custom):
                    register_custom(cfg)
                if device == "npu":
                    enable_custom_op = getattr(utils, "enable_custom_op", None)
                    if callable(enable_custom_op):
                        enable_custom_op()
            _seed_triton_properties(spec, device)
            model = initialize_model(vllm_config=cfg)
        finally:
            torch.set_default_dtype(old)
        model.vllm_config = cfg
        if config.get("quantization") in ("ascend", "deepseek_v4_fp8"):
            _post_load(model, cfg, fake, device)
        params = dict(model.named_parameters())
        require(params.keys() == spec["parameters"].keys(), "weightless parameter inventory mismatch")
        for key, tensor in params.items():
            row = spec["parameters"][key]
            require(
                tensor.fake_mode is fake
                and list(tensor.shape) == row["shape"]
                and list(tensor.stride()) == row["stride"]
                and str(tensor.dtype) == row["dtype"],
                "parameter mismatch " + key,
            )
        ids = torch.zeros(32, dtype=torch.int32, device=device)
        positions = torch.arange(32, dtype=torch.int64, device=device)
        options = {}
        if "use_aot_compile" in inspect.signature(VllmBackend).parameters:
            options["use_aot_compile"] = True
        return model.forward, (ids, positions), {}, VllmBackend(cfg, **options)
