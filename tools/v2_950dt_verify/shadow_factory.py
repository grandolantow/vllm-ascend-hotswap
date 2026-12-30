"""Metadata-only construction inside shadow_worker.compile_unit's FakeTensorMode."""

import os
from pathlib import Path
from .common import require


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


def install_parallel(spec, stack):
    from vllm.distributed import parallel_state

    for name, group in rank_groups(spec["parallel"]).items():
        require(getattr(parallel_state, name, None) is None, "live distributed group in shadow")
        stack.patch(parallel_state, name, group)


def build(spec, fake):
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
    args = EngineArgs(**config, load_format="dummy", data_parallel_size=parallel["dp"])
    cfg = args.create_engine_config()
    pc = cfg.parallel_config
    pc.data_parallel_size = parallel["dp"]
    pc.data_parallel_size_local = parallel["dp"]
    pc.data_parallel_rank = parallel["dp_rank"]
    pc.data_parallel_rank_local = parallel["dp_rank"]
    pc.rank = parallel["rank"]
    require(digest(cfg.model_config.hf_config.to_dict()) == digest(spec["model"]), "model config drift")
    device = "npu" if os.getenv("ASCEND_RT_VISIBLE_DEVICES") else "cpu"
    with set_current_vllm_config(cfg), torch.device(device):
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(cfg.model_config.dtype)
            model = initialize_model(vllm_config=cfg)
        finally:
            torch.set_default_dtype(old)
        model.vllm_config = cfg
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
        return model.forward, (ids, positions), {}, VllmBackend(cfg)
