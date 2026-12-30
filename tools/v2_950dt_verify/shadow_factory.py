"""Metadata-only construction inside shadow_worker.compile_unit's FakeTensorMode."""
import os
from pathlib import Path
from .common import require


def build(spec, fake):
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.compilation.backends import VllmBackend
    from vllm_ascend_hotswap.core.types import digest

    config=spec["factory_config"]
    path=Path(config["model"])
    require(path.is_dir() and (path/"config.json").is_file(), "local model config required")
    require(spec["model"].get("model_type") in ("qwen3","deepseek_v41"),"unsupported shadow architecture")
    require(config["tensor_parallel_size"]==1,"weightless factory supports TP1")
    # No model loader, checkpoints, KV allocation or device process group.
    args=EngineArgs(**config,load_format="dummy")
    cfg=args.create_engine_config()
    require(digest(cfg.model_config.hf_config.to_dict())==digest(spec["model"]),"model config drift")
    device="npu" if os.getenv("ASCEND_RT_VISIBLE_DEVICES") else "cpu"
    with set_current_vllm_config(cfg), torch.device(device):
        old=torch.get_default_dtype()
        try:
            torch.set_default_dtype(cfg.model_config.dtype)
            model=initialize_model(vllm_config=cfg)
        finally:
            torch.set_default_dtype(old)
        model.vllm_config=cfg
        params=dict(model.named_parameters())
        require(params.keys()==spec["parameters"].keys(),"weightless parameter inventory mismatch")
        for key,tensor in params.items():
            row=spec["parameters"][key]
            require(tensor.fake_mode is fake and list(tensor.shape)==row["shape"] and
                    list(tensor.stride())==row["stride"] and str(tensor.dtype)==row["dtype"],"parameter mismatch "+key)
        ids=torch.zeros(32,dtype=torch.int32,device=device)
        positions=torch.arange(32,dtype=torch.int64,device=device)
        return model.forward,(ids,positions),{},VllmBackend(cfg)
