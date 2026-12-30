"""Probe actual vendor capabilities without importing a model or allocating a device."""
import json
import os
from pathlib import Path
import sys

from .common import atomic,require


def main():
    require(sys.version_info >= (3,11) and os.environ.get("VLLM_USE_V2_MODEL_RUNNER")=="1","Python/runner")
    from vllm_ascend_hotswap.plugins.endpoint import probe
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.transformers_utils.config import get_config
    from vllm_ascend_hotswap.adapters.native import compute_runtime_abi_tag
    import vllm
    import vllm_ascend
    parser=FlexibleArgumentParser()
    AsyncEngineArgs.add_cli_args(parser)
    data=dict(python=sys.version,plugins=probe(),allowlist=os.getenv("VLLM_PLUGINS"),
              vllm=vllm.__version__,ascend=vllm_ascend.__file__,abi=compute_runtime_abi_tag(offline=True))
    for ring in ("ring0","ring1"):
        args=AsyncEngineArgs.from_cli_args(parser.parse_args(json.loads(Path(ring+".json").read_text())))
        require(args.tensor_parallel_size==1 and args.data_parallel_size==4 and args.engram_config and
                get_config(args.model,trust_remote_code=True).model_type=="deepseek_v41","DS-V4.1 CLI incompatible")
    atomic("compatibility.json",data)


if __name__=="__main__":
    main()
