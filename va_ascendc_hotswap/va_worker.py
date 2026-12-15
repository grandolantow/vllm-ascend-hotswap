import hashlib
import json
import os
from pathlib import Path
import torch

import native
from orsi_vllm_worker import RSIWorkerExtension


class VAWorker(RSIWorkerExtension):
    """Use the original authenticated RPC, graph pool renewal and reverse restorers."""
    def orsi_control(self, serialized):
        req = json.loads(serialized)
        action = req["action"]
        if action in ("hot_code", "revert"):
            # Validate generation through the original worker before loading any image.
            super().orsi_control(json.dumps(dict(req, action="get_stats")))
            torch.npu.synchronize()
            if action == "hot_code":
                image = native.manifest(os.environ["VA_BUILD"])[req["variant"]]
                native.load(image)
                req["modules"] = [dict(module_name="vllm_ascend.ops.activation", new_source=(
                    "class AscendSiluAndMul:\n"
                    "    def forward_oot(self, x):\n"
                    "        import native\n"
                    f"        return native.forward({image['path']!r}, x)\n"))]
                req["recapture_decode_graph"] = True
            native.CALLS.clear()
        row = super().orsi_control(json.dumps(req))
        if action == "get_stats":
            runner = self.model_runner
            model = runner.get_model() if hasattr(runner, "get_model") else runner.model
            h = hashlib.sha256()
            count = 0
            for name, p in model.named_parameters():
                h.update(f"{name}:{p.data_ptr()}:{p.numel()}\n".encode())
                count += 1
            free, total = torch.npu.mem_get_info()
            row.update(parameter_count=count, weight_buffers_sha256=h.hexdigest(),
                       hbm_allocated_mb=torch.npu.memory_allocated()/2**20,
                       device_used_mb=(total-free)/2**20, calls_by_rows=dict(native.CALLS),
                       pinned=list(native.PINNED), TASK_QUEUE_ENABLE=os.getenv("TASK_QUEUE_ENABLE"),
                       libmega_loaded="libmega.so" in Path("/proc/self/maps").read_text())
        return row
