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
        # Graph edits enter the controller through tx_apply. No worker-side
        # dlopen or generation changes are allowed on the legacy JSON path.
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
                       pinned=list(self._hybridrsi.native_verifier.pinned) if hasattr(self,"_hybridrsi") else [], TASK_QUEUE_ENABLE=os.getenv("TASK_QUEUE_ENABLE"),
                       libmega_loaded="libmega.so" in Path("/proc/self/maps").read_text())
        return row
