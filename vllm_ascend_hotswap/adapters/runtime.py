from ..core.protocol import WeightTensorDescriptor
from ..core.types import ConsistencyError, RecoveryRequired
import hashlib
import os
from ..core.graph_bank import graph_identity_map


class TurboCaMemGenerationHook:
    """Stage a shadow generation only when every post-packed operator input matches."""

    def __init__(self, backend):
        self.backend = backend

    def stage_generation(self, manifest, weights):
        wanted = self.backend.describe_weights(manifest)
        indexed = {w.name: w for w in weights}
        alias = (
            bool(wanted)
            and (
                getattr(self.backend, "transport", None) != "ipc"
                or can_share_cross_process_ipc(weights)[0]
            )
            and len(indexed) == len(weights) == len(wanted)
            and set(indexed) == {w.name for w in wanted}
            and all(indexed[w.name].compatible(w) for w in wanted)
        )
        return self.backend.stage(
            manifest, shared_weights=indexed if alias else None, isolated_state=True
        )

    def activate_generation(self, generation):
        return self.backend.activate(generation)

    def retire_generation(self, generation):
        self.backend.synchronize()
        self.backend.retire(generation)


def preflight_l3_sleep_check(weight_nz_mode, formats=(), *, level=1, tags=None):
    if (
        level != 1
        or (tags is None or "weights" in tags)
        and (weight_nz_mode != 0 or any(fmt != 2 for fmt in formats))
    ):
        raise ConsistencyError("L3_SLEEP_REQUIRES_WEIGHT_NZ_MODE_0", server_untouched=True)
    return True


def can_share_cross_process_ipc(weights):
    if any(w.nz_format != 2 for w in weights):
        return False, "CANN_ERR00002_FRACTAL_NZ_IPC_UNSUPPORTED"
    return True, "ok"


def capture_weight_descriptors(model, weight_epoch=0):
    import torch
    import torch_npu

    for name, p in model.named_parameters():
        raw = p.detach()
        cpu = raw.to("cpu").reshape(-1)[:65536] if raw.ndim > 1 else raw.reshape(-1)[:65536].to("cpu")
        sample = hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        yield WeightTensorDescriptor(
            name,
            tuple(p.shape),
            str(p.dtype),
            int(torch_npu.get_npu_format(raw)),
            p.storage_offset(),
            p.data_ptr(),
            p.untyped_storage().nbytes(),
            weight_epoch,
            tuple(p.stride()),
            sample,
            getattr(p, "quant_group", None),
            getattr(p, "scale_layout", None),
        )


def sleep_preflight(worker, level):
    from vllm_ascend.ascend_config import get_ascend_config
    import torch_npu

    model = worker.model_runner.get_model()
    preflight_l3_sleep_check(
        get_ascend_config().weight_nz_mode,
        (torch_npu.get_npu_format(p) for p in model.parameters()),
        level=level,
    )
    worker._vahs_weights = tuple(capture_weight_descriptors(model))
    return True


def verify_wakeup(worker):
    if tuple(capture_weight_descriptors(worker.model_runner.get_model())) != worker._vahs_weights:
        raise RecoveryRequired("POST_WAKE_WEIGHT_CORRUPTION")
    del worker._vahs_weights
    return True


class SleepExtension:
    def vahs_sleep_preflight(self, level):
        if getattr(self, "_hybridrsi", None) and self._hybridrsi.logical.version != "Base":
            return {"ok": False, "error": "rollback to Base before sleep", "server_untouched": True}
        try:
            return sleep_preflight(self, level)
        except Exception as e:
            return {"ok": False, "error": str(e), "server_untouched": True}

    def vahs_suspend(self):
        worker = getattr(self, "_hybridrsi", None)
        if worker:
            worker.drain()
            if (
                os.getenv("VAHS_TURBO_SLEEP_SHADOW") == "1"
                or os.getenv("OPEN_RSI_TURBO_SLEEP_SHADOW") == "1"
            ):
                import turbo_camem

                turbo_camem.sync_weight_epoch(worker.logical.weight_content_digest)
                turbo_camem.install_turbo_camem_shadow()
            worker.banks.suspend_all_for_sleep()
            worker.attached = False
            worker.bank = None
        return True

    def vahs_wake_verify(self):
        verify_wakeup(self)
        worker = getattr(self, "_hybridrsi", None)
        if worker:
            worker.banks.suspended_for_sleep = False
            if not worker.runner.cudagraph_manager.graphs:
                worker.runner.capture_model()
            worker.boot_map = graph_identity_map(worker.runner.cudagraph_manager.graphs.items())
        return True
