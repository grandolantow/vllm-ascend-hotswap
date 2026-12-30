"""Read-only sampling of resident identities, execution evidence and device telemetry."""

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from ..core.graph_bank import descriptor_key, graph_identity_map
from ..core.types import ConsistencyError, MemorySnapshot, RecoveryRequired, to_wire
from .attach import assigned_devices
from .compiler_lifecycle import CompilerLifecycle
from .patching import slot_digest
from .quirks import sample_tensor_bytes as _sample_tensor_bytes


def hsb_memory(devices=None, *, npu=None):
    visible = assigned_devices(devices)
    if npu is None:
        if visible != assigned_devices():
            raise ValueError("visibility mismatch")
        import torch

        npu = torch.npu
    index = npu.current_device()
    if not 0 <= index < len(visible):
        raise ValueError("unassigned local device")
    npu.synchronize()
    free, total = npu.mem_get_info()
    stats = npu.memory_stats()
    proc = Path("/proc/self")
    rss = maps = fds = 0
    if proc.is_dir():
        rss = int((proc / "status").read_text().split("VmRSS:")[1].split()[0])
        with (proc / "maps").open("rb") as stream:
            maps = sum(1 for _ in stream)
        fds = len(list((proc / "fd").iterdir()))
    snap = MemorySnapshot(
        (total - free) / 2**20,
        npu.memory_allocated() / 2**20,
        npu.memory_reserved() / 2**20,
        stats.get("segment.all.current", 0),
        stats.get("inactive_split_bytes.all.current", 0),
        stats.get("num_alloc_retries", 0),
        stats.get("num_ooms", 0),
        rss,
        maps,
        fds,
    )
    return dict(device=str(visible[index]), pid=os.getpid(), **to_wire(snap))


def _sample_weights(model, torch):
    """Bound host transfers per tensor. Read raw physical bytes for NPU NZ/C0_16 & CPU tensors."""
    weights = hashlib.sha256()
    pointers = []
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is not None and callable(getattr(npu_mod, "synchronize", None)):
        try:
            if not callable(getattr(npu_mod, "is_available", None)) or npu_mod.is_available():
                npu_mod.synchronize()
        except Exception:
            pass
    torch_npu = sys.modules.get("torch_npu")
    for name, p in model.named_parameters():
        pointers.append(p.data_ptr())
        raw = p.detach()
        fmt = None
        if getattr(getattr(raw, "device", None), "type", None) == "npu" and torch_npu is not None:
            try:
                fmt = int(torch_npu.get_npu_format(raw))
            except Exception:
                fmt = None
        weights.update(json.dumps([name, list(p.shape), str(p.dtype), list(p.stride()), fmt]).encode())
        weights.update(_sample_tensor_bytes(raw, torch))
    return weights.hexdigest(), pointers


class WitnessCollector:
    def __init__(self, worker):
        self.worker = worker

    def _check_serving_graphs(self):
        worker = self.worker
        if worker.bank is None:
            return
        manager = worker.runner.cudagraph_manager
        if (
            manager is not worker.bank.manager
            or manager.graphs.keys() != worker.bank.descriptors.keys()
            or any(manager.graphs[k] is not lease.graph for k, lease in worker.bank.descriptors.items())
        ):
            raise RecoveryRequired("serving graph differs from graph bank")

    def receipt(self, base_receipt, env, op, **kw):
        worker = self.worker
        if op in ("commit", "inspect", "abort"):
            worker._check_serving_graphs()
        return base_receipt(env, op, **kw)

    def snapshot(self, base_snapshot, *, include_memory=False):
        worker = self.worker
        worker._check_serving_graphs()
        row = base_snapshot(include_memory=include_memory)
        if getattr(worker, "decode_events", None):
            worker.decode_events[-1][1].synchronize()
            row = replace(row, step_ms=tuple(float(a.elapsed_time(b)) for a, b in worker.decode_events))
        if not worker.bank:
            row = replace(
                row,
                graph_map=worker.boot_map,
                descriptor_graphs={
                    descriptor_key(d): graph_identity_map([(d, g)])[str(d.num_tokens)]
                    for d, g in worker.runner.cudagraph_manager.graphs.items()
                }
                if worker.boot_map
                else {},
                bank_states={"Base": "active"} if worker.boot_map else {},
                active_bank_count=int(bool(worker.boot_map)),
            )
        row = replace(
            row,
            base_graph_map=worker.boot_map,
            markerless=not worker.bank or worker.bank.artifact is None,
            code_fingerprint=worker.fingerprint() if worker._active_tx_id and worker.activated else "",
            bucket_replays=dict(worker.bucket_replays),
            excluded_probe_calls=dict(worker.excluded_probe_calls),
            decode_shapes=tuple(sorted(getattr(worker, "decode_shapes", ()))),
            prefill_calls=getattr(worker, "prefill_calls", 0),
            capture_hits=dict(worker.capture_hits),
        )
        if worker.bank:
            counts, tags = {}, worker.bank.symbol_bucket_tags
            for symbol, cells in worker.bank.symbol_bucket_markers.items():
                counts[symbol] = {}
                for key, buf in cells.items():
                    count = int(buf[0].item())
                    counts[symbol][key] = count
                    tag = tags.get(symbol, {}).get(key)
                    if tag is not None and count and int(buf[1].item()) % (1 << 64) != tag:
                        raise ConsistencyError("wrong device artifact")
            totals = {
                symbol: sum(values.values()) for symbol, values in counts.items() if symbol != "attention"
            }
            buckets = {}
            for cells in counts.values():
                for key, value in cells.items():
                    n = key.partition(":")[0]
                    buckets[n] = buckets.get(n, 0) + value
            row = replace(
                row,
                bucket_markers=buckets,
                symbol_bucket_markers=counts,
                symbol_bucket_tags=tags,
                descriptor_graphs=worker.bank.descriptor_graphs,
                device_markers={**row.device_markers, **totals},
            )
        if worker._active_tx_id and worker.activated:
            if worker._paired_graph():
                CompilerLifecycle(worker).validate_post_probe()
            if worker.plan.deleted_members:
                absent = []
                for patch in worker.intent.modules:
                    for name in worker.plan.deleted_members:
                        if name.startswith(patch.module_name + "."):
                            *parents, key = name[len(patch.module_name) + 1 :].split(".")
                            owner = sys.modules[patch.module_name]
                            for part in parents:
                                owner = vars(owner)[part]
                            if key not in vars(owner):
                                absent.append(name)
                row = replace(row, removed_symbols=tuple(sorted(absent)))
            if worker.intent.launch_updates:
                observed = worker._runtime_values(worker.runtime.snapshot())
                if observed == worker.runtime_expected:
                    # Compare the actual dispatch table in requests first. The witness
                    # uses the caller's units, including unambiguous token subsets.
                    sizes = worker.intent.launch_updates.get("cuda_graph_bs")
                    if not worker.plan.rollback and sizes and sizes != observed["cuda_graph_bs"]:
                        tokens = dict(zip(worker.runtime_expected["cuda_graph_bs"], sizes))
                        observed["cuda_graph_bs"] = [tokens[n] for n in observed["cuda_graph_bs"]]
                    row = replace(row, runtime_readback=observed)
        return row

    def memory(self):
        row = hsb_memory()
        row.pop("device")
        row.pop("pid")
        return MemorySnapshot(**row)

    def markers(self):
        worker = self.worker
        banks = [*worker.banks.committed_banks.values(), *worker.banks.staged_banks.values()]
        return {
            b.version: sum(
                int(marker[0].item()) for marker in {id(m): m for m in b.artifact.values()}.values()
            )
            for b in banks
            if b.artifact is not None
        }

    def evidence_snapshot(self, *, include_memory=False):
        worker = self.worker
        if (
            hasattr(worker, "runner")
            and worker.bank
            and worker.runner.cudagraph_manager is not worker.bank.manager
        ):
            raise ConsistencyError("runner graph bank changed")
        artifacts = dict(
            installed=slot_digest(worker.slots),
            captured=worker.bank.captured_digest if worker.bank else slot_digest({}),
            version=worker.bank.version if worker.bank else "Base",
        )
        if hasattr(worker, "capture_profile_ms"):
            artifacts["capture_profile_ms"] = worker.capture_profile_ms
        proof = getattr(worker.hook, "last_invalidation", None)
        if proof is not None:
            artifacts["compiler_invalidation"] = proof.copy()
        return worker.snapshot(include_memory=include_memory), list(worker.dispatch), artifacts
