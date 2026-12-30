"""Capture transaction-window deltas without wrapping inference methods."""

from pathlib import Path

from tools.v2_950dt_verify.common import atomic
from vllm_ascend_hotswap.adapters.vllm_ascend import HybridRsiVllmExtension, hsb_memory
from vllm_ascend_hotswap.core.graph_bank import reclaim_memory


def _reclaim_npu():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return

    if getattr(torch, "npu", None) is not None:
        reclaim_memory(torch.npu)


class RingWorker(HybridRsiVllmExtension):
    def _vahs_memory(self):
        mem = hsb_memory()
        return dict(
            **mem,
            maps=mem["maps_count"],
            fds=mem["fd_count"],
            **{
                key + "_delta": mem[key] - self.vahs_boot[key]
                for key in ("rss_kib", "maps_count", "fd_count")
            },
            alloc_delta_mb=mem["allocated_mb"] - self.vahs_boot["allocated_mb"],
            res_delta_mb=mem["reserved_mb"] - self.vahs_boot["reserved_mb"],
        )

    def rss_anatomy(self):
        return dict(
            super().rss_anatomy(),
            telemetry=dict(rank=self._hybridrsi.identity.rank, **self._vahs_memory()),
        )

    def hybridrsi_control(self, op, *args, **kwargs):
        if op == "rebaseline_memory":
            w = getattr(self, "_hybridrsi", None)
            if (
                w is None
                or not getattr(self, "vahs_can_rebaseline", False)
                or w.logical.version != "Base"
                or w._active_tx_id is not None
                or w.shadow is not None
            ):
                return dict(ok=False, error="rebaseline requires idle Base before the first trial")
            _reclaim_npu()
            self.vahs_boot = hsb_memory()
            self.vahs_can_rebaseline = False
            rank = w.identity.rank
            atomic(Path(f"worker_{rank}.json"), dict(rank=rank, **self.vahs_boot))
            return dict(ok=True, rank=rank, **self.vahs_boot)
        row = super().hybridrsi_control(op, *args, **kwargs)
        if op in ("check_cleanliness", "rss_anatomy"):
            return row
        w = self._hybridrsi
        rank = w.identity.rank
        if op=="install" and rank==0 and __import__("os").getenv("VAHS_SHADOW_FACTORY"):
            from dataclasses import replace
            from tools.v2_950dt_verify.suites import equivalent
            from vllm_ascend_hotswap.core.types import to_wire
            a,b=equivalent(0,True),equivalent(1,True)
            bad=replace(a,new_source=a.new_source.replace(" / 2.0)", " / 4.0)"))
            noop=replace(a,new_source=a.original_source.replace("self.variance_epsilon","(self.variance_epsilon if True else 1.0)"))
            atomic(Path("candidates.json"),to_wire((a,b,bad,noop,equivalent(2,True))))
        if op == "install":
            self.vahs_boot = hsb_memory()
            self.vahs_can_rebaseline = True
            atomic(Path(f"worker_{rank}.json"), dict(rank=rank, **self.vahs_boot))
        elif op in ("prepare", "shadow_prepare"):
            self.vahs_can_rebaseline = False
        elif op == "activate" and not row.get("error"):
            self.vahs_post = row.get("post_apply_witness")
        elif op == "post_apply":
            self.vahs_post = row
        elif op == "active":
            before = self.vahs_post
            counts = row["device_markers"]
            key = row["version"]
            runtime_only = w.plan.effective_tier == 3 and not w.intent.slots and not w.intent.modules
            if runtime_only:
                hits = None
            elif not w.plan.recapture_decode_graph:
                hits = sum(
                    v - before["infer_call_counts"].get(k, 0) for k, v in row["infer_call_counts"].items()
                )
            elif row["markerless"]:
                hits = self.vahs_delta["infer_hits"] if w.plan.recapture_clean_graph else None
            else:
                hits = counts.get(key, 0) - before["device_markers"].get(key, 0)
            candidate = w.intent.base_version
            self.vahs_delta = dict(
                runtime_readback_ok=bool(row.get("runtime_readback")) if runtime_only else None,
                candidate_hits=counts.get(candidate, 0) - before["device_markers"].get(candidate, 0)
                if w.plan.rollback
                else 0,
                infer_hits=hits,
                replays_delta=row["graph_replays"] - before["graph_replays"],
                decode_py_calls=row["decode_python_calls"] - before["decode_python_calls"],
                graph_map_preserved=row["graph_map"] == before["graph_map"],
                pid_preserved=row["incarnation"] == before["incarnation"],
            )
        elif op in ("commit", "abort"):
            w.assert_post_tx_clean()
            self.vahs_can_rebaseline = False
            if op == "commit" and (w.logical.version == "Base" or getattr(w.plan, "rollback", False)):
                _reclaim_npu()
            atomic(
                Path(f"worker_{rank}.json"),
                dict(
                    rank=rank,
                    dp_rank=w.identity.dp_rank,
                    version=w.logical.version,
                    tx_id=row["tx_id"],
                    all_restored=True,
                    banks=len(w.banks.committed_banks),
                    **self._vahs_memory(),
                    **(self.vahs_delta if op == "commit" else {}),
                ),
            )
        return row

    # The base class alias is bound to its own implementation at class creation.
    hotswap_control = hybridrsi_control
