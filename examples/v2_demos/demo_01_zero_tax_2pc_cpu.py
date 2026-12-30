"""Run real two-phase transactions with simulated device replay and a synthetic ELF."""

import argparse
import asyncio
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify.controls import escapes, negatives
from tools.v2_950dt_verify.common import require
from vllm_ascend_hotswap import (
    HotSwapTransactionController,
    PatchIntent,
    StateCompatibility,
    NativeArtifactRef,
)
from vllm_ascend_hotswap.adapters import vllm_ascend as va
from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
from vllm_ascend_hotswap.adapters.vllm_ascend import VllmWorker
from vllm_ascend_hotswap.adapters.worker import SerialAdapter
from vllm_ascend_hotswap.core.graph_bank import GraphBankKey
from vllm_ascend_hotswap.core.types import ProbeOutcome, digest

# Minimal device doubles matching the adapter regression fixtures.
SLOT = """def build(deps):
    def f(x,marker):
        marker.add_(1)
        return x
    return f
"""
SAME = StateCompatibility.IDENTICAL
DESC = GraphBankKey("FULL", 1)


class Scalar:
    def __init__(self, *args, **kwargs):
        import ctypes

        self.width = args[0] if args else 1
        self.storage = ctypes.create_string_buffer(64)
        self.dtype = "torch.int64"
        self.value = 0

    def data_ptr(self):
        import ctypes

        return (ctypes.addressof(self.storage) + 31) // 32 * 32

    def element_size(self):
        return 8

    def is_contiguous(self):
        return True

    def numel(self):
        return self.width

    def add_(self, n):
        self.value += n

    def __getitem__(self, index):
        return self

    def item(self):
        return self.value


class Graph:
    def __init__(self, marker=None):
        self.marker = marker

    def reset(self):
        self.retired = True

    def replay(self):
        if self.marker:
            self.marker.add_(1)


class Manager:
    def __init__(self):
        self.pool = (0, 1)
        self.hidden_states = object()
        self.graphs = {DESC: Graph()}
        self._capture_descs = {"FULL": [DESC]}
        self.cudagraph_mode = NS(name="FULL_DECODE_ONLY")
        self.capture_sizes = [1]

    def run_fullgraph(self, desc):
        self.graphs[desc].replay()


class Platform:
    _global_graph_pool = (0, 1)

    def graph_pool_handle(self):
        return (0, id(object()), object())


class Attention:
    def forward(self):
        return NS(shape=(1, 32))


class Adapter(SerialAdapter):
    fuse_witness = True

    def __init__(self, workers):
        self.workers = workers
        self._ranks = frozenset(range(len(workers)))
        self.ops = []
        self.fail_clean = False

    def rpc(self, env, op, *args, **kw):
        self.ops.append(op)
        return [w.command(env, op, *args, **kw) for w in self.workers]

    def probe(self, stage, probes):
        for w in self.workers:
            for _ in range(2):
                w.runner.cudagraph_manager.run_fullgraph(DESC)
        tokens = ((2 if self.fail_clean and stage == "active" and self.workers[0].clean else 1,),)
        rows = [ProbeOutcome("p", 1, tokens, digest(tokens), digest(tokens), True, 0)]
        plan = self.workers[0].plan
        if plan and (plan.recapture_clean_graph or plan.requires_compiler_invalidation):
            # Fixed simulated cold reference for the numeric protocol.
            ids = ((1,) * 16,) * 16
            top = ((tuple((k, -float(k)) for k in range(1, 21)),) * 16,) * 16
            rows.append(
                ProbeOutcome(
                    "top20",
                    16,
                    ids,
                    digest(ids),
                    digest(ids),
                    True,
                    0,
                    top20=top,
                    expected_top20=top,
                    mean_kl=0,
                    p99_abs_logprob_diff=0,
                )
            )
        return rows


class Simulation:
    def __init__(self, stack):
        self.stack = stack
        self.boot = Manager()
        self.attn = Attention()
        self.sampler = object()
        self.model = NS(
            named_modules=lambda: [("model.0.self_attn", self.attn)],
            modules=lambda: [self.attn],
            named_parameters=lambda: [],
        )
        self.runner = NS(
            cudagraph_manager=self.boot,
            get_model=lambda: self.model,
            sampler=self.sampler,
            speculator=NS(),
        )
        self.pc = NS(
            tensor_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
            enable_expert_parallel=False,
        )
        self.cfg = NS(
            parallel_config=self.pc,
            model_config=NS(model="m", dtype="bf16", hf_config=NS(to_dict=lambda: {})),
            compilation_config=NS(mode=0),
            cache_config=NS(enable_prefix_caching=False),
        )
        self.backend = NS(_graph_params=NS(events={}))
        self.backend.get_graph_params = lambda: self.backend._graph_params
        self.backend.set_graph_params = lambda sizes: setattr(
            self.backend, "_graph_params", NS(events={}, sfa_params={9: object()})
        )
        self.npu = Mock()
        self.npu.current_device.return_value = 0
        self.npu.is_current_stream_capturing.return_value = True
        self.torch = NS(npu=self.npu, zeros=Mock(side_effect=Scalar), int64="long")
        self.stack.enter_context(
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0", VAHS_ALLOWED_DEVICES="0")
        )
        self.stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "vllm.platforms": NS(current_platform=Platform()),
                    "vllm.config": NS(set_current_vllm_config=lambda cfg: nullcontext()),
                    "vllm_ascend.compilation": NS(acl_graph=self.backend),
                },
            )
        )
        self.stack.enter_context(patch.object(Platform, "_global_graph_pool", (0, 1)))
        self.freeze = self.stack.enter_context(patch.object(va, "_freeze_boot_heap_once"))
        self.captures = []
        self.max_pools = 0
        self.stack.enter_context(patch.object(va, "_capture_model", self.capture))
        self.w = self.worker()
        self.link = Adapter([self.w])
        self.tx = HotSwapTransactionController(self.link, max_events_rows=3)
        stack.callback(self.tx.close)
        self.intent = PatchIntent("Base", slots={"attention@1": SLOT}, state_compatibility=SAME)

    def worker(self, **kwargs):
        with (
            patch.object(Path, "read_text", return_value="(proc) " + "1 " * 24),
            patch.object(os, "readlink", return_value="ns"),
        ):
            return VllmWorker(NS(rank=0, model_runner=self.runner, vllm_config=self.cfg), **kwargs)

    def capture(self, runner, torch, **kw):
        self.max_pools = max(self.max_pools, len(self.w.banks.pools) + 1)
        if self.w.clean:
            require(self.captures[0].retired, "verification graph still resident")
        self.attn.forward()
        graph = Graph(self.w.bucket_markers.get(1))
        runner.cudagraph_manager.graphs[DESC] = graph
        self.captures.append(graph)
        return {}

    def check_cleanliness(self):
        self.w.assert_post_tx_clean()
        require(
            "forward" not in vars(self.attn)
            and self.runner.sampler is self.sampler
            and "run_fullgraph" not in vars(self.runner.cudagraph_manager),
            "leaked observer",
        )
        return True

    async def run(self, clean):
        await self.tx.inspect()
        self.freeze.assert_not_called()
        self.torch.zeros.assert_not_called()
        require(not self.w.attached and self.check_cleanliness(), "early attachment")
        active = await self.tx.apply(replace(self.intent, recapture_clean_graph=clean))
        require(
            active.witness.ok
            and active.witness.clean_graph_verified == clean
            and len(self.captures) == 1 + clean
            and (self.w.bank.artifact is None) == clean,
            "plan mismatch",
        )
        commit_clean = self.check_cleanliness()
        restored = await self.tx.rollback()
        require(
            restored.witness.ok
            and self.runner.cudagraph_manager is self.boot
            and self.captures[-1].retired,
            "failed to restore Base",
        )
        return dict(
            lazy_attach=True,
            recapture_clean_graph=clean,
            captures=len(self.captures),
            commit=active.verdict,
            rollback=restored.verdict,
            commit_clean=commit_clean,
            rollback_clean=self.check_cleanliness(),
        )


def image(*, machine=183, tag="test", init="PyInit_va_native", leak=False, soname=False, witness=True):
    note = dict(abi_tag=tag, abi_version=1, witness_capable=witness, artifact_tag_u64="0x1")
    names = b"\0.shstrtab\0.dynstr\0.dynsym\0.note.vahs.abi\0.dynamic\0"
    strings = b"\0"
    symbols = bytes(24)
    for name in [init, "vahs_abi_info"] + (["launch"] if leak else []):
        symbols += struct.pack("<IBBHQQ", len(strings), 18, 0, 1, 0, 0)
        strings += name.encode() + b"\0"
    payload = b""
    headers = bytes(64)
    for name, kind, link, content in [
        (b".shstrtab", 3, 0, names),
        (b".dynstr", 3, 0, strings),
        (b".dynsym", 11, 2, symbols),
        (b".note.vahs.abi", 7, 0, json.dumps(note).encode()),
        (b".dynamic", 6, 2, struct.pack("<qQ", 14 if soname else 0, 1)),
    ]:
        headers += struct.pack(
            "<IIQQQQIIQQ", names.index(name), kind, 0, 0, 64 + len(payload), len(content), link, 0, 1, 0
        )
        payload += content
    return (
        struct.pack(
            "<16sHHIQQQIHHHHHH",
            b"\x7fELF\x02\x01",
            3,
            machine,
            1,
            0,
            0,
            64 + len(payload),
            0,
            64,
            0,
            0,
            64,
            6,
            1,
        )
        + payload
        + headers
    )


def publish(root, data):
    sha = hashlib.sha256(data).hexdigest()
    p = root / sha / f"ext_{sha[:16]}.so"
    p.parent.mkdir()
    p.write_bytes(data)
    p.chmod(0o444)
    return NativeArtifactRef(
        "test", str(p), sha, "test", "vllm_ascend.ops.activation:AscendSiluAndMul.forward_oot"
    )


async def main():
    plans = {}
    for name in ("A", "B"):
        with ExitStack() as stack:
            plans[name] = await Simulation(stack).run(name == "B")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        controls = negatives(NativeArtifactVerifier("test", allowed_roots=[root]), publish(root, image()))
    return dict(ok=True, device="simulated", plans=plans, escaped_l4=escapes(), elf64_rejected=controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    print(json.dumps(asyncio.run(main()), indent=None if parser.parse_args().json else 2))
