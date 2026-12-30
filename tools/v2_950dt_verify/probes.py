"""Worker-side diagnostics. All measurement hooks have explicit finite lifetimes."""

from collections import Counter
import csv
import inspect
import math
import json
import re
import os
from pathlib import Path
import textwrap

from vllm_ascend_hotswap import CompiledOpBypassError, ModulePatch
from vllm_ascend_hotswap.adapters.vllm_ascend import HybridRsiVllmExtension
from vllm_ascend_hotswap.adapters.runtime import (
    TurboCaMemGenerationHook,
    capture_weight_descriptors,
    can_share_cross_process_ipc,
)
from vllm_ascend_hotswap.core.graph_bank import reclaim_memory
from .common import require


def source(norm):
    if norm:
        from vllm_ascend.ops.layernorm import AscendRMSNorm as cls

        method = inspect.getsource(cls.forward_oot)
        unfused = "torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)"
        if unfused in method:
            op = unfused
            change = (
                "torch_npu.npu_rms_norm(x, self.weight, "
                "self.variance_epsilon + 1e-2 if self.hidden_size > 256 else self.variance_epsilon)"
            )
        else:
            op, change = "self.variance_epsilon", "(self.variance_epsilon + 1e-2)"
    else:
        from vllm_ascend.ops.activation import AscendSiluAndMul as cls

        method = inspect.getsource(cls.forward_oot)
        op = "torch_npu.npu_swiglu(x)"
        change = f"({op} * 0.99)"
    original = inspect.getsource(cls)
    require(op in method and original.count(method) == 1, "unexpected operator implementation")
    changed = method.replace(op, change)
    return (
        cls,
        changed,
        ModulePatch(
            cls.__module__,
            cls.__module__.replace(".", "/") + ".py",
            original,
            original.replace(method, changed),
        ),
    )


class Cold(HybridRsiVllmExtension):
    def vahs_measure(self, op, value=None):
        return probe(self, op, value)

    def init_worker_extension(self):
        # Independent process, before model construction, compilation and graph capture.
        if os.environ["VAHS_ARM"] == "cold_native":
            from vllm_ascend.ops.activation import AscendSiluAndMul
            from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
            from vllm_ascend_hotswap import NativeArtifactRef
            import json

            refs = json.loads(Path("native/manifest.json").read_text())
            ref = NativeArtifactRef(**next(x for x in refs if x["name"] == "v2_causal_scale"))
            verifier = NativeArtifactVerifier()
            run = verifier.callable(verifier.verify_static(ref), False)
            AscendSiluAndMul.forward_oot = lambda self, x: run(x, None)
        else:
            cls, method, _ = source(os.environ["VAHS_ARM"] == "cold_norm")
            if os.environ["VAHS_ARM"].startswith("cold_silu_"):
                index = int(os.environ["VAHS_ARM"].rsplit("_", 1)[1])
                method = method.replace(" * 0.99)", f" * {0.99 - index * 0.001})")
            ns = vars(inspect.getmodule(cls)).copy()
            exec(textwrap.dedent(method), ns)
            cls.forward_oot = ns["forward_oot"]


def layout_guard():
    import torch
    import torch_npu

    class Backend:
        def describe_weights(self, manifest):
            return manifest

        def stage(self, manifest, *, shared_weights, isolated_state):
            require(isolated_state, "state sharing")
            return shared_weights is not None

    hook = TurboCaMemGenerationHook(Backend())
    nd = torch.randn(128, 128, dtype=torch.float16, device="npu")
    nz = torch_npu.npu_format_cast(nd, 29)

    def describe(tensor):
        layer = torch.nn.Module()
        layer.register_parameter("w", torch.nn.Parameter(tensor, requires_grad=False))
        return tuple(capture_weight_descriptors(layer))

    a, b = describe(nd), describe(nz)
    require((a[0].nz_format, b[0].nz_format) == (2, 29), "layout conversion not observed")
    outcomes = [hook.stage_generation(x, y) for x, y in ((a, a), (b, b), (a, b), (b, a))]
    allowed, reason = can_share_cross_process_ipc(b)
    require(
        outcomes == [True, True, False, False] and not allowed and "ERR00002" in reason, "unsafe alias"
    )
    return dict(formats=[2, 29], shared=outcomes, ipc=reason)


def attention(model):
    return next(
        m
        for p, m in model.named_modules()
        if p.endswith(".self_attn") and not set(p.split(".")) & {"vision", "visual", "vision_model"}
    )


def profile_detach(worker):
    worker.profiler = None
    return worker.profiler is None


class ProfileOnly:
    """Expose only the post-profile cleanup RPC on the stock baseline."""

    def vahs_detach_profiler(self):
        return profile_detach(self)


def identities(worker):
    from vllm_ascend.ops.activation import AscendSiluAndMul
    from vllm.compilation.backends import VllmBackend
    from vllm.utils import gc_utils
    from vllm import envs

    runner = worker.model_runner
    model = runner.get_model()
    attn = attention(model)
    return dict(
        forward=id(vars(attn).get("forward")),
        sampler=id(runner.sampler),
        run_fullgraph=id(vars(runner.cudagraph_manager).get("run_fullgraph")),
        backend=id(VllmBackend.__call__),
        gc_freeze=id(getattr(gc_utils, "freeze_gc_for_cudagraph_capture", None)),
        silu=id(AscendSiluAndMul.forward_oot),
        methods=[id(m._forward_method) for m in model.modules() if isinstance(m, AscendSiluAndMul)],
        env={
            k: repr(vars(envs).get(k, "missing"))
            for k in ("VLLM_USE_AOT_COMPILE", "VLLM_DISABLE_COMPILE_CACHE")
        },
        cache=os.environ.get("ASCEND_CACHE_PATH"),
    )


def compiler_hook(worker):
    from vllm_ascend_hotswap.adapters.compiler import NativeCompilerCacheHook, ScopedVllmBackendObserver

    hook = worker._hybridrsi.hook
    if hook is None:
        runner = worker.model_runner
        hook = NativeCompilerCacheHook(runner, ScopedVllmBackendObserver(runner), ("AscendRMSNorm",))
    return hook


def probe(worker, op, value=None):
    if op == "profile_detach":
        return profile_detach(worker)
    import torch

    runner = worker.model_runner
    model = runner.get_model()
    rank = worker.rank
    if op == "before":
        worker.vahs_stock = identities(worker)
        worker.vahs_manager = id(runner.cudagraph_manager)
        return rank
    if op == "clean":
        w = worker._hybridrsi
        w.assert_post_tx_clean()
        current = identities(worker)
        skip = ("silu", "methods") if value in ("native", "silu") else ()
        dirty = [k for k, v in worker.vahs_stock.items() if k not in skip and current[k] != v]
        if value == "lazy":
            require(
                not w.attached
                and not w.banks.committed_banks
                and id(runner.cudagraph_manager) == worker.vahs_manager,
                "lazy install captured graphs",
            )
        require(not dirty, f"leaked {dirty}")
        return dict(rank=rank, all_restored=True, attached=w.attached, dangling_details=dirty)
    if op == "runtime":
        manager = runner.cudagraph_manager
        decode_descs = getattr(manager, "_decode_descs", None)
        if decode_descs:
            sizes = sorted(
                {
                    d.num_reqs
                    for table in decode_descs.values()
                    for d in table
                    if getattr(d, "num_reqs", None) is not None
                }
            )
        elif candidates := getattr(manager, "_candidates", None):
            sizes = sorted({d.num_tokens for ds in candidates.values() for d in ds})
        else:
            sizes = list(getattr(manager, "capture_sizes", []))
        return {"cuda_graph_bs": sizes}
    if op == "escape":
        import gc
        from vllm_ascend.ops import activation

        if value == "module":
            require(not hasattr(activation, "_vahs_escape"), "alias already exists")
            activation._vahs_escape = activation.AscendSiluAndMul.forward_oot
        elif value in ("heap", "frozen"):
            worker.vahs_hidden = [activation.AscendSiluAndMul.forward_oot]
            if value == "frozen":
                # The boot heap is already frozen. Keep it frozen after dropping our reference.
                gc.freeze()
                require(
                    not any(
                        x is worker.vahs_hidden
                        for x in gc.get_referrers(activation.AscendSiluAndMul.forward_oot)
                    ),
                    "frozen reference still visible",
                )
        else:
            vars(activation).pop("_vahs_escape", None)
            vars(worker).pop("vahs_hidden", None)
        return True
    if op == "layout":
        return layout_guard()
    if op == "block0":
        bank = worker._hybridrsi.bank
        buf = bank.artifact[1]
        tag = int(buf[1].item()) % (1 << 64)
        require(tag == bank.native_tag and int(buf[0].item()) >= 2, "missing or wrong Block-0 tag")
        return dict(hits=int(buf[0].item()), artifact_tag_u64=hex(tag))
    if op == "x1c":
        hook = compiler_hook(worker)
        # Inject the stale-load signal into a real live compile wrapper, restore even on rejection.
        from unittest.mock import patch

        target = next(m for m in model.modules() if hasattr(m, "_allow_aot_compile"))
        with (
            patch.object(hook, "aot_loaded_before", hook._loaded(), create=True),
            patch.object(target, "_allow_aot_compile", False),
            patch.object(target, "aot_compiled_fn", None, create=True),
            patch.object(target, "was_aot_compile_fn_loaded_from_disk", True, create=True),
        ):
            try:
                hook.assert_no_aot_bypass([target])
            except CompiledOpBypassError as exc:
                return str(exc)
        raise RuntimeError("accepted stale AOT")
    if op == "norm":
        from vllm_ascend.ops.layernorm import AscendRMSNorm

        paths = [
            p
            for p, m in model.named_modules()
            if isinstance(m, AscendRMSNorm) and p.endswith("model.norm")
        ]
        require(len(paths) == 1, "no unique unfused norm")
        return paths[0]
    if op == "trim":
        reclaim_memory(torch.npu)
        return [os.getpid(), os.getppid()]
    if op == "logits_begin" and rank == 0:
        worker.vahs_missing = "compute_logits" not in vars(model)
        original = model.compute_logits
        worker.vahs_logits = []

        def observe(*args, **kwargs):
            logits = original(*args, **kwargs)
            if logits is not None:
                worker.vahs_logits.append(logits.detach().clone())
            return logits

        worker.vahs_original = original
        model.compute_logits = observe
    elif op == "logits_end" and rank == 0:
        if worker.vahs_missing:
            del model.compute_logits
        else:
            model.compute_logits = worker.vahs_original
        del worker.vahs_original
        logits = torch.cat(worker.vahs_logits).float().cpu()
        del worker.vahs_logits
        require(
            logits.ndim == 2 and logits.shape[0] == 4 and torch.isfinite(logits).all(), "invalid logits"
        )
        logits.numpy().tofile(value)
    return rank


def trace_files(root):
    return {
        p: p.stat().st_mtime_ns
        for name in ("kernel_details.csv", "trace_view.json")
        for p in root.rglob(name)
    }


def device_events(stream):
    data = json.load(stream)
    events = data["traceEvents"] if isinstance(data, dict) else data
    device = re.compile(r"Ascend Hardware|Stream|NPU|AI[_ ]?Core|AI[_ ]?CPU|HCCL", re.I)
    processes, threads = set(), set()
    for event in events:
        if event.get("ph") != "M" or not device.search(str((event.get("args") or {}).get("name", ""))):
            continue
        if event.get("name") == "process_name":
            processes.add(event["pid"])
        elif event.get("name") == "thread_name":
            threads.add((event["pid"], event["tid"]))
    for e in events:
        pid, tid = e.get("pid"), e.get("tid")
        categories = set(re.sub("[ _-]", "", e.get("cat", "").lower()).split(","))
        if e.get("ph") == "X" and (
            pid in processes
            or (pid, tid) in threads
            or categories
            & {"kernel", "kernels", "npukernel", "ascendhardware", "npu", "aicore", "aicpu", "hccl"}
            or device.search(f"{pid} {tid}")
        ):
            yield e["name"], e["dur"]


def kernels(files):
    files = sorted(files)
    durations = Counter()
    count = 0
    sequences = []
    for source in ("kernel_details.csv", "trace_view.json"):
        for file in files:
            if file.name != source:
                continue
            sequence = []
            with file.open(encoding="utf-8-sig", newline="") as f:
                rows = (
                    ((r["Name"], r["Duration(us)"]) for r in csv.DictReader(f, skipinitialspace=True))
                    if source.endswith(".csv")
                    else device_events(f)
                )
                for name, value in rows:
                    us = float(value)
                    require(math.isfinite(us) and us >= 0, "invalid kernel duration")
                    sequence.append(name)
                    durations[name] += us
                    count += 1
            if sequence:
                sequences.append(sequence)
        if count:
            return dict(
                count=count,
                sequences=sequences,
                duration_us=dict(durations),
                source=source,
                trace=list(map(str, files)),
            )
    raise RuntimeError("missing device profiler rows")


class Measured(HybridRsiVllmExtension):
    def vahs_measure(self, op, value=None):
        return probe(self, op, value)


def decode_kernels(prefill, full, steps=16):
    """Accept the inferred segmentation only for exact repeated launch sequences."""
    require(prefill and len(prefill) == len(full), "missing rank trace")
    counts = []
    for start, trace in zip(prefill, full):
        require(trace[: len(start)] == start, "prefill trace changed")
        launches = trace[len(start) :]
        width, remain = divmod(len(launches), steps)
        require(
            width and not remain and launches == launches[:width] * steps, "unresolved step boundaries"
        )
        counts.append([len(launches[i : i + width]) for i in range(0, len(launches), width)])
    return counts
