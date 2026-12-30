"""Worker-side diagnostics. All measurement hooks have explicit finite lifetimes."""

from collections import Counter
import csv
import inspect
from importlib import import_module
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


NORM_OPS = {
    "AscendGemmaRMSNorm": "DeviceOperator.npu_gemma_rms_norm",
    "AscendRMSNorm": "torch_npu.npu_rms_norm",
}


def live_norm(model):
    from vllm_ascend_hotswap.adapters.vllm_ascend import first_input_norm

    layernorm = import_module("vllm_ascend.ops.layernorm")
    path, module = first_input_norm(model.named_modules())
    for name in NORM_OPS:
        cls = getattr(layernorm, name, None)
        if cls and isinstance(module, cls) and type(module).forward_oot is cls.forward_oot:
            bound = getattr(module, "_forward_method", module.forward_oot)
            require(getattr(bound, "__func__", None) is cls.forward_oot, "inactive norm dispatch")
            return dict(name=name, path=path)
    raise RuntimeError("unsupported live input norm: " + type(module).__name__)


def source(norm):
    if norm:
        name = "AscendRMSNorm" if norm is True else norm
        require(name in NORM_OPS, "unsupported norm class")
        cls = getattr(import_module("vllm_ascend.ops.layernorm"), name)
        method = inspect.getsource(cls.forward_oot)
        # Change only the non-residual call. Do not fall back to rewriting
        # variance_epsilon in the fused add branch or in the final norm.
        pattern = re.escape(NORM_OPS[name]) + r"\(\s*x,\s*self\.weight,\s*self\.variance_epsilon\s*,?\s*\)"
        calls = re.findall(pattern, method)
        if not calls and "residual" not in method and method.count("self.variance_epsilon") == 1:
            # Legacy single-path norms have no fused branch to protect.
            op, change = "self.variance_epsilon", "(self.variance_epsilon + 1e-2)"
        else:
            require(len(calls) == 1, "unexpected unfused norm implementation")
            op = calls[0]
            epsilon = "self.variance_epsilon + 1e-2"
            if name == "AscendRMSNorm":
                epsilon += " if self.hidden_size > 256 else self.variance_epsilon"
            change = op.replace("self.variance_epsilon", epsilon)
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


def fused_norm(broken=False):
    from dataclasses import replace
    import ast

    module = source(True)[2]
    src = module.original_source
    custom = "torch.ops._C_ascend.npu_add_rms_norm_bias"
    name = custom if custom in src else "torch_npu.npu_add_rms_norm"
    pattern = r"(" + re.escape(name) + r"\(\s*)x(\s*,\s*residual\s*,)"
    changed, count = re.subn(pattern, r"\g<1>((x * 2.0) / 2.0)\g<2>", src)
    require(count == 1, "unexpected fused AscendRMSNorm branch")
    if broken:
        # Keep the operator ABI intact but interpose arithmetic on output 0
        # before quantization. Evaluate the kernel once, preserving all other outputs.
        calls = [
            node for node in ast.walk(ast.parse(changed))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == name
        ]
        require(len(calls) == 1, "ambiguous fused AscendRMSNorm call")
        call = ast.get_source_segment(changed, calls[0])
        changed = changed.replace(call, f"(lambda out: (out[0] * 2.0, *out[1:]))({call})", 1)
    return replace(module, new_source=changed)


class Cold(HybridRsiVllmExtension):
    def vahs_measure(self, op, value=None):
        return probe(self, op, value)

    def init_worker_extension(self):
        # Independent process, before model construction, compilation and graph capture.
        if os.environ["VAHS_ARM"] in ("cold_native","cold_native_tp2"):
            from vllm_ascend.ops.activation import AscendSiluAndMul
            from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
            from vllm_ascend_hotswap import NativeArtifactRef
            import json

            refs = json.loads((Path("/native/manifest.json") if Path("/native/manifest.json").exists() else Path("native/manifest.json")).read_text())
            ref = NativeArtifactRef(**next(x for x in refs if x["name"] == "v2_causal_scale"))
            verifier = NativeArtifactVerifier()
            compiled = bool(getattr(self.vllm_config.compilation_config, "mode", 0))
            run = verifier.callable(verifier.verify_static(ref), compiled=compiled)
            AscendSiluAndMul.forward_oot = lambda self, x: run(x, False if compiled else None)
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


def boot_artifact(runner):
    from vllm_ascend_hotswap.adapters.compiler_bank import wrappers
    for wrapper in wrappers(runner):
        name=getattr(wrapper,"_aot_compilation_path",None)
        if name:
            path=Path(name)
            if path.is_file() and path.stat().st_size:
                return path,wrapper.forward.__globals__
    raise RuntimeError("missing populated boot AOT")


def contamination(worker, case):
    from copy import copy
    from types import SimpleNamespace
    from vllm_ascend_hotswap.adapters.hooks import HookStack
    from vllm_ascend_hotswap.adapters.artifact_store import ArtifactStore
    from .common import file_sha
    import torch
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(worker.vllm_config):
        path, namespace = boot_artifact(worker.model_runner)
        sha = file_sha(path)
        load = torch.compiler.load_compiled_function
        with path.open("rb") as f:
            stale = load(f, f_globals=namespace)
        require(callable(stale), "unloadable boot artifact")
        # Isolate the negative transaction. Neither the live wrapper nor its
        # counters are overwritten. The loader guard observes real load attempts.
        hook = copy(compiler_hook(worker))
        with HookStack() as stack:
            hook.guard_loaders(stack)
            hook.aot_loaded_before = hook._loaded()
            store = ArtifactStore()
            stack.callback(store.close)
            identity = dict(source_sha256=sha)
            key = store.publish(
                identity,
                "boot-contamination",
                path.read_bytes(),
                dict(regions={"boot": sha}, serialized_regions={"boot": sha}, nodes=[sha], matches={}),
            )
            unit = store.root / key / "unit.aot"
            store.open(key, identity)
            try:
                if case == "stale_callable":
                    hook.assert_no_aot_bypass([SimpleNamespace(aot_compiled_fn=stale)])
                elif case == "boot_directory":
                    with path.open("rb") as f:
                        torch.compiler.load_compiled_function(f, f_globals=namespace)
                elif case == "load_attempt":
                    with unit.open("rb") as f:
                        try:
                            torch.compiler.load_compiled_function(f, f_globals=namespace)
                        except CompiledOpBypassError:
                            pass
                    require(hook._loader_guard[0] == 1, "missing guarded loader attempt")
                    hook.assert_no_aot_bypass([])
                elif case == "replacement":
                    replacement = unit.with_suffix(".corrupt")
                    replacement.write_bytes(unit.read_bytes() + b"corruption")
                    replacement.chmod(0o444)
                    replacement.replace(unit)
                    require(file_sha(unit) != sha, "contamination absent")
                    store.open(key, identity)
            except CompiledOpBypassError as exc:
                require(file_sha(path) == sha and "AOT_TIER2_STALE_RELOAD" in str(exc), "boot drift")
                return dict(case=case, error=str(exc), boot_sha256=sha, staged_sha256=file_sha(unit))
        raise RuntimeError("stale AOT accepted")


def graph_ids(manager):
    return sorted((str(k),id(v)) for k,v in manager.graphs.items())


def probe(worker, op, value=None):
    if op == "profile_detach":
        return profile_detach(worker)
    import torch

    runner = worker.model_runner
    model = runner.get_model()
    rank = worker.rank
    if op=="steps_begin":
        from vllm_ascend_hotswap.adapters.hooks import HookStack
        require(not hasattr(worker,"vahs_steps"),"nested evaluation")
        manager=runner.cudagraph_manager
        run=manager.run_fullgraph
        stack=HookStack()
        events=[]
        def timed(*args,**kwargs):
            start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            start.record()
            result=run(*args,**kwargs)
            end.record()
            events.append((start,end))
            return result
        stack.patch(manager,"run_fullgraph",timed)
        worker.vahs_steps=stack,events
        return rank
    if op=="steps_end":
        stack,events=worker.vahs_steps
        del worker.vahs_steps
        stack.close()
        torch.npu.synchronize()
        return [float(a.elapsed_time(b)) for a,b in events]
    if op == "before":
        worker.vahs_stock = identities(worker)
        worker.vahs_memory=(torch.npu.memory_allocated(),torch.npu.memory_reserved())
        worker.vahs_graphs=graph_ids(runner.cudagraph_manager)
        worker.vahs_manager = id(runner.cudagraph_manager)
        return rank
    if op == "clean":
        w = worker._hybridrsi
        w.assert_post_tx_clean()
        current = identities(worker)
        skip = ("silu", "methods") if value in ("native", "silu","w1_tp2_suite","m3_rss10","w2_q32_suite","w1_q32_suite") else ()
        dirty = [k for k, v in worker.vahs_stock.items() if k not in skip and current[k] != v]
        if value == "lazy":
            from vllm_ascend_hotswap.adapters.markers import ROUTES
            require(not ROUTES,"lazy marker route")
            require(
                not w.attached
                and not w.banks.committed_banks
                and id(runner.cudagraph_manager) == worker.vahs_manager
                and worker.vahs_graphs==graph_ids(runner.cudagraph_manager)
                and worker.vahs_memory==(torch.npu.memory_allocated(),torch.npu.memory_reserved()),
                "lazy install captured graphs",
            )
        require(not dirty, f"leaked {dirty}")
        return dict(rank=rank, all_restored=True, attached=w.attached, dangling_details=dirty,
                    **(dict(graph_ids=worker.vahs_graphs,allocated_reserved=worker.vahs_memory)
                       if value=="lazy" else {}))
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
            sizes = sorted({getattr(d, "num_reqs", None) or d.num_tokens for ds in candidates.values() for d in ds})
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
        buf = next(iter(bank.artifact.values()))
        tag = int(buf[1].item()) % (1 << 64)
        require(tag == bank.native_tag and int(buf[0].item()) >= 2, "missing or wrong Block-0 tag")
        verifier = worker._hybridrsi.native_verifier
        mod = next(m for m in verifier.pinned.values() if int(str((json.loads(m.abi_info()) if isinstance(m.abi_info(),str) else m.abi_info())["artifact_tag_u64"]),0)==tag)
        require(mod.__file__.startswith("/proc/self/fd/"),"unexpected DSO path")
        return dict(hits=int(buf[0].item()), artifact_tag_u64=hex(tag), loader=mod.__file__, abi_info=mod.abi_info())
    if op == "cache":
        from vllm_ascend_hotswap.adapters.compiler_bank import configuration, wrappers
        from vllm_ascend_hotswap.adapters.fingerprint import cache_key
        w=worker._hybridrsi
        cfg=configuration(w)
        key=cache_key(value,cfg,rank)
        mutations={k:cache_key(value,{**cfg,k:None},rank) for k in ("model","model_config","compile","cann","parallel","descriptors","schema")}
        require(len(set([key,*mutations.values()]))==8,"cache identity collision")
        return dict(key=key,mutations=mutations,allow=[getattr(m,"_allow_aot_compile",None) for m in wrappers(runner)],
             boot_aot=str(boot_artifact(runner)[0]),
             last=w.hook.last_invalidation)
    if op=="shadow_evidence":
        from vllm_ascend_hotswap.core.types import digest
        w=worker._hybridrsi
        jobs=w.jobs
        result=[]
        for key in jobs.status()["bundles"]:
            manifest=json.loads((jobs.store.root/key/"manifest.json").read_text())
            ident={k:v for k,v in manifest.items() if k not in ("cache_key","artifact_sha256","bundle_file_digests","canonical_fx_digest","fusion_matches","fx","expected_load_units","builder_job_id","completion_status","schema_version")}
            verified,_=jobs.store.open(key,ident)
            rejected=[]
            for k in ("code_sha256","config_sha256","epoch","base_version","rank_compatibility_key","clean_flag"):
                try:
                    jobs.store.open(key,{**ident,k:"contamination"})
                except CompiledOpBypassError:
                    rejected.append(k)
            require(len(rejected)==6,"contaminated bundle accepted")
            result.append(dict(fx=digest(verified["fx"]["regions"]),matches=verified["fusion_matches"],rejected=rejected))
        return result
    if op=="delayed_control":
        pool=worker._hybridrsi.banks
        require(pool.active=="Base" and not pool.staged_banks and pool.max_banks==2,"bank capacity drift")
        pool.max_banks=3
        return True
    if op=="alias_negative":
        from vllm_ascend_hotswap.adapters.markers import validate_storage
        from vllm_ascend_hotswap import ConsistencyError
        bank=worker._hybridrsi.bank
        matrix=bank.symbol_bucket_markers
        validate_storage((matrix,bank.symbol_bucket_tags))
        try:
            validate_storage((matrix,bank.symbol_bucket_tags),(matrix,bank.symbol_bucket_tags))
        except ConsistencyError as exc:
            require("overlapping" in str(exc),str(exc))
            return str(exc)
        raise RuntimeError("aliased live cells accepted")
    if op in ("cache_negatives","x1c"):
        return contamination(worker,value or "boot_directory")
    if op == "norm":
        return live_norm(model)["path"]
    if op == "norm_target":
        return live_norm(model)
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
        speculative = getattr(getattr(worker, "vllm_config", None), "speculative_config", None)
        require(
            logits.ndim == 2 and (logits.shape[0] >= 4 if speculative else logits.shape[0] == 4)
            and torch.isfinite(logits).all(), "invalid logits"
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


_PREFILL_INIT_KERNELS = {
    "_apply_write_kernel",
    "_zero_kv_blocks_kernel",
    "aclnnInplaceZero_ZerosLikeAiCore_ZerosLike",
    "aclnnInplaceFillScalar_FillAiCore_Fill",
}


def _decode_suffix_width(start, trace, steps):
    # Only slot initialization can vary between independent prefill runs.
    before = Counter(start)
    expected = [k for k in start if k not in _PREFILL_INIT_KERNELS]
    matches = []
    for width in range(1, len(trace) // steps + 1):
        boundary = len(trace) - steps * width
        if abs(boundary - len(start)) > 16:
            continue
        launches = trace[boundary:]
        if launches != launches[:width] * steps:
            continue
        prefix = trace[:boundary]
        after = Counter(prefix)
        differences = (before - after) | (after - before)
        if differences.keys() - _PREFILL_INIT_KERNELS:
            continue
        if [k for k in prefix if k not in _PREFILL_INIT_KERNELS] == expected:
            matches.append(width)
    require(len(matches) == 1, "prefill trace changed")
    return matches[0]


def decode_kernels(prefill, full, steps=16):
    """Accept the inferred segmentation only for exact repeated launch sequences."""
    require(prefill and len(prefill) == len(full), "missing rank trace")
    require(type(steps) is int and steps > 0, "invalid decode steps")
    counts = []
    for start, trace in zip(prefill, full):
        if trace[: len(start)] == start:
            launches = trace[len(start) :]
            width, remain = divmod(len(launches), steps)
            require(
                width and not remain and launches == launches[:width] * steps, "unresolved step boundaries"
            )
        else:
            width = _decode_suffix_width(start, trace, steps)
        counts.append([width] * steps)
    return counts
