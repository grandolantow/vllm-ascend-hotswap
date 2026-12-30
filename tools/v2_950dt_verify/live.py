"""In-container orchestrator. Each independent cold reference gets a fresh interpreter."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from vllm_ascend_hotswap import (
    ConsistencyError,
    HotSwapTransactionController,
    NativeArtifactRef,
    PatchIntent,
    RecoveryRequired,
    StateCompatibility,
    Verdict,
)
from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
from vllm_ascend_hotswap.adapters.vllm_ascend import VllmAscendHotSwapAdapter, to_wire
from vllm_ascend_hotswap.core.graph_bank import reclaim_memory
from . import metrics, probes
from .common import MARKER, ROOT, atomic, require
from .controls import negatives
from .run_stage_a import BF16, TRACKS, W8


def read(name):
    path=Path(name+".json")
    if name=="native/manifest" and Path("/native/manifest.json").exists():
        path=Path("/native/manifest.json")
    if name.startswith("cold_") and Path("/references").is_dir():
        path=Path("/references")/(name+".json")
        end=time.monotonic()+450
        while not path.is_file() and time.monotonic()<end:
            time.sleep(1)
        data=json.loads(path.read_text())
        require(data["ok"],"cold reference failed")
        data["logits"]=str(path.parent/data["logits"])
        return data
    return json.loads(path.read_text())


def reduced_graph_probes(base, descriptors, *, repeats=1):
    """Keep exact negative proofs separate from the staggered Top-20 window."""
    requests = {p["request"]["batch"]: p for p in base if "request" in p}
    keys = [key for key, (_, batch) in descriptors.items() if batch not in (1, 2)]
    require(keys, "missing excluded descriptors")
    negative = [
        dict(requests[descriptors[key][1]], id=f"excluded-{key if repeats == 1 else i}",
             excluded_descriptor=key)
        for key in keys for i in range(repeats)
    ]
    return [*base[:2], *negative, dict(base[-1], excluded_probe=keys)]


def intent(**kwargs):
    return PatchIntent("Base", state_compatibility=StateCompatibility.IDENTICAL, **kwargs)


def lazy_norm(clean):
    from .suites import equivalent
    return intent(modules=(equivalent(norm=True),),recapture_clean_graph=clean)


def canary_prompts(batch):
    return [
        "Continue counting by one. Use only numbers separated by commas.\n"
        + ", ".join(str(n) for n in range(100 + i, 110 + i))
        + ","
        for i in range(batch)
    ]


class Session:
    def __init__(self, track, arm):
        if os.getenv("VAHS_TARGET_ARM",arm)=="norm" or os.getenv("VAHS_POPULATE_BOOT_AOT")=="1":
            os.environ.update(VLLM_USE_AOT_COMPILE="1",VLLM_DISABLE_COMPILE_CACHE="0")

        cards, model, _, _ = TRACKS[track]
        if arm.startswith("cold_silu_"):
            arm = "cold_silu"
        self.arm = "lazy" if arm.startswith("lazy_") else arm
        arm = os.getenv("VAHS_TARGET_ARM", arm)
        if arm == "reference_runtime":
            arm = "runtime"
        self.tp = len(cards)
        self.sizes = [1, 2] if self.tp == 2 else [1, 2, 4] if arm in ("runtime", "restart", "nz") else [1]
        mode = 3 if arm.removeprefix("cold_") in ("norm", "silu", "soak3", "reference3") else 0
        if arm in ("cold_native_tp2","lazy_q32","w1_q32_suite","w1_tp2_suite","m3_rss10","w2_q32_suite"):
            mode=3
        if os.getenv("VAHS_CAPTURE_SIZES"):
            self.sizes=list(map(int,os.environ["VAHS_CAPTURE_SIZES"].split(",")))
            require(self.sizes==sorted(set(self.sizes)) and min(self.sizes)>0,"invalid capture sizes")
        comp = dict(
            mode=mode, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=self.sizes.copy()
        )
        kw = dict(
            model=model,
            tensor_parallel_size=self.tp,
            dtype="bfloat16",
            enable_prefix_caching=False,
            enforce_eager=False,
            async_scheduling=False,
            max_model_len=1024,
            max_num_seqs=16 if model == W8 else max(self.sizes),
            max_num_batched_tokens=2048 if model == W8 else 1024,
            seed=42,
            gpu_memory_utilization=0.85 if self.tp == 1 and model == BF16 else 0.90,
            language_model_only=True,
            compilation_config=comp,
        )
        if not mode:
            comp["custom_ops"] = ["all"]
        if model == W8:
            kw.update(
                quantization="ascend",
                additional_config=dict(
                    ascend_compilation_config=dict(enable_npugraph_ex=True, fuse_norm_quant=True)
                ),
            )
        if arm in ("runtime", "restart", "nz"):
            kw.update(
                enable_sleep_mode=True,
                additional_config={"weight_nz_mode": 2 if arm == "nz" else 0},
            )
        self.topology=dict(model=model,tp=self.tp,sizes=self.sizes,mode=mode)
        self.trace = Path.cwd() / ("profiles_" + self.arm)
        if arm in ("vanilla", "lazy","lazy_q27","lazy_q32", "norm", "native","w1_q32_suite","w1_tp2_suite"):
            kw["profiler_config"] = dict(
                profiler="torch", torch_profiler_dir=str(self.trace), torch_profiler_with_stack=False
            )
        self.kw=kw
        if self.arm.startswith("stock"):
            return
        from vllm import LLM
        if arm == "vanilla":
            kw["worker_extension_cls"] = probes.__name__ + ".ProfileOnly"
        else:
            kw["worker_extension_cls"] = probes.__name__ + (
                ".Cold" if arm.startswith("cold_") else ".Measured"
            )
        self.llm = LLM(**kw)

    def reference(self,name):
        row=read(name)
        require(row["ok"] and row["topology"]==self.topology and
                row["process"]!=process_id(), "cold process or topology mismatch")
        return row

    def rpc(self, op, value=None):
        rows = self.llm.collective_rpc("vahs_measure", args=(op, value), timeout=180)
        require(len(rows) == self.tp, "partial diagnostic RPC")
        return rows

    def outputs(self, n=4, batch=1, top=None):
        from vllm import SamplingParams

        prompts = canary_prompts(batch)
        params = SamplingParams(
            temperature=0, max_tokens=n, ignore_eos=True, detokenize=False, logprobs=top
        )
        rows = [x.outputs[0] for x in self.llm.generate(prompts, params, use_tqdm=False)]
        require(
            len(rows) == batch
            and all(len(x.token_ids) == n and x.finish_reason == "length" for x in rows),
            "short generation",
        )
        return rows

    def tokens(self, request):
        if "logprobs" in request:
            request = dict(request)
            return self.outputs(top=request.pop("logprobs"), **request)
        return [list(x.token_ids) for x in self.outputs(**request)]

    def canaries(self):
        from vllm_ascend_hotswap.adapters.numeric import ranked

        probes = [
            dict(id=f"bs{n}", request=dict(batch=n), expected=self.tokens(dict(batch=n)))
            for n in self.sizes
        ]
        outputs = self.outputs(16, 16, 20)
        probes.append(
            dict(
                id="top20",
                request=dict(n=16, batch=16),
                expected=[list(o.token_ids) for o in outputs],
                expected_top20=ranked(outputs),
            )
        )
        return probes

    def logits(self, name):
        self.rpc("logits_begin")
        try:
            self.tokens({})
        finally:
            self.rpc("logits_end", name + ".bin")
        return name + ".bin"

    def qt(self):
        return [
            [
                {str(k): v.logprob for k, v in sorted(row.items(), key=lambda x: x[1].rank)[:20]}
                for row in item.logprobs
            ]
            for item in self.outputs(16, 16, 20)
        ]

    def cold_qt(self):
        reference,=[p["expected_top20"] for p in self.base if p["id"]=="top20"]
        qt=[[{str(k):v for k,v in row} for row in prompt] for prompt in reference]
        metrics.qt01(qt,self.qt())
        return qt

    def tpot(self):
        times = {}
        for n in (1, 65):
            start = time.perf_counter()
            self.tokens(dict(n=n))
            times[n] = time.perf_counter() - start
        require(times[65] > times[1], "invalid TPOT")
        return 1000 * (times[65] - times[1]) / 64

    def profile(self):
        # Subtract an identical prefill; report device launches per decode replay.
        traces = []
        for n in (1, 17):
            prior = probes.trace_files(self.trace)
            self.llm.start_profile()
            try:
                self.tokens(dict(n=n))
            finally:
                self.llm.stop_profile()
                if self.arm == "vanilla":
                    rows = self.llm.collective_rpc("vahs_detach_profiler", timeout=180)
                else:
                    rows = self.rpc("profile_detach")
                require(len(rows) == self.tp and all(rows), "profiler detach failed")
            traces.append(
                probes.kernels(
                    [p for p, t in probes.trace_files(self.trace).items() if prior.get(p) != t]
                )
            )
        dk = (traces[1]["count"] - traces[0]["count"]) / 16
        per_rank = probes.decode_kernels(*(r.pop("sequences") for r in traces))
        require(
            len(per_rank) == self.tp and dk > 0 and all(seq == per_rank[0] for seq in per_rank),
            "incomplete or asymmetric decode trace",
        )
        return dict(kernels=per_rank[0][0], steps=per_rank, aggregate_delta=dk, traces=traces)

    def steady(self):
        tokens = self.tokens(dict(n=256))[0]
        timing = [self.tpot() for _ in range(5)]
        result=dict(tokens=tokens,tpot_ms=timing,hbm_mb=metrics.hbm(),**self.profile())
        if self.arm=="lazy" and self.topology["model"]==W8:
            result["qt"]=self.qt()
        return result

    def check_cleanliness(self, stage=None):
        raw = self.link.check_cleanliness()
        require(
            len(raw) == self.tp and all(x.get("clean", x.get("all_restored")) is True for x in raw),
            "negative check_cleanliness acknowledgement",
        )
        return dict(adapter=raw, identities=self.rpc("clean", stage))

    async def switch(self, change=None, expected=None, restore=None, *, hw11=False):
        args = dict(probes=expected or self.base, restore_probes=restore or self.base)
        started = time.perf_counter_ns()
        receipt = await (self.tx.apply(change, **args) if change else self.tx.rollback(**args))
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        require(
            receipt.verdict in (Verdict.HOT_VERIFIED, Verdict.RECOMPILED_VERIFIED)
            and receipt.witness.ok
            and len(receipt.witness.ranks) == self.tp
            and not self.tx.pending,
            f"unverified switch {receipt.reasons}",
        )
        require(change or self.tx.head == "Base", "wrong rollback head")
        wire = to_wire(receipt)
        timing = dict(elapsed_ms=elapsed_ms, switch_ms=receipt.phase_timings.switch_ms)
        if not change and (
            self.arm in ("silu", "norm", "soak3") or receipt.verdict == Verdict.RECOMPILED_VERIFIED
        ):
            timing = metrics.rollback_metrics(wire, elapsed_ms, args["probes"])
            if not hw11:
                atomic(f"rollbacks/{receipt.tx_id}.json", dict(receipt=wire, **timing))
                require(timing["rollback_correctness_ok"], f"rollback correctness failed {timing}")
        clean = self.check_cleanliness(self.arm if (change and self.arm != "lazy") else None)
        return dict(
            receipt=wire,
            **timing,
            cleanliness=clean,
            capture_profile_ms=wire["capture_profile_ms"],
        )

    async def negative(self, change, reason):
        try:
            result = await self.tx.apply(change, probes=self.base, restore_probes=self.base)
        except ConsistencyError as e:
            error = str(e)
        else:
            require(result.verdict == Verdict.REJECTED, "unexpected commit")
            error = str(result.reasons)
        require(reason in error and self.tx.head == "Base" and not self.tx.pending, error)
        return dict(error=error, cleanliness=self.check_cleanliness())

    async def lazy(self):
        vanilla = self.reference("stock0")
        repeat=self.reference("stock1")
        vanilla["aa_noise"]=metrics.aa_noise(vanilla,repeat)
        metrics.compare(vanilla,repeat)
        h0 = self.steady()
        result = dict(H0=h0, phase0=metrics.compare(vanilla, h0))
        result["phase0"]["hbm_delta_mb"] = h0["hbm_mb"] - vanilla["hbm_mb"]
        require(result["phase0"]["hbm_delta_mb"] == 0, "extra lazy HBM")
        for clean in (False, True):
            result["planB" if clean else "planA"] = dict(samples=[])
        for repeat in range(5):
            for clean in (False, True) if repeat % 2 == 0 else (True, False):
                plan = result["planB" if clean else "planA"]
                apply = await self.switch(
                    intent(slots={"attention@1": MARKER}, recapture_clean_graph=clean)
                    if self.topology["mode"]==0 else lazy_norm(clean)
                )
                require(apply["receipt"]["witness"]["clean_graph_verified"] == clean, "wrong graph plan")
                active = self.steady()
                rb = await self.switch()
                restored = self.steady()
                plan["samples"].append(
                    dict(repeat=repeat, apply=apply, H1=active, rollback=rb, H2=restored)
                )
                atomic("plan_ab_samples.json", result)
        for name in ("planA", "planB"):
            plan = result[name]
            samples = plan["samples"]
            for phase in ("H1", "H2"):
                for sample in samples:
                    metrics.compare(vanilla,sample[phase],name=="planA" and phase=="H1")
                data = dict(samples[0][phase], tpot_ms=[median(x[phase]["tpot_ms"]) for x in samples])
                plan[phase] = dict(
                    **metrics.compare(vanilla, data, name == "planA" and phase == "H1"),
                    kernels=data["kernels"],
                    median_tpot_ms=median(data["tpot_ms"]),
                )
            for op in ("apply", "rollback"):
                plan[op + "_ms"] = median(
                    x[op]["receipt"]["phase_timings"]["pause_to_resume_ms"] for x in samples
                )
        return result

    async def compiled(self):
        norm = self.arm in ("norm","w1_q32_suite")
        cold = self.reference("cold_norm" if norm else "cold_silu")
        result = {}
        if norm:
            result.update(X1c=self.rpc("x1c"), unfused=self.rpc("norm"))
            qt = self.cold_qt()
            atomic("qt_base.json", qt)
            result["before"] = dict(self.steady(),aa_noise=self.noise)
        change = intent(modules=(probes.source(norm)[2],))
        if norm:
            result["X1a"] = await self.negative(
                replace(change, requested_recapture=False), "recapture=False violates graph floor"
            )
        active = await self.switch(change, cold["canaries"])
        result["apply"] = active
        receipt = active["receipt"]
        require(receipt["verdict"] == "RECOMPILED_VERIFIED", "X01 bypass")
        for row in receipt["witness"]["ranks"]:
            cw = row["compiler_witness"]
            require(
                cw["aot_artifacts_loaded_delta"] == cw["dynamo_graph_breaks_delta"] == 0
                and cw["backend_compilations_delta"] > 0,
                "stale compile",
            )
            if norm:
                metrics.w8_fusions(cw["fx_fusion_pass_matches"])
        live = self.logits(self.arm + "_active")
        result.update(
            diff_vs_cold=metrics.difference(live, cold["logits"]),
            diff_vs_base=metrics.difference(live, self.original),
            aot_loaded=sum(
                r["compiler_witness"]["aot_artifacts_loaded_delta"] for r in receipt["witness"]["ranks"]
            ),
            breaks=sum(
                r["compiler_witness"]["dynamo_graph_breaks_delta"] for r in receipt["witness"]["ranks"]
            ),
        )
        if norm:
            result["active"] = self.steady()
        result["rollback"] = await self.switch(restore=cold["canaries"])
        result["rollback_diff"] = metrics.difference(self.logits(self.arm + "_rollback"), self.original)
        require(
            result["diff_vs_cold"] == result["rollback_diff"] == 0 and result["diff_vs_base"] > 0,
            "X01 logit mismatch",
        )
        if norm:
            restored = self.qt()
            atomic("qt_restored.json", restored)
            result["QT01"] = metrics.qt01(qt, restored)
            result["after"] = self.steady()
            result["rollback_delta"] = metrics.compare(result["before"], result["after"])
            metrics.fusion_trace(result["active"])
            dk = result["active"]["kernels"] - result["before"]["kernels"]
            ratio = median(result["active"]["tpot_ms"]) / median(result["before"]["tpot_ms"])
            metrics.check_w8_tax(dk, ratio, result["rollback_delta"]["aa_noise"])
            result.update(dk=dk, tpot_ratio=ratio)
        clean = await self.switch(replace(change, recapture_clean_graph=True), cold["canaries"])
        proof = clean["receipt"]["witness"]
        require(
            proof["clean_graph_verified"]
            and proof["plan_b_ir_equivalent"]
            and all(r["markerless"] for r in proof["ranks"]),
            "compiled Plan B was not verified",
        )
        result["planB"] = dict(apply=clean)
        if norm:
            serving = self.steady()
            require(
                serving["tokens"] == result["active"]["tokens"]
                and serving["kernels"] == result["before"]["kernels"]
                and metrics.tpot_ok(
                    median(serving["tpot_ms"]) / median(result["before"]["tpot_ms"]),
                    result["rollback_delta"]["aa_noise"],
                ),
                "compiled clean graph tax or output drift",
            )
            result["planB"]["serving"] = serving
        result["planB"]["rollback"] = await self.switch(restore=cold["canaries"])
        require(
            metrics.difference(self.logits(self.arm + "_clean_rollback"), self.original) == 0,
            "Plan B rollback drift",
        )
        return result

    async def native(self):
        refs = {r["name"]: NativeArtifactRef(**r) for r in read("native/manifest")}
        cold = self.reference("cold_native")
        ref = refs["v1_exact"]
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
            local=Path(scratch)/ref.sha256/Path(ref.path).name
            local.parent.mkdir()
            shutil.copy2(ref.path,local)
            controls=negatives(NativeArtifactVerifier(), replace(ref,path=str(local)))
        out = dict(negatives=controls, base=self.profile())
        out["duplicate"] = await self.negative(intent(native_artifacts=(ref, ref)), "duplicate targets")
        for name in ("v1_exact", "v2_causal_scale","v3_retiled_exact"):
            scaled = name == "v2_causal_scale"
            expected = cold["canaries"] if scaled else self.base
            active = await self.switch(intent(native_artifacts=(refs[name],)), expected)
            witness = active["receipt"]["witness"]["ranks"][0]
            post = self.link.last["activate"][0].post_apply_witness
            hits = witness["bucket_markers"]["1"] - post.bucket_markers["1"]
            block0 = self.rpc("block0")
            measure = self.profile()
            tokens = self.tokens(self.base[0]["request"])
            live = self.logits(name)
            rb = await self.switch(restore=expected)
            diff = metrics.difference(live, self.original)
            parity = metrics.difference(live, cold["logits"] if scaled else self.original)
            restored = metrics.difference(self.logits(name + "_rb"), self.original)
            dk = measure["kernels"] - out["base"]["kernels"]
            require(
                hits >= 2
                and witness["graph_map"] != witness["base_graph_map"]
                and dk == 0
                and metrics.native_parity(
                    diff,
                    parity,
                    restored,
                    tokens,
                    self.base[0]["expected"],
                    out["v1_exact"]["diff_vs_base"] if scaled else None,
                ),
                "native parity, capture or witness failed",
            )
            out[name] = dict(
                note=NativeArtifactVerifier().verify_static(refs[name]).note,
                artifact_sha256=refs[name].sha256,
                artifact_abi_tag=refs[name].abi_tag,
                artifact_path=refs[name].path,
                apply=active,
                hits=hits,
                block0=block0,
                tokens_match_base=tokens == self.base[0]["expected"],
                dk=dk,
                profile=measure,
                diff_vs_base=diff,
                diff_vs_reference=parity,
                rollback=rb,
                rollback_diff=restored,
            )
        return out

    async def runtime(self):
        result = dict(layout=self.rpc("layout"), escaped={})
        boot = self.rpc("runtime")
        caps = (await self.tx.inspect())[0].capabilities
        result["apply"] = await self.switch(
            intent(launch_updates={"cuda_graph_bs": [1, 2]}),
            reduced_graph_probes(self.base, caps.descriptors),
        )
        got = self.rpc("runtime")
        require(got == [{"cuda_graph_bs": [1, 2]}], f"reconfig not visible: {got}")
        result["rollback"] = await self.switch()
        result["negative"] = await self.negative(
            intent(launch_updates={"cuda_graph_bs": [999]}), "boot envelope"
        )
        require(self.rpc("runtime") == boot, "config not restored")
        # Exercise each escape class on a live bound CustomOp after Base adoption.
        change = intent(modules=(probes.source(False)[2],))
        for trap, detail in (
            ("module", "module alias"),
            ("heap", "list"),
            ("frozen", "unaccounted frozen"),
        ):
            self.rpc("escape", trap)
            try:
                rejected = await self.negative(change, detail)
                require(
                    all(x.needs_cold_restart for x in self.link.last["prepare"]), "missing L4 escalation"
                )
                result["escaped"][trap] = rejected
            finally:
                self.rpc("escape", None)
        before = self.link.memory()[0]
        self.link.sleep(level=1)
        try:
            result["hbm_drop_mb"] = before["device_mb"] - self.link.memory()[0]["device_mb"]
        finally:
            self.link.wake_up()
        result["wake_diff"] = metrics.difference(self.logits("wake"), self.original)
        require(result["hbm_drop_mb"] > 1000 and result["wake_diff"] == 0, "sleep/wake failure")
        atomic("restart_canaries.json", self.base)
        resume = self.link.resume
        result["old_incarnations"] = [to_wire(r.incarnation) for r in await self.tx.inspect()]

        async def lost(env):
            await resume(env)
            self.link.paused=True
            raise TimeoutError("injected lost resume acknowledgement")

        self.link.resume = lost
        try:
            await self.tx.apply(
                intent(slots={"attention@1": MARKER}), probes=self.base, restore_probes=self.base
            )
        except RecoveryRequired:
            require(self.tx.head!="Base" and self.tx.pending and self.link.paused, "failure did not fence")
            result.update(durable_head=self.tx.head,epoch=self.tx.epoch,fenced=0)
            for _ in range(10):
                try:
                    self.link.infer({})
                except RecoveryRequired:
                    result["fenced"]+=1
            require(result["fenced"]==10,"admission leak")
            try:
                await self.tx.inspect()
            except RecoveryRequired:
                result["fence"] = "RECOVERY_REQUIRED"
        require("fence" in result, "inspection admitted after failure")
        return result

    def _check_soak_base(self):
        ranks = [r for r, _, _ in self.link.snapshots()]
        require(
            len(ranks) == self.tp and all(
                r.version == "Base" and r.bank_states == {"Base": "active"} and r.markerless
                for r in ranks
            ),
            "rollback retained a candidate or marker",
        )

    async def _warm_soak(self, change, cold):
        # Exercise first attachment and eviction before sampling steady-state Base.
        atomic("soak_cold.json", cold)
        apply = await self.switch(change, self.base)
        rollback = await self.switch(restore=self.base)
        self._check_soak_base()
        delta = metrics.difference(self.logits("soak_warmup"), self.original)
        require(delta == 0, "warm-up rollback drift")
        self.rpc("trim")
        warm = self.link.memory()
        atomic("soak_warmup.json", dict(apply=apply, rollback=rollback, devices=warm, rollback_diff=delta))
        require(len(cold) == len(warm) == self.tp, "missing warm-up rank")
        for before, after in zip(cold, warm):
            require(
                all(before[k] == after[k] for k in ("pid", "device", "fd_count", "reserved_mb"))
                and (after["allocated_mb"] - before["allocated_mb"]) * 2**20 in (0, 512),
                "unexpected warm-up allocator drift",
            )
        return warm

    async def soak(self):
        change = intent(slots={"attention@1": MARKER}, target_buckets=(1, 2))
        rows = []
        self.rpc("trim")
        baseline = self.link.memory()
        compiled = self.arm == "soak3"
        if not compiled:
            baseline = await self._warm_soak(change, baseline)
        atomic("soak_base.json", baseline)
        for i in range(10 if compiled else 15):
            if compiled:
                module = probes.source(False)[2]
                module = replace(
                    module, new_source=module.new_source.replace(" * 0.99)", f" * {0.99 - i * 0.001})")
                )
                change = intent(modules=(module,))
            expected = self.reference(f"cold_silu_{i}")["canaries"] if compiled else self.base
            apply = await self.switch(change, expected)
            rb = await self.switch(restore=expected)
            if not compiled:
                self._check_soak_base()
            atomic(f"cycle_{i + 1}.json", dict(apply=apply, rollback=rb))
            delta = metrics.difference(self.logits("rollback"), self.original)
            require(delta == 0, "rollback drift")
            tpot = median(self.tpot() for _ in range(5))
            pids = self.rpc("trim")
            ack = self.llm.llm_engine.engine_core.call_utility("orsi_reclaim_host_memory")
            require(ack["ok"] is True, "EngineCore reclaim failed")
            core = metrics.engine_pid(pids, ack, os.getpid())
            anatomy = self.link.rss_anatomy()
            reclaim_memory()
            devices = self.link.memory()
            for dev, base in zip(devices, baseline):
                for key in ("allocated_mb", "reserved_mb", "fd_count"):
                    dev[key + "_delta"] = dev[key] - base[key]
            processes = dict(driver=metrics.proc(os.getpid()), engine_core=metrics.proc(core))
            for j, (pid, _) in enumerate(pids):
                require(devices[j]["pid"] == pid, "worker PID changed")
                processes[f"worker{j}"] = dict(metrics.proc(pid), anatomy=anatomy[j])
            rows.append(
                dict(cycle=i + 1, aa_noise=self.noise, processes=processes, devices=devices, tpot_ms=tpot, rollback_diff=delta)
            )
            if compiled:
                rows[-1]["candidate"] = apply["receipt"]["version"]
            atomic("rss10.json" if compiled else "rss15.json", rows)
        if compiled:
            return dict(rounds=rows, convergence=metrics.compiled_convergence(rows))
        before = [x.graph_map for x, _, _ in self.link.snapshots()]
        self.link.inject_once("activate", 1)
        fault = await self.negative(change, "injected activate")
        after = [x for x, _, _ in self.link.snapshots()]
        require(
            before == [x.graph_map for x in after]
            and all(x.version == "Base" and x.active_bank_count == 1 for x in after)
            and metrics.difference(self.logits("abort"), self.original) == 0,
            "partial activation",
        )
        return dict(
            fault=fault,
            partial_activation=False,
            baseline=baseline,
            rounds=rows,
            convergence=metrics.convergence(rows),
        )

    async def run(self):
        if self.arm == "vanilla":
            self.canaries()
            return dict(N0=self.steady())
        if self.arm.startswith(("reference","base_reference","aa_reference")):
            return dict(canaries=self.canaries(),logits=self.logits(self.arm),topology=self.topology,
                        process=process_id(),tpot_ms=[self.tpot() for _ in range(5)])
        if self.arm.startswith("cold_"):
            return dict(canaries=self.canaries(), logits=self.logits(self.arm),topology=self.topology,process=process_id())
        self.rpc("before", self.arm)
        self.link = VllmAscendHotSwapAdapter(self.llm, range(self.tp), generate=self.tokens,max_banks=3 if self.arm=="w1_tp2_suite" else 2)
        self.link.install(baseline_mode="adopt_stock", incarnation_epoch=int(self.arm == "restart"))
        db = "vahs.sqlite" if self.arm in ("runtime", "restart") else self.arm + ".sqlite"
        self.tx = HotSwapTransactionController(self.link, db, timeout=300, max_events_rows=32)
        try:
            if self.arm == "restart":
                old=read("runtime")
                base=read("restart_canaries")
                await self.tx.confirm_restart(probes=base,reset_to_base=True)
                rows=await self.tx.inspect()
                require(self.tx.epoch==old["epoch"]+1 and all(r.incarnation.worker_uuid!=o["worker_uuid"] and r.incarnation.pid!=o["pid"] for r,o in zip(rows,old["old_incarnations"],strict=True)), "stale restart identity")
                for _ in range(10):
                    require(self.link.infer(base[0]["request"])==base[0]["expected"],"restart drift")
                require(not self.tx.pending and self.tx.head == "Base", "restart fenced")
                return dict(confirmed=True, cleanliness=self.check_cleanliness())
            await self.tx.inspect()
            phase0 = self.check_cleanliness("lazy")
            if self.arm == "nz":
                checks = self.link._collect("vahs_sleep_preflight", 1)
                require(
                    all(x["server_untouched"] and "WEIGHT_NZ_MODE_0" in x["error"] for x in checks),
                    "unsafe NZ sleep accepted",
                )
                return dict(rejections=checks)
            name = (
                "reference3"
                if self.arm in ("norm", "silu", "soak3")
                else "reference_runtime"
                if self.arm == "runtime"
                else "reference0"
            )
            primary=self.reference("base_reference" if os.getenv("VAHS_TARGET_ARM") else name)
            self.base=primary["canaries"]
            self.original=primary["logits"]
            if self.arm in ("norm","w1_q32_suite","soak","soak3"):
                repeat=self.reference("aa_reference")
                self.noise=metrics.aa_noise(primary,repeat)
                require(primary["canaries"]==repeat["canaries"] and
                        metrics.difference(primary["logits"],repeat["logits"])==0,"A/A numerical drift")
            if self.arm != "lazy":
                require(metrics.difference(self.logits(self.arm+"_base"),self.original)==0,"cold Base drift")
            if self.arm in ("w1_q32_suite","w1_tp2_suite","m3_rss10","w2_q32_suite"):
                from . import suites
                return await getattr(suites,self.arm)(self)
            handler = {
                "norm": self.compiled,
                "silu": self.compiled,
                "native": self.native,
                "runtime": self.runtime,
                "lazy": self.lazy,
                "soak": self.soak,
                "soak3": self.soak,
            }[self.arm]
            return dict(lazy_cleanliness=phase0, **await handler())
        finally:
            self.tx.close()


def process_id():
    # Container PID namespaces can both assign pid 1.
    return [os.readlink("/proc/self/ns/pid"),os.getpid()]


def roles(arm):
    if arm.startswith("cold_") or arm in ("bench","w2_redrsi_plugin","online","restart","nz"):
        return [arm]
    prefix=["base_reference"]
    if arm in ("norm","w1_q32_suite","soak","soak3"):
        prefix.append("aa_reference")
    if arm.startswith("lazy"):
        prefix.extend(("stock0","stock1"))
    return [*prefix,arm,*(["restart"] if arm=="runtime" and os.getenv("VAHS_CAMPAIGN_ARM") else [])]


def sequence(track,target):
    for role in roles(target):
        env=dict(os.environ,VAHS_TARGET_ARM=target,VAHS_ARM=role)
        for key in ("VLLM_CACHE_ROOT","TORCHINDUCTOR_CACHE_DIR","ASCEND_CACHE_PATH","TRITON_CACHE_DIR"):
            env[key]=str(Path(env[key])/target/role)
            Path(env[key]).mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,"-m",__spec__.name,track,role],env=env,check=True)


def stock(session):
    from .stock import ascend_paths

    env={k:v for k,v in os.environ.items() if not k.startswith(("VAHS_","OPEN_RSI","PYTHONPATH"))}
    env.pop("VLLM_PLUGINS", None)
    env["ASCEND_STOCK_PYTHONPATH"] = os.pathsep.join(ascend_paths(os.environ.get("PYTHONPATH", "")))
    cmd=[sys.executable,"-I",str(Path(__file__).with_name("stock.py"))]
    traces=[]
    with subprocess.Popen(cmd,env=env,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            child.stdin.write(json.dumps([session.kw,canary_prompts(16)])+"\n")
            child.stdin.flush()
            prior={}
            for line in child.stdout:
                if not line.startswith("STOCK_RESULT "):
                    print(line,end="")
                    continue
                row=json.loads(line.split(" ",1)[1])
                if "pid" in row:
                    require(row["pid"]==child.pid,"stock identity")
                    result=dict(row,process=[os.readlink("/proc/self/ns/pid"),child.pid],
                                topology=session.topology,hbm_mb=metrics.hbm())
                elif "qt" in row:
                    result["qt"]=row["qt"]
                else:
                    current=probes.trace_files(session.trace)
                    traces.append(probes.kernels([p for p,t in current.items() if prior.get(p)!=t]))
                    prior=current
                child.stdin.write("continue\n")
                child.stdin.flush()
            require(child.wait()==0 and len(traces)==2,"stock process failed")
        finally:
            if child.poll() is None:
                child.kill()
    steps=probes.decode_kernels(*(t.pop("sequences") for t in traces))
    require(len(steps)==session.tp and all(r==steps[0] for r in steps),"stock rank traces")
    require(session.topology["model"]!=W8 or "qt" in result,"missing W8 stock Top-20")
    return dict(result,kernels=steps[0][0],steps=steps,traces=traces)


def main(track, arm=None,target=None):
    _, model, arms, _ = TRACKS[track]
    if arm=="sequence":
        return sequence(track,target)
    if arm is None:
        if track.startswith("t3"):
            subprocess.run(["bash", str(ROOT / "va_ascendc_hotswap/build.sh"), "native"], check=True)
        for name in arms:
            if name in ("lazy","norm","soak","soak3"):
                sequence(track,name)
                continue
            env = dict(os.environ, VAHS_ARM=name)
            for key in (
                "VLLM_CACHE_ROOT",
                "TORCHINDUCTOR_CACHE_DIR",
                "ASCEND_CACHE_PATH",
                "TRITON_CACHE_DIR",
            ):
                env[key] += "/" + name
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "tools.v2_950dt_verify.live", track, name], env=env, check=True
            )
        return
    if arm=="w2_redrsi_plugin" or (arm=="restart" and os.getenv("VAHS_CAMPAIGN_ARM")):
        from .online import plugin_suite
        result=plugin_suite(model,arm=="w2_redrsi_plugin")
    elif arm.startswith("stock"):
        result=stock(Session(track,arm))
    elif arm == "bench":
        result = metrics.bench(model)
    elif arm == "online":
        from .online import online

        result = online(model)
    else:
        result = asyncio.run(Session(track, arm).run())
    atomic(arm + ".json", dict(ok=True,model_id=model, **result))


if __name__ == "__main__":
    main(*sys.argv[1:])
