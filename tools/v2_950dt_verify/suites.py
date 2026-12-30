"""Amortized, live-only Wave 1 and Wave 2 runs. Persist raw receipts before thresholds."""
import asyncio
from dataclasses import replace
import os
import time

from vllm_ascend_hotswap import ConsistencyError, NativeArtifactRef, Verdict
from vllm_ascend_hotswap.core.graph_bank import reclaim_memory
from vllm_ascend_hotswap.core.types import to_wire
from . import probes, metrics
from .common import atomic, require
from .live import intent,read


def equivalent(index=0,norm=False):
    patch=probes.source(norm)[2]
    # Actual math in FX, exactly representable in BF16. Vary the constant and the code digest.
    scale=2**(index%10+1)
    expr=f"((x * {scale}.0) / {scale}.0)"
    if norm:
        import re

        name = "AscendRMSNorm" if norm is True else norm
        key = probes.NORM_OPS[name]
        # Preserve the norm producer/consumer edges. Change only its input expression.
        src, count = re.subn(r"(" + re.escape(key) + r"\(\s*)x,", lambda m: m[1] + expr + ",", patch.original_source)
        require(count == 1, "unexpected unfused norm input")
    else:
        key="torch_npu.npu_swiglu(x)"
        src=patch.original_source.replace(key,f"torch_npu.npu_swiglu({expr})")
    require(key in patch.original_source,"operator shape unsupported")
    return replace(patch,new_source=src)


async def pair(s,change,expected=None,warm=False,*,hw11=False):
    if warm:
        receipt=await s.tx.prewarm(change)
        require(receipt.verdict==Verdict.PREWARMED,"prewarm failed")
    a=await s.switch(change,expected)
    rb=await s.switch(restore=expected,hw11=hw11)
    if warm:
        require(receipt.staged_version==a["receipt"]["version"] and
                all(r["compiler_witness"]["compiler_source"]=="snapshot_restore" for r in a["receipt"]["witness"]["ranks"]),"prewarm miss")
    return dict(apply=a,rollback=rb)


async def bank(s,norm=False):
    rows=[]
    for i in range(5):
        for j in range(2):
            row=await pair(s,intent(modules=(equivalent(2*i+j,norm),)),warm=j==0,hw11=True)
            rows.append(row)
            atomic("HW-11/receipts.json",rows)
    rollbacks = [row["rollback"] for row in rows]
    scores = [metrics.rollback_metrics(r["receipt"], r["elapsed_ms"], s.base) for r in rollbacks]
    atomic("HW-11/scores.json",scores)
    require(len(scores)==10 and all(r["hw11_ok"] for r in scores), f"HW-11 rollback failed {scores}")
    return dict(
        rollback_ms=[r["elapsed_ms"] for r in scores],
        rollback_switch_ms=[r["switch_ms"] for r in scores],
        rollbacks=scores,
    )


def cache_negatives(s):
    results={}
    for case in ("stale_callable","boot_directory","load_attempt","replacement"):
        results[case]=s.rpc("cache_negatives",case)
        require(to_wire(s.canaries())==s.base and metrics.difference(s.logits("restored_"+case),s.original)==0,
                "contaminated Base")
        atomic("HW-13/contamination.json",results)
    return results


async def fused_case(s):
    module=probes.fused_norm()
    qt=s.cold_qt()
    active=await s.switch(intent(modules=(module,)))
    for r in active["receipt"]["witness"]["ranks"]:
        metrics.w8_fusions(r["compiler_witness"]["fx_fusion_pass_matches"])
        require(r["symbol_bucket_markers"] and all(cells and all(v>0 for v in cells.values())
                for cells in r["symbol_bucket_markers"].values()),"fused branch not executed")
    profile=s.profile()
    metrics.fusion_trace(profile)
    parity=metrics.qt01(qt,s.qt())
    restored=await s.switch()
    try:
        trial=await s.tx.stage(intent(modules=(probes.fused_norm(True),)),probes=s.base,restore_probes=s.base)
    except ConsistencyError as exc:
        require("edge changed" in str(exc) and s.tx.head=="Base" and not s.tx.pending,str(exc))
        broken=dict(error=str(exc))
    else:
        if isinstance(trial,dict) and trial.get("state")=="VERIFIED_TRIAL":
            await s.tx.abort(trial["tx_id"])
        raise RuntimeError("broken fusion did not fail W8A8 preflight")
    return dict(module=to_wire(module),apply=active,profile=profile,QT01=parity,rollback=restored,negative=broken)


async def w1_q32_suite(s):
    cold=s.reference("cold_norm")["canaries"]
    change=intent(modules=(probes.source(True)[2],))
    boot=s.rpc("cache","norm")
    first=await s.compiled()
    atomic("HW-09/norm.json",first)
    atomic("HW-09/fused.json",await fused_case(s))
    for i in range(4):
        row=await pair(s,replace(change,recapture_clean_graph=True),cold)
        require(row["apply"]["receipt"]["witness"]["clean_graph_verified"],"Plan B")
        atomic(f"HW-08/clean-{i}.json",row)
    for i in range(2):
        atomic(f"HW-03/compiled-{i}.json",await pair(s,change,cold))
    module=change.modules[0]
    noop=replace(module,new_source=module.original_source.replace("self.variance_epsilon","(self.variance_epsilon if True else 99.0)"))
    negatives=[]
    for m,reason in ((noop,"invalid recompile"),(module,"parity")):
        negatives.append(await s.negative(intent(modules=(m,),recapture_clean_graph=True),reason))
    atomic("HW-08/negatives.json",negatives)
    cache_negatives(s)
    cache=[]
    for i in range(5):
        active=await s.switch(change,cold)
        cache.append(s.rpc("cache","norm")[0])
        require(all(r["compiler_witness"]["boot_aot_loaded_delta"]==0 for r in active["receipt"]["witness"]["ranks"]),"boot reload")
        await s.switch(restore=cold)
        require(s.rpc("cache","norm")[0]["allow"]==boot[0]["allow"],"AOT policy drift")
    atomic("HW-13/cache.json",cache)
    require(len({r["last"]["cache_key"] for r in cache})==1 and boot[0]["boot_aot"],"missing populated AOT or unstable key")
    return dict(**await bank(s,True),cache=cache)


def patterns(norm_name="AscendRMSNorm"):
    silu=equivalent()
    norm=equivalent(norm=norm_name)
    call="torch_npu.npu_swiglu(x)"
    helper="def _vahs_helper(x):\n    return x * 1.0\n"
    def caller(prefix):
        return replace(silu,new_source=prefix+silu.original_source.replace(call,"torch_npu.npu_swiglu(_vahs_helper(x))"))
    triton="""import triton
import triton.language as tl
@triton.jit
def _vahs_copy(X, Y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y+i, tl.load(X+i, mask=i<n, other=0), mask=i<n)
"""
    # Insert a real k[grid] in the launcher, avoiding a third target.
    import re
    def launch(m):
        pad=m[1]
        return f"{pad}y = torch.empty_like(x)\n{pad}_vahs_copy[((x.numel()+255)//256,)](x,y,x.numel(),BLOCK=256)\n{pad}{m[2]}torch_npu.npu_swiglu(y)"
    source,count=re.subn(r"(?m)^([ \t]+)(return |out = )torch_npu\.npu_swiglu\(x\)",launch,silu.original_source)
    require(count==1,"unexpected SwiGLU launcher")
    return dict(independent=(silu,norm),same=(caller(helper),),
        cross=(caller(f"from {norm.module_name} import _vahs_helper\n"),replace(norm,new_source=norm.original_source+"\n"+helper)),
        triton=(replace(silu,new_source=triton+source),))


async def w1_tp2_suite(s):
    require(s.sizes==[1,2,4],"TP2 descriptor set")
    boot=s.rpc("cache","silu")
    cache_negatives(s)
    cache=[]
    for _ in range(5):
        result=await pair(s,intent(modules=(equivalent(),)))
        ranks=result["apply"]["receipt"]["witness"]["ranks"]
        require(all(r["compiler_witness"]["boot_aot_loaded_delta"]==0 for r in ranks),"TP2 boot reload")
        cache.append(s.rpc("cache","silu"))
        require(all(r["allow"]==b["allow"] and r["key"]==b["key"] for r,b in zip(cache[-1],boot,strict=True)),
                "TP2 AOT policy drift")
        atomic("HW-13/cache.json",cache)
    targets = s.rpc("norm_target")
    require(len(targets) == 2 and targets[0] == targets[1], "TP2 norm target disagreement")
    atomic("HW-06/norm-targets.json", targets)
    for name,modules in patterns(targets[0]["name"]).items():
        for i in range(5):
            row=await pair(s,intent(modules=modules))
            ranks=row["apply"]["receipt"]["witness"]["ranks"]
            matrices = [r["symbol_bucket_markers"] for r in ranks]
            require(
                len(ranks) == 2 and {r["rank"] for r in ranks} == {0, 1}
                and matrices[0].keys() == matrices[1].keys() and len(matrices[0]) == 2
                and all(
                    len(cells) == 3 and all(count > 0 for count in cells.values())
                    for matrix in matrices for cells in matrix.values()
                ),
                "missing 12-cell matrix",
            )
            atomic(f"HW-06/{name}-{i}.json",row)
    caps=(await s.tx.inspect())[0].capabilities
    negative=[dict(s.base[2],id=f"excluded-{i}",excluded_descriptor=key)
              for key,desc in caps.descriptors.items() if desc[1]==4 for i in range(3)]
    require(len(negative)==3,"excluded descriptor")
    for i in range(5):
        update={"cuda_graph_bs":[1,2]}
        change=intent(modules=(equivalent(i),),launch_updates=update)
        a=await s.switch(change,[*s.base[:2],*negative,s.base[-1]])
        require(s.rpc("runtime")==[update]*2,"rank readback mismatch")
        atomic(f"HW-07/compound-{i}.json",dict(apply=a,rollback=await s.switch()))
    refs={r["name"]:NativeArtifactRef(**r) for r in read("native/manifest")}
    native_ref=s.reference("cold_native_tp2")
    cold=native_ref["canaries"]
    for label in ("v1_exact","v2_causal_scale","v3_retiled_exact"):
        expected=cold if label=="v2_causal_scale" else s.base
        if label=="v2_causal_scale":
            require({p["request"]["batch"] for p in expected}>={1,2,4},"cold native missing TP2 batch sizes")
        a=await s.switch(intent(native_artifacts=(refs[label],)),expected)
        oracle=native_ref["logits"] if label=="v2_causal_scale" else s.original
        diff=metrics.difference(s.logits(label),oracle)
        require(diff==0,"TP2 native cold logit drift")
        atomic(f"HW-10/{label}.json",dict(apply=a,block0=s.rpc("block0"),diff_vs_reference=diff,
               artifact_path=refs[label].path,artifact_sha256=refs[label].sha256,rollback=await s.switch(restore=expected)))
    chain=[]
    for key in ("v1_exact","v2_causal_scale",None,None):
        change=replace(intent(native_artifacts=(refs[key],)),base_version=s.tx.head) if key else None
        kw=dict(probes=cold if key=="v2_causal_scale" else s.base,restore_probes=cold if len(chain)==2 else s.base)
        receipt=await (s.tx.apply(change,**kw) if change else s.tx.rollback(**kw))
        require(receipt.is_verified,"native chain")
        chain.append(to_wire(receipt))
    require(s.tx.head=="Base" and chain[0]["version"]==chain[2]["version"],"wrong parent")
    atomic("HW-10/chain.json",chain)
    await shadow_matrix(s,False)
    return await bank(s)


async def m3_rss10(s):
    pids=s.rpc("trim")
    core=metrics.engine_pid(pids,s.llm.llm_engine.engine_core.call_utility("orsi_reclaim_host_memory"),os.getpid())
    def sample():
        devices=s.link.memory()
        anatomy=s.link.rss_anatomy()
        processes=dict(driver=metrics.proc(os.getpid()),engine_core=metrics.proc(core))
        for j,(pid,_) in enumerate(pids):
            require(devices[j]["pid"]==pid,"worker drift")
            processes[f"worker{j}"]=dict(metrics.proc(pid),anatomy=anatomy[j])
        return dict(processes=processes,devices=devices)
    rows=[]
    for i in range(13):
        if i==10:
            s.rpc("delayed_control")
        change=intent(modules=(equivalent(i),))
        if i>=10:
            warm=await s.tx.prewarm(intent(modules=(equivalent(i+4),)))
            require(warm.verdict==Verdict.PREWARMED,"delayed release control")
        points=[sample()]
        a=await s.switch(change)
        points.append(sample())
        rb=await s.switch()
        atomic(f"HW-12A/rollback-{i+1}.json", rb)
        require(rb["rollback_correctness_ok"], "HW-12A rollback correctness failed")
        points.append(sample())
        delta=metrics.difference(s.logits("reclaimed"),s.original)
        s.rpc("trim")
        require(s.llm.llm_engine.engine_core.call_utility("orsi_reclaim_host_memory")["ok"],"host reclaim")
        reclaim_memory()
        points.append(sample())
        rows.append(dict(**points[-1],candidate=a["receipt"]["version"],rollback_diff=delta,points=points))
        atomic(f"HW-12A/cycle-{i+1}.json",dict(row=rows[-1],apply=a,rollback=rb))
    return dict(convergence=metrics.compiled_convergence(rows[:10]),control=rows[10:])


def evaluation(s,work):
    s.rpc("steps_begin")
    try:
        start=time.monotonic()
        times=[s.tpot() for _ in range(work)]
        end=time.monotonic()
    finally:
        events=s.rpc("steps_end")
    require(len(events)==s.tp and all(len(r)==64*work for r in events),"missing evaluation replays")
    return dict(start=start,end=end,tpot=times,step_ms=[max(row) for row in zip(*events,strict=True)])


async def shadow(s,change,overlap=False,work=1):
    await s.tx.prepare_next(change)
    start=time.monotonic()
    measured=evaluation(s,work) if overlap else {}
    while time.monotonic()-start<300:
        rows=await s.tx.prepare_status()
        require(len(rows)==s.tp and all(r["state"] in ("RUNNING","READY") for r in rows),str(rows))
        if all(r["state"]=="READY" for r in rows):
            return dict(jobs=rows,fx=s.rpc("shadow_evidence"),**measured)
        await asyncio.sleep(.5)
    raise TimeoutError("shadow build")


def verify_shadow(jobs,ranks,count,*,previous_fallbacks=0):
    expected={r["rank"]:r["compiler_witness"]["compiler_artifact_digest_after"] for r in ranks}
    require(len(jobs)==len(ranks)==count and set(expected)=={r["rank"] for r in jobs}==set(range(count)),
            "incomplete shadow ranks")
    for job in jobs:
        backend=job["shadow_backend"]
        device=backend=="npu_context"
        peak=job.get("peak_reserved_bytes",None if device else 0)
        previous_fallbacks+=int(device)
        require(backend in ("cpu_fake","npu_context") and previous_fallbacks<=1
                and job.get("fallback_count",0)==int(device)
                and (not device or job.get("fallback_reason")=="device context required")
                and type(peak) is int and 0<=peak<=(2048*2**20 if device else 0),
                "shadow fallback or memory budget")
        require(job["state"]=="READY" and job["bundles"]
                and job["fx_digest"] and job["fx_digest"]==expected[job["rank"]],"shadow FX mismatch")
    return expected


async def shadow_matrix(s,norm):
    seen=set()
    fallbacks=0
    for i in range(3):
        module=equivalent(i,norm)
        require(module.new_source not in seen,"duplicate candidate")
        seen.add(module.new_source)
        change=intent(modules=(module,))
        reference=await pair(s,change)
        try:
            proof=await shadow(s,change)
            ranks=reference["apply"]["receipt"]["witness"]["ranks"]
            expected=verify_shadow(proof["jobs"],ranks,s.tp,previous_fallbacks=fallbacks)
            fallbacks+=sum(j["shadow_backend"]=="npu_context" for j in proof["jobs"])
            require(len(proof["fx"])==s.tp,"missing FX ranks")
            for rank,bundles in enumerate(proof["fx"]):
                require(len(bundles)==1 and bundles[0]["fx"]==expected[rank],"shadow IR mismatch")
                if norm:
                    metrics.w8_fusions(bundles[0]["matches"])
            atomic(f"HW-14/shadow-{i}.json",dict(**proof,reference=reference,module=to_wire(module)))
        finally:
            await s.tx.cancel_prepare()
    return proof


async def w2_q32_suite(s):
    base=intent(modules=(equivalent(norm=True),))
    proof=await shadow_matrix(s,True)
    units=max(1,round((proof["jobs"][0]["finished"]-proof["jobs"][0]["started"])/(s.tpot()*64/1000)))
    pairs=[]
    for i in range(5):
        change=intent(modules=(equivalent(i+1,True),))
        runs={}
        for background in ((True,False) if i%2 else (False,True)):
            begin=time.monotonic()
            if background:
                proof=await shadow(s,change,True,units)
                run=await pair(s,change)
                require(all(r["compiler_witness"]["verified_shadow_aot_loaded_delta"]>0 and
                            r["compiler_witness"]["backend_compilations_delta"]==0 for r in run["apply"]["receipt"]["witness"]["ranks"]),"shadow fallback")
                measured=proof
            else:
                measured=evaluation(s,units)
                run=await pair(s,change)
            runs["async" if background else "serial"]=dict(run=run,times=measured["tpot"],step_ms=measured["step_ms"],wall=time.monotonic()-begin-run["rollback"]["elapsed_ms"]/1000)
        pairs.append(metrics.overlap_pair(proof,runs))
        atomic(f"HW-15/pair-{i}.json",dict(proof=proof,runs=runs,metrics=pairs[-1]))
    atomic("HW-16/metrics.json",pairs)
    trials=[]
    for i in range(10):
        change=intent(modules=(equivalent(i,True),))
        trial=await s.tx.stage(change,probes=s.base,restore_probes=s.base)
        tx=trial["tx_id"]
        if i==0:
            for invalid in (lambda:s.tx.abort("wrong"),lambda:s.tx.stage(change,probes=s.base,restore_probes=s.base)):
                try:
                    await invalid()
                except ConsistencyError:
                    pass
                else:
                    raise RuntimeError("accepted invalid trial")
        await s.tx.observe_start(tx)
        for _ in range(20):
            require(s.link.infer({})==s.base[0]["expected"],"trial drift")
        evidence=await s.tx.observe_stop(tx)
        atomic(f"HW-17/window-{i}.json",evidence)
        if i%2:
            result=await s.tx.abort(tx)
        else:
            result=await s.tx.commit(tx,evidence_ref=f"HW-17/window-{i}.json")
            await s.switch()
        ref=f"HW-17/window-{i}.json"
        replay=await (s.tx.abort(tx) if i%2 else s.tx.commit(tx,evidence_ref=ref))
        require(replay==result,"decision replay drift")
        try:
            await (s.tx.commit(tx,evidence_ref=ref) if i%2 else s.tx.abort(tx))
        except ConsistencyError:
            pass
        else:
            raise RuntimeError("accepted conflicting replay")
        require(s.tx.status(tx)["state"]==result["state"],"lost ACK reconciliation")
        trials.append(result)
        atomic("HW-17/trials.json",trials)
    ttl=await s.tx.stage(base,probes=s.base,restore_probes=s.base,ttl_s=1)
    await asyncio.wait_for(asyncio.shield(s.tx.timer),timeout=90)
    status=s.tx.status(ttl["tx_id"])
    atomic("HW-17/ttl.json",status)
    require(status["state"]=="RESTORED" and not status["pending"],"TTL cleanup failed")
    metrics.check_overlap(pairs)
    return dict(pairs=pairs,trials=trials)
