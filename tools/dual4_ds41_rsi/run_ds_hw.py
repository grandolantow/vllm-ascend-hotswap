"""Drive already running DS-A/B via authenticated localhost transactions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.dual4_ds41_rsi import ring_manager as rings
from tools.v2_950dt_verify.online import http_probes
from tools.v2_950dt_verify.common import atomic,require,lease


def execute(root,p,deadline):
    c=rings.client(root,p)
    work=Path(p["work"])
    def check():
        require(time.monotonic()<deadline and not (root/rings.STOP).exists(),"DS cutoff or breaker")
    def control(action,**kw):
        check()
        return c.control(action,**kw)
    initial=control("tx_inspect")
    require({row["rank"] for row in initial}==set(range(4)) and
            all(r["capabilities"]["compilation_mode"]=="3" and r["version"]=="Base" for r in initial),"DP4/mode")
    descriptors=initial[0]["capabilities"]["descriptors"]
    sizes=sorted({d[1] for d in descriptors.values()})
    require(len(sizes)>1,"no excluded descriptor")
    # Issue enough concurrent requests for every replica; require actual per-rank replays.
    base=http_probes(c,[n*4 for n in sizes])
    modules=json.loads((work/"candidates.json").read_text())
    def intent(i,**kw):
        return dict(base_version="Base",state_compatibility="identical",modules=[modules[i]],**kw)
    def verified(receipt):
        require(receipt.get("witness",{}).get("ok") and receipt["verdict"]=="RECOMPILED_VERIFIED" and
            {r["rank"] for r in receipt["witness"]["ranks"]}==set(range(4)),str(receipt.get("error",receipt.get("reasons"))))
    def cycle(name,change,probes=base,warm=False):
        if warm:
            require(control("tx_prewarm",intent=change)["verdict"]=="PREWARMED","warm rejected")
        applied=control("tx_apply",intent=change,probes=probes,restore_probes=base)
        atomic(work/(name+"-apply.json"),applied)
        verified(applied)
        scheduler=control("get_sched")["results"]
        start=time.monotonic()
        rb=control("tx_rollback",probes=base,restore_probes=probes)
        elapsed=(time.monotonic()-start)*1000
        atomic(work/(name+"-rollback.json"),dict(receipt=rb,elapsed_ms=elapsed,scheduler=scheduler))
        verified(rb)
        require(rb["version"]=="Base","wrong rollback head")
        if warm:
            require(all(r["compiler_witness"]["compiler_source"]=="snapshot_restore" for r in applied["witness"]["ranks"]),"prewarm miss")
        if change.get("recapture_clean_graph"):
            require(applied["witness"]["plan_b_ir_equivalent"] and applied["witness"]["clean_graph_verified"],"clean graph")
        if change.get("launch_updates"):
            limit=change["launch_updates"]["max_num_batched_tokens"]
            for rows,n in ((scheduler,limit),(control("get_sched")["results"],4096)):
                require({r["dp_rank"] for r in rows}==set(range(4)) and all(r["max_num_batched_tokens"]==n for r in rows),"scheduler mismatch")
        return elapsed,applied
    limit=2048 if p["ring"]=="ring0" else 1536
    active=sizes[:-1]
    update=dict(max_num_batched_tokens=limit,cuda_graph_bs=active)
    ref=next(row for row in base if len(row["prompts"])==sizes[-1]*4)
    negatives=[dict(ref,id=f"{k}-{j}",excluded_descriptor=k,dp_size=4)
        for k,d in descriptors.items() if d[1]==sizes[-1] for j in range(3)]
    for i in range(5):
        cycle(f"HW-07/compound-{i}",intent(0,launch_updates=update),[*base,*negatives])
    for i in range(5):
        cycle(f"HW-08/clean-{i}",intent(0,recapture_clean_graph=True))
    for i in (2,3):
        neg=control("tx_apply",intent=intent(i,recapture_clean_graph=True),probes=base,restore_probes=base)
        atomic(work/f"HW-08/negative-{i}.json",neg)
        require((neg.get("error") or neg.get("verdict")=="REJECTED") and
                control("tx_status")==dict(head="Base",pending=False),"negative admitted or fenced")
    times=[]
    for i in range(10):
        elapsed,applied=cycle(f"HW-11/bank-{i}",intent(i%2),warm=i%2==0)
        times.append(elapsed)
    if p["ring"]=="ring0" and deadline-time.monotonic()>=120:
        for i in range(3):
            check()
            try:
                jobs=c.shadow_compile(intent(1))
                require(len(jobs)==4 and all(r["shadow_backend"]=="cpu_fake" for r in jobs),"shadow path")
                evidence=control("tx_prepare_status")
                expected={r["rank"]:r["compiler_witness"]["compiler_artifact_digest_after"] for r in applied["witness"]["ranks"]}
                require(all(r["fx_digest"]==expected[r["rank"]] for r in evidence),"DS shadow FX mismatch")
                atomic(work/f"HW-14/job-{i}.json",evidence)
            finally:
                c.control("tx_cancel_prepare")
    require(max(times)<600,"DS rollback budget")
    return dict(rollback_ms=times)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--ring",choices=(*rings.RINGS,"both"),default="both")
    parser.add_argument("--deadline",type=float,default=float("inf"))
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    plans=[rings.plan(i,args.out) for i in range(2) if args.ring in ("both",rings.RINGS[i])]
    if args.dry_run:
        print(json.dumps([p["ports"] for p in plans]))
        return
    lease()
    def run(p):
        with (Path(p["work"])/".tx.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return execute(args.out,p,args.deadline)
    with ThreadPoolExecutor(2) as pool:
        atomic(args.out/"ds_results.json",dict(zip([p["ring"] for p in plans],pool.map(run,plans),strict=True)))


if __name__=="__main__":
    main()
