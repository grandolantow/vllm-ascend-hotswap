"""Drive already running DS-A/B via authenticated localhost transactions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.dual4_ds41_rsi import ring_manager as rings
from tools.v2_950dt_verify.online import http_probes
from tools.v2_950dt_verify.metrics import rollback_metrics
from tools.v2_950dt_verify.common import atomic,require,lease


def dp4_inventory(initial):
    require(len(initial) == 4 and {r["rank"] for r in initial} == set(range(4)), "DP4 ranks")
    descriptors = initial[0]["capabilities"]["descriptors"]
    for row in initial:
        state, caps = row["logical_state"], row["capabilities"]
        require(state["dp_size"] == 4 and state["tp_size"] == 1 and state["ep_enabled"]
                and caps["compilation_mode"] == "3" and row["version"] == "Base", "DP4/EP4/mode")
        require(caps["descriptors"] == descriptors, "inconsistent DP4 capture descriptors")
    # ngram can capture multiple tokens per request. Scale the request count
    # across replicas, keeping the separate numerical reference at global BS16.
    sizes = sorted({d[1] for d in descriptors.values()})
    require(len(sizes) > 1 and all(type(n) is int and n > 0 for n in sizes), "invalid DP4 sizes")
    return descriptors,sizes


def dp4_probes(client,initial):
    descriptors,sizes=dp4_inventory(initial)
    probes = http_probes(client, [n * 4 for n in sizes])
    return descriptors, sizes, [dict(p, speculative=True) for p in probes]


def independent_base(p,initial,ref):
    descriptors,sizes=dp4_inventory(initial)
    workers={r["incarnation"]["worker_uuid"] for r in initial}
    require(len(workers)==len(set(ref["workers"]))==4 and not workers.intersection(ref["workers"])
            and p["model"]==ref["model"] and p["flags"]==ref["flags"] and ref["image"]==p["image"]
            and ref["descriptors"]==descriptors and ref["sizes"]==sizes,"wrong DS cold topology or identity")
    return descriptors,sizes,ref["base"]


def execute(root,p,deadline):
    c=rings.client(root,p)
    work=Path(p["work"])
    def check():
        require(time.monotonic()<deadline and not (root/rings.STOP).exists(),"DS cutoff or breaker")
    def control(action,**kw):
        check()
        return c.control(action,**kw)
    from tools.v2_950dt_verify.redrsi_cases import expected_rejection
    from tools.v2_950dt_verify.suites import verify_shadow
    descriptors,sizes,base=independent_base(p,control("tx_inspect"),json.loads((work/"cold_reference.json").read_text()))
    modules=json.loads((work/"candidates.json").read_text())
    require(len({modules[i]["new_source"] for i in (0,1,4)})==3,"duplicate DS candidate")
    def intent(i,**kw):
        return dict(base_version="Base",state_compatibility="identical",modules=[modules[i]],**kw)
    def verified(receipt):
        require(receipt.get("witness",{}).get("ok") and receipt["verdict"]=="RECOMPILED_VERIFIED" and
            {r["rank"] for r in receipt["witness"]["ranks"]}==set(range(4)),str(receipt.get("error",receipt.get("reasons"))))
    def cycle(name,change,probes=base,warm=False,*,hw11=False):
        if warm:
            require(control("tx_prewarm",intent=change)["verdict"]=="PREWARMED","warm rejected")
        applied=control("tx_apply",intent=change,probes=probes,restore_probes=base)
        atomic(work/(name+"-apply.json"),applied)
        verified(applied)
        scheduler=control("get_sched")["results"]
        start=time.monotonic()
        rb=control("tx_rollback",probes=base,restore_probes=probes)
        elapsed=(time.monotonic()-start)*1000
        path = work/(name+"-rollback.json")
        atomic(path, dict(receipt=rb, elapsed_ms=elapsed, scheduler=scheduler))
        verified(rb)
        score = rollback_metrics(rb, elapsed, base)
        atomic(path, dict(receipt=rb, scheduler=scheduler, **score))
        if not hw11:
            require(score["rollback_correctness_ok"], f"rollback correctness failed {score}")
        require(rb["version"]=="Base","wrong rollback head")
        if warm:
            require(all(r["compiler_witness"]["compiler_source"]=="snapshot_restore" for r in applied["witness"]["ranks"]),"prewarm miss")
        if change.get("recapture_clean_graph"):
            require(applied["witness"]["plan_b_ir_equivalent"] and applied["witness"]["clean_graph_verified"],"clean graph")
        if change.get("launch_updates"):
            limit=change["launch_updates"]["max_num_batched_tokens"]
            for rows,n in ((scheduler,limit),(control("get_sched")["results"],4096)):
                require({r["dp_rank"] for r in rows}==set(range(4)) and all(r["max_num_batched_tokens"]==n for r in rows),"scheduler mismatch")
        return score,applied
    limit=2048 if p["ring"]=="ring0" else 1536
    active=sizes[:-1]
    update=dict(max_num_batched_tokens=limit,cuda_graph_bs=active)
    # Keep every original request and the three separate proof IDs per
    # descriptor. A single ngram request can visit several exact shapes.
    excluded=tuple(k for k,d in descriptors.items() if d[1]==sizes[-1])
    require(excluded,"missing excluded DS descriptors")
    ref=next(row for row in base if len(row["prompts"])==sizes[-1]*4)
    compound=[dict(row,excluded_descriptor=excluded[0],excluded_probe=excluded) if row is ref
              else row for row in base]
    negatives=[dict(ref,id=f"{k}-{j}",excluded_descriptor=k,excluded_probe=excluded,dp_size=4)
               for k in excluded for j in range(3)]
    for i in range(5):
        cycle(f"HW-07/compound-{i}",intent(0,launch_updates=update),[*compound,*negatives])
    for i in range(5):
        cycle(f"HW-08/clean-{i}",intent(0,recapture_clean_graph=True))
    for i in (2,3):
        try:
            neg=control("tx_apply",intent=intent(i,recapture_clean_graph=True),probes=base,restore_probes=base)
        except HTTPError as exc:
            neg=dict(http_status=exc.code,error=exc.read().decode())
        atomic(work/f"HW-08/negative-{i}.json",neg)
        require(expected_rejection(i,neg) and (neg.get("error") or neg.get("verdict")=="REJECTED") and
                control("tx_status")==dict(head="Base",pending=False),"negative admitted or fenced")
    shadow_proofs=[]
    for i,index in enumerate((0,1,4)):
        check()
        change=intent(index)
        _,sync=cycle(f"HW-14/sync-{i}",change)
        try:
            jobs=c.shadow_compile(change)
            previous=sum(j["shadow_backend"]=="npu_context" for proof in shadow_proofs for j in proof["jobs"])
            verify_shadow(jobs,sync["witness"]["ranks"],4,previous_fallbacks=previous)
            proof=dict(jobs=jobs,intent=change)
            atomic(work/f"HW-14/job-{i}.json",proof)
            shadow_proofs.append(proof)
        finally:
            c.control("tx_cancel_prepare")
    require(len(shadow_proofs)==3,"incomplete DS shadow matrix")
    scores = []
    for i in range(10):
        score,_=cycle(f"HW-11/bank-{i}",intent(i%2),warm=i%2==0,hw11=True)
        scores.append(score)
        atomic(work/"HW-11/scores.json",scores)
    require(len(scores)==10 and all(r["hw11_ok"] for r in scores),f"HW-11 rollback failed {scores}")
    return dict(shadow=shadow_proofs,rollback_ms=[r["elapsed_ms"] for r in scores],
                rollback_switch_ms=[r["switch_ms"] for r in scores], rollbacks=scores)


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
