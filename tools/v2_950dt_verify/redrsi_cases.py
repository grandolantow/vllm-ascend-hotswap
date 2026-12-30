"""HW-19, isolated consumer workspace. Never make a git commit on the host."""
import ast
from dataclasses import replace
import inspect
import json
import pathlib
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import time
from urllib.error import HTTPError

from vllm_ascend_hotswap.adapters.compat import RSIWorkerExtension
from vllm_ascend_hotswap.core.types import to_wire
from .common import FROZEN, atomic, file_sha, require
from . import probes
from .suites import equivalent


def expected_rejection(index, trial):
    pattern = (
        r"numeric|greedy|digest|probe|accuracy|token|KL|parity|Top-20|support|order|mismatch|drift"
        if index == 2 else r"unchanged|bypass|identical|fingerprint|artifact|no.op|comput|invalid recompile"
    )
    reason = trial.get("error") or trial.get("reasons")
    return trial.get("state") != "VERIFIED_TRIAL" and bool(re.search(pattern, str(reason), re.I))


class ColdPlugin(RSIWorkerExtension):
    def init_worker_extension(self):
        cls,_,patch=probes.source(False)
        saved=json.loads(Path("HW-19/accepted.json").read_text())
        require(saved["original_source"]==patch.original_source,"cold source drift")
        node=next(n for n in ast.walk(ast.parse(saved["new_source"])) if isinstance(n,ast.FunctionDef) and n.name=="forward_oot")
        ns=vars(inspect.getmodule(cls)).copy()
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<cold-R1>","exec"),ns)
        cls.forward_oot=ns["forward_oot"]


def policy(root):
    source=Path("/suite/redrsi-serve/redrsi_serve")
    target=root/"redrsi_serve"
    shutil.copytree(source,target,ignore=shutil.ignore_patterns("__pycache__",".git","*.pyc"))
    for path,prefix in FROZEN.items():
        require(file_sha(target/path)==file_sha(source/path) and file_sha(target/path).startswith(prefix),"consumer revision drift")
    # Use the frozen function verbatim, without importing the legacy patching engine.
    src=target/"runtime/hotswap.py"
    tree=ast.parse(src.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="baseline_gain_floor")
    ns=dict(json=json,pathlib=pathlib,re=re)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),"exec"),ns)
    return ns["baseline_gain_floor"]


def run(c,golden):
    root=Path("redrsi_copy")
    floor=policy(root)
    prompt=golden[0]["prompts"][0]
    reference=c.completion(prompt,64)
    def measure(n):
        samples=[]
        for _ in range(n):
            begin=time.monotonic()
            ids=c.completion(prompt,64)
            samples.append((time.monotonic()-begin)*1000)
            require(ids==reference,"Golden Accuracy")
        return samples
    baseline=measure(5)
    atomic(root/"baseline_measurements.json",{f"full_{i}":dict(latency_ms=t) for i,t in enumerate(baseline)})
    gain=floor(root)
    best=median(baseline)
    accepted=False
    patch=equivalent()
    dead=replace(patch,new_source=patch.original_source.replace("torch_npu.npu_swiglu(x)","(torch_npu.npu_swiglu(x) if True else x)"))
    for i in range(1,9):
        module={2:probes.source(False)[2],3:dead}.get(i,patch)
        change=dict(base_version="Base",state_compatibility="identical",modules=[to_wire(module)])
        if i==5:
            change["launch_updates"]={"max_num_batched_tokens":512}
        path=f"HW-19/R{i}.json"
        row=dict(baseline=baseline,minimum_gain_pct=gain,intent=change)
        if i==8:
            # Prepare a runtime-only successor (no duplicate TP2 model or live weights).
            nxt=dict(base_version="Base",state_compatibility="identical",launch_updates={"max_num_batched_tokens":512})
            row["ready"]=c.shadow_compile(nxt)
            row["cancelled"]=c.control("tx_cancel_prepare")
            require(all(r["state"] in ("CANCELLED","EMPTY") for r in c.control("tx_prepare_status")),"stale successor")
            atomic(path,row)
            continue
        try:
            trial=c.tx_stage(change,golden)
        except HTTPError as exc:
            if i not in (2,3):
                raise
            trial=dict(error=exc.read().decode())
        row["trial"]=trial
        atomic(path,row)
        if i in (2,3):
            require(expected_rejection(i, trial), "wrong rejection")
        else:
            require(trial.get("state")=="VERIFIED_TRIAL",str(trial.get("error")))
            tx=trial["tx_id"]
            c.observe_start(tx)
            try:
                row["matched"]=measure(3)
                row["full"]=measure(5)
                if i==4:
                    # Include a second serial decode in each measured regression request.
                    row["full"]=[a+b for a,b in zip(row["full"],measure(5),strict=True)]
            finally:
                row["observation"]=c.observe_stop(tx)
            qualified=median(row["matched"])<=best*1.012 and median(row["full"])<=best/(1+gain/100)
            row["qualified"]=qualified
            if i==4:
                require(not qualified,"regression accepted")
            if i==6:
                failure=subprocess.run(["git","-C",str(root/"missing-engine"),"status"],capture_output=True)
                require(failure.returncode!=0,"source failure not exercised")
                row["source_error"]=failure.stderr.decode()
            atomic(path,row)
            if (i==1 and qualified) or i==7:
                if i==1:
                    atomic("HW-19/accepted.json",to_wire(module))
                    accepted=True
                # Deliberately discard the R7 ACK. Use only the durable record for reconciliation.
                c.tx_commit(tx,path)
                status=c.control("tx_status",tx_id=tx)
                require(status["record"]["decision"]=="commit" and status["record"]["evidence_ref"]==path and
                        status["state"]=="COMMITTED" and not status["pending"] and
                        status["committed_version"]==trial["serving_version"],"inconsistent commit")
                row["status"]=status
                row["rollback"]=c.control("tx_rollback",probes=golden,restore_probes=golden)
                require(row["rollback"]["witness"]["ok"],"rollback failed")
            else:
                row["abort"]=c.tx_abort(tx)
                require(row["abort"]["state"]=="RESTORED","transaction leaked")
        atomic(path,row)
        require(c.control("tx_status")==dict(head="Base",pending=False),"consumer drift")
    require(accepted,"R1 failed actual MatchedWave or full benchmark threshold, cold verification unavailable")
    return accepted
