"""Localhost HTTP clients shared with Stage B. Never print bearer credentials."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Event
import time
from urllib.request import Request, build_opener, ProxyHandler

from vllm_ascend_hotswap.core.cold_verify import greedy_matches, top20_metrics
from vllm_ascend_hotswap.core.types import digest
from .common import EXTENSION, MARKER, SUITE, require


class Client:
    def __init__(self, port, model, token):
        self.url = f"http://127.0.0.1:{port}"
        self.model = model
        self.token = token

    def open(self, path, data=None, timeout=360):
        headers = {"Content-Type": "application/json"}
        if path == "/orsi/control":
            headers["Authorization"] = "Bearer " + self.token
        body = json.dumps(data).encode() if data is not None else None
        return build_opener(ProxyHandler({})).open(
            Request(self.url + path, body, headers), timeout=timeout
        )

    def control(self, action, **params):
        with self.open("/orsi/control", dict(action=action, **params)) as response:
            return json.load(response)

    def tx_stage(self, intent, probes, **kw):
        return self.control("tx_stage", intent=intent, probes=probes, restore_probes=kw.pop("restore_probes",probes), **kw)

    def tx_commit(self, tx_id, evidence_ref):
        return self.control("tx_commit", tx_id=tx_id, evidence_ref=evidence_ref)

    def tx_abort(self, tx_id):
        return self.control("tx_abort", tx_id=tx_id)

    def tx_prewarm(self, intent):
        return self.control("tx_prewarm", intent=intent)

    def observe_start(self, tx_id):
        return self.control("tx_observe_start", tx_id=tx_id)

    def observe_stop(self, tx_id):
        return self.control("tx_observe_stop", tx_id=tx_id)

    def shadow_compile(self, intent):
        self.control("tx_prepare_next", intent=intent)
        deadline = time.monotonic()+300
        while time.monotonic()<deadline:
            rows = self.control("tx_prepare_status")
            require(rows and not any(r.get("error") for r in rows),str(rows))
            if all(r["state"]=="READY" for r in rows):
                return rows
            time.sleep(1)
        raise TimeoutError("shadow compilation")

    def expect_http_error(self, status, token=None, **params):
        from urllib.error import HTTPError
        headers = {"Content-Type":"application/json"}
        if token is not None:
            headers["Authorization"] = "Bearer "+token
        req = Request(self.url+"/orsi/control", json.dumps(dict(action="tx_status", **params)).encode(),headers)
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=10):
                raise RuntimeError("unauthorized control accepted")
        except HTTPError as exc:
            require(exc.code == status, str(exc))

    def health(self):
        with self.open("/health", timeout=5) as response:
            require(response.status == 200, "unhealthy")
        with self.open("/v1/models", timeout=10) as response:
            names = [m["id"] for m in json.load(response)["data"]]
            require(self.model in names, "wrong model")
        return names

    def ready(self, timeout, alive):
        deadline = time.monotonic() + timeout
        while alive():
            try:
                return self.health()
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        raise RuntimeError("server exited during boot")

    def completion(self, prompt, n, stream=False, started=None):
        body = dict(
            model=self.model,
            prompt=prompt,
            temperature=0,
            max_tokens=n,
            ignore_eos=True,
            stream=stream,
            return_token_ids=True,
        )
        begin = time.monotonic()
        with self.open("/v1/completions", body) as response:
            if not stream:
                ids = json.load(response)["choices"][0]["token_ids"]
                require(len(ids) == n, "incomplete canary")
                return ids
            ids, times, sizes = [], [], []
            done = False
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                msg = raw[5:].strip()
                if msg == b"[DONE]":
                    done = True
                    break
                for choice in json.loads(msg)["choices"]:
                    chunk = choice.get("token_ids") or []
                    if chunk:
                        ids.extend(chunk)
                        sizes.append(len(chunk))
                        times.append(time.monotonic())
                        if started:
                            started.set()
            require(done and len(ids) == n and len(times) > 1, "dropped or truncated SSE")
            return dict(
                begin=begin,
                first=times[0],
                last=times[-1],
                end=time.monotonic(),
                tokens=len(ids),
                tpot_ms=1000 * (times[-1] - times[0]) / (n - sizes[0]),
                itl_ms=[
                    1000 * (b - a) / width
                    for a, b, width in zip(times, times[1:], sizes[1:])
                    for _ in range(width)
                ],
                chunk_sizes=sizes,
            )


def traffic(client):
    prompt = "List the prime numbers from two to one hundred."
    from .live import canary_prompts

    refs = json.loads(Path("reference_runtime.json").read_text())["canaries"]
    canary = [
        dict(
            id=p["id"],
            prompts=canary_prompts(p["request"]["batch"]),
            max_tokens=p["request"].get("n", 4),
            expected_digest=digest(p["expected"]),
            **({"expected_top20": p["expected_top20"]} if "expected_top20" in p else {}),
        )
        for p in refs
    ]
    change = dict(base_version="Base", slots={"attention@1": MARKER}, state_compatibility="identical")
    require(client.control("tx_status") == dict(head="Base", pending=False), "dirty boot")
    output = {}
    with ThreadPoolExecutor(8) as pool:
        for action in ("tx_apply", "tx_rollback"):
            started = Event()
            first = pool.submit(client.completion, prompt, 256, True, started)
            require(started.wait(30) and not first.done(), "no in-flight stream")
            begin = time.monotonic()
            tx = pool.submit(
                client.control,
                action,
                probes=canary,
                restore_probes=canary,
                **({"intent": change} if action == "tx_apply" else {}),
            )
            time.sleep(0.05)
            held = [pool.submit(client.completion, prompt, 32, True) for _ in range(4)]
            result = tx.result()
            end = time.monotonic()
            rows = [f.result() for f in [first, *held]]
            require(
                result["witness"]["ok"]
                and result["verdict"] == "HOT_VERIFIED"
                and len(result["drain_receipt"]) == 1
                and all(
                    result["drain_receipt"][0][k] == 0
                    for k in ("running", "waiting", "unfinished", "batch_queue")
                ),
                "missing drain or verify",
            )
            require(
                rows[0]["first"] <= begin < rows[0]["end"] <= end
                and all(
                    begin < r["begin"] < rows[0]["end"] and r["first"] >= end - 0.025 for r in rows[1:]
                ),
                "no evidence of admission hold",
            )
            output[action] = dict(receipt=result, traffic=rows, control_begin=begin, control_end=end)
    require(client.control("tx_status") == dict(head="Base", pending=False), "rollback not clean")
    return dict(transactions=output, dropped_requests=0, completed_requests=10)


def online(model):
    token = secrets.token_urlsafe(32)
    port = int(os.environ.get("VLLM_HTTP_PORT","31871"))
    env = dict(
        os.environ,
        OPEN_RSI_CONTROL_TOKEN=token,
        VAHS_CONTROL_TOKEN=token,
        OPEN_RSI_V12_CMD_DIR=str(Path.cwd()),
        OPEN_RSI_ENGINE_GENERATION="online",
    )
    comp = dict(
        mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4], custom_ops=["all"]
    )
    cmd = [
        sys.executable,
        SUITE + "/orsi_vllm_entrypoint.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        model,
        "--worker-extension-cls",
        EXTENSION,
        "--no-enable-prefix-caching",
        "--language-model-only",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--compilation-config",
        json.dumps(comp),
    ]
    server = subprocess.Popen(cmd, env=env)
    try:
        client = Client(port, model, token)
        client.ready(900, lambda: server.poll() is None)
        return traffic(client)
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def http_probes(client, sizes):
    """Collect greedy probes from an isolated, topology-matched cold server."""
    from .live import canary_prompts
    probes=[]
    for n in sorted(set(sizes)|{16}):
        prompts=canary_prompts(n)
        count=16 if n==16 else 5
        args=dict(model=client.model,prompt=prompts,temperature=0,ignore_eos=True,max_tokens=count,
                  return_token_ids=True,return_tokens_as_token_ids=True)
        if n==16:
            args["logprobs"]=20
        with client.open("/v1/completions",args) as response:
            choices=sorted(json.load(response)["choices"],key=lambda c:c["index"])
        ids=[c["token_ids"] for c in choices]
        require([c["index"] for c in choices] == list(range(n))
                and all(len(x)==count for x in ids), "missing golden rows")
        p=dict(id=f"bs{n}",prompts=prompts,max_tokens=count,expected_digest=digest(ids))
        if n==16:
            # Completions exposes a map, not vLLM's explicit per-token rank.
            # Stable sorting preserves the server's order within exact ties.
            top = [
                [
                    [[int(k.removeprefix("token_id:")), v]
                     for k, v in sorted(row.items(), key=lambda item: item[1], reverse=True)]
                    for row in c["logprobs"]["top_logprobs"]
                ]
                for c in choices
            ]
            require(greedy_matches(ids, top), "golden tokens disagree with Top-20")
            top20_metrics(top, top, strict=True)
            p["expected_top20"] = top
        probes.append(p)
    return probes


def launch_vllm_server(model,official_plugin,*,cold=False,role="."):
    from vllm_ascend_hotswap.client import HotSwapClient
    from vllm_ascend_hotswap.plugins.endpoint import detect_mode
    port=int(os.environ["VLLM_HTTP_PORT"])
    token=secrets.token_urlsafe(32)
    client=Client(port,model,token)
    mode="native" if official_plugin else "compat"
    if official_plugin:
        require(detect_mode()=="native","switch13 lacks official endpoint plugin support")
    control=HotSwapClient(None,ranks=range(2 if official_plugin else 1),mode=mode)
    client.generation=control.generation
    env=control.launch_env(os.environ,Path.cwd()/role,token)
    env.update(VAHS_DISABLE_ENDPOINT_PLUGIN=str(int(not official_plugin)),OPEN_RSI_CONTROL_TOKEN=token)
    comp=dict(mode=3 if official_plugin else 0,cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=[1,2,4])
    flags=["--host","127.0.0.1","--port",str(port),"--tensor-parallel-size","2" if official_plugin else "1",
           "--max-model-len","1024","--max-num-seqs","4","--max-num-batched-tokens","1024",
           "--seed","42","--dtype","bfloat16","--no-async-scheduling","--no-enable-prefix-caching","--language-model-only"]
    if not official_plugin:
        comp["custom_ops"]=["all"]
        flags+=["--enable-sleep-mode","--gpu-memory-utilization","0.85","--additional-config",'{"weight_nz_mode":0}']
    flags+=["--compilation-config",json.dumps(comp)]
    cmd=control.launch_command(sys.executable,[model,*flags] if official_plugin else ["--model",model,*flags])
    if cold:
        cmd[-1]="tools.v2_950dt_verify.redrsi_cases.ColdPlugin"
    if role!=".":
        for key in ("VLLM_CACHE_ROOT","TORCHINDUCTOR_CACHE_DIR","ASCEND_CACHE_PATH","TRITON_CACHE_DIR"):
            env[key]=str(Path.cwd()/"cache"/role/key)
    if not official_plugin:
        cmd=[sys.executable,SUITE+"/orsi_vllm_entrypoint.py",*cmd[3:]]
    process=subprocess.Popen(cmd,env=env)
    return client,process


def wait_control(c,p):
    # A pending ledger intentionally returns 503 on /health until restart is confirmed.
    deadline=time.monotonic()+600
    while p.poll() is None and time.monotonic()<deadline:
        try:
            return c.control("tx_status",detail=True)
        except OSError:
            time.sleep(2)
    raise RuntimeError("controller unavailable")


def stop_server(server):
    server.terminate()
    try:
        server.wait(25)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def plugin_suite(model,official):
    from .common import atomic
    from .live import read,canary_prompts
    from .suites import equivalent
    from vllm_ascend_hotswap.core.types import to_wire
    if official:
        ref,server=launch_vllm_server(model,True,role="golden")
        try:
            wait_control(ref,server)
            probes=http_probes(ref,[1,2,4])
            ids=ref.completion(probes[0]["prompts"][0],64)
            atomic("HW-19/golden.json",dict(pid=server.pid,model=model,tp=2,probes=probes,ids=ids))
        finally:
            stop_server(server)
    c,p=launch_vllm_server(model,official)
    if official:
        require(p.pid!=server.pid,"self-reference")
    rows=[]
    try:
        status=wait_control(c,p)
        if not official:
            old=read("runtime")
            require(status["pending"] and status["head"]==old["durable_head"],"lost durable decision")
            probes=[dict(id=r["id"],prompts=canary_prompts(r["request"]["batch"]),
                    max_tokens=r["request"].get("n",4),expected_digest=digest(r["expected"]),
                    **({"expected_top20":r["expected_top20"]} if "expected_top20" in r else {}))
                    for r in read("restart_canaries")]
            restart=c.control("tx_confirm_restart",probes=probes,reset_to_base=True)
            status=c.control("tx_status",detail=True)
            new=c.control("tx_inspect")[0]["incarnation"]
            require(status["epoch"]==old["epoch"]+1 and new["worker_uuid"]!=old["old_incarnations"][0]["worker_uuid"]
                    and new["pid"]!=old["old_incarnations"][0]["pid"],"restart identity or epoch")
            for _ in range(10):
                require(digest([c.completion(probes[0]["prompts"][0],4)])==probes[0]["expected_digest"],"restart drift")
            atomic("HW-03/restart.json",dict(restart=restart,status=status,incarnation=new))
        require(status["head"]=="Base" and not status["pending"],"boot dirty")
        c.health()
        for i in range(10):
            c.expect_http_error(401,None if i%2 else "wrong")
            c.expect_http_error(403,c.token,generation="wrong")
            require(c.control("tx_status")==dict(head="Base",pending=False),"auth")
        change=dict(base_version="Base",state_compatibility="identical")
        if official:
            change["modules"]=[to_wire(equivalent())]
        else:
            change["slots"]={"attention@1":MARKER}
        for i in range(6):
            trial=c.tx_stage(change,probes)
            require(trial.get("state")=="VERIFIED_TRIAL",str(trial.get("error")))
            tx=trial["tx_id"]
            atomic(f"HW-18/{i}.json",trial)
            if i%2:
                decision=c.tx_abort(tx)
                require(decision["state"]=="RESTORED","failed abort")
            else:
                decision=c.tx_commit(tx,f"HW-18/{i}.json")
                require(decision["state"]=="COMMITTED","failed commit")
                rollback=c.control("tx_rollback",probes=probes,restore_probes=probes)
                require(rollback["witness"]["ok"],"rollback failed")
            clean=c.control("check_cleanliness")
            require(clean["ok"] and len(clean["results"])==(2 if official else 1),"dirty plugin")
            rows.append(dict(decision=decision,clean=clean))
        if official:
            from .redrsi_cases import run
            def verify(index):
                nonlocal p,c
                stop_server(p)
                cold,child=launch_vllm_server(model,True,cold=True,role=f"cold-{index}")
                try:
                    wait_control(cold,child)
                    check=http_probes(cold,[1,2,4])
                    require(child.pid!=p.pid and check==probes and
                            cold.completion(probes[0]["prompts"][0],64)==ids,"cold verify drift")
                    atomic(f"HW-19/cold-{index}.json",dict(pid=child.pid,probes=check))
                    if index==1:
                        atomic("HW-19/cold.json",dict(pid=child.pid,probes=check))
                finally:
                    stop_server(child)
                if index!=1:
                    c,p=launch_vllm_server(model,True,role="accepted-base")
                    require(wait_control(c,p)["head"]=="Base","fresh Base unavailable")
                return True
            run(lambda:c,probes,ids,verify)
    finally:
        if p.poll() is None:
            stop_server(p)
    return dict(plugin="native" if official else "compat",trials=rows)
