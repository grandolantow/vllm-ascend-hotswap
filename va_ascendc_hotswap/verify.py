"""Run from a private directory containing the existing spike helpers and these files."""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
import traceback
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
for _p in (str(REPO_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from native import TAGS, manifest  # noqa: E402
from verify_3tier_hotswap import GOLDEN_PROMPTS, http_json, stop_proc, wait_ready  # noqa: E402

PORT = int(os.environ.get("VA_PORT", "31888"))
MODEL = os.environ.get("MODEL_PATH", "/mnt/weight/Qwen2.5-7B-Instruct")
CFG = dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8])
KEY = "activation:AscendSiluAndMul.forward_oot"


def counters(before, after):
    def delta(field, key):
        return after[field].get(key, 0)-before[field].get(key, 0)
    total = delta("call_counts", KEY)
    decode = delta("calls_by_rows", "1")
    return dict(total=total, prefill=total-decode, decode=decode)


def decode_metrics():
    # Engine inter-token histogram excludes TTFT and HTTP client buffering.
    url = f"http://127.0.0.1:{PORT}/metrics"
    with build_opener(ProxyHandler({})).open(url, timeout=15) as response:
        lines = response.read().decode().splitlines()
    return [sum(float(line.split()[-1]) for line in lines if line.startswith(
        "vllm:inter_token_latency_seconds_" + suffix + "{")) for suffix in ("count", "sum")]


def start(directory, token, build, log):
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    py_path = ":".join([str(REPO_ROOT), str(ROOT)] + ([existing_pp] if existing_pp else []))
    env.update(PYTHONPATH=py_path,
               OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK="1", OPEN_RSI_CONTROL_TOKEN=token, OPEN_RSI_V12_CMD_DIR=str(directory),
               OPEN_RSI_ENGINE_GENERATION=secrets.token_hex(8), VA_BUILD=str(build),
               VLLM_USE_V2_MODEL_RUNNER="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    for key in ("VLLM_CACHE_ROOT", "ASCEND_CACHE_PATH", "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        env[key] = str(directory/key)
        (directory/key).mkdir()
    cmd = [sys.executable, "-m", "orsi_vllm_entrypoint", "--model", MODEL,
           "--served-model-name", "qwen-spike", "--host", "127.0.0.1", "--port", str(PORT),
           "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--max-model-len", "2048",
           "--max-num-seqs", "16", "--max-num-batched-tokens", "4096",
           "--gpu-memory-utilization", "0.85", "--no-enable-prefix-caching",
           "--worker-extension-cls", "va_worker.VAWorker", "--compilation-config", json.dumps(CFG)]
    with log.open("wb") as f:
        return subprocess.Popen(cmd, env=env, cwd=directory, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def live(report, build):
    directory = ROOT / f"run-{time.time_ns()}"
    directory.mkdir()
    log = directory/"server.log"
    report["log"] = str(log)
    token = secrets.token_hex(24)
    events = report["swaps"] = []
    samples = report["samples"] = {}
    checks = report["checks"] = {}
    controls=json.loads((build/"cold_probes.json").read_text())
    if not all(controls.get(key) for key in ("Base", *TAGS)):
        raise ValueError("missing independent cold probes")
    proc = start(directory, token, build, log)
    head="Base"
    current="Base"

    def rpc(action, **kwargs):
        nonlocal current,head
        if action in ("hot_code","revert"):
            target=kwargs.get("variant","Base")
            body=dict(action="tx_rollback",probes=controls[target],restore_probes=controls[current])
            if target!="Base":
                body.update(action="tx_apply",intent=dict(base_version=head,state_compatibility="identical",
                    native_artifacts=[report["variants"][target]]))
            row=http_json(PORT,"/orsi/control",body,token=token,timeout=300)
            if row.get("verdict")!="HOT_VERIFIED" or not row["witness"]["device_execution_verified"]:
                raise RuntimeError(row)
            head,current=row["version"],target
            events.append(dict(variant=target,result=row))
            return row
        row, = http_json(PORT, "/orsi/control", dict(action=action, **kwargs),
                         token=token, timeout=205)["results"]
        if not row["ok"] or proc.poll() is not None or row["pid"] != report.setdefault("worker_pid", row["pid"]):
            raise RuntimeError(row)
        if action == "get_stats":
            if (row["libmega_loaded"] or not row["parameter_count"] or
                    report.setdefault("weight_buffers_sha256", row["weight_buffers_sha256"]) != row["weight_buffers_sha256"]):
                raise RuntimeError(row)
        return row

    def evaluate(label, variant=None, changed=False):
        if variant:
            if head != "Base":
                rpc("revert")
            rpc("hot_code", variant=variant)
        elif label.startswith("revert"):
            rpc("revert")
        before = rpc("get_stats")
        n, seconds = decode_metrics()
        texts = []
        for prompt in GOLDEN_PROMPTS:
            answer = http_json(PORT, "/v1/completions", dict(model="qwen-spike", prompt=prompt,
                               max_tokens=32, temperature=0., ignore_eos=True))
            texts.append(answer["choices"][0]["text"])
        n2, seconds2 = decode_metrics()
        after = rpc("get_stats")
        counts = counters(before, after)
        exact = sum(a == b for a, b in zip(samples.get("baseline", {}).get("texts", texts), texts))
        sample = samples[label] = dict(texts=texts, exact=exact, before=before, after=after,
                                       call_counts=counts, decode_intervals=n2-n)
        if n2 > n and seconds2 > seconds:
            sample.update(ms_per_token=1000*(seconds2-seconds)/(n2-n), tokens_s=(n2-n)/(seconds2-seconds))
        checks[label+"_decode_metric"] = n2-n == 124 and "ms_per_token" in sample
        checks[label+"_outputs"] = len(texts) == 4 and all(texts) and exact == (0 if changed else 4)
        if variant or changed:
            checks[label+"_hardware_hits"]=after["device_markers"][head]>before["device_markers"][head]
        else:
            checks[label+"_native"]=head=="Base" and before["device_markers"]==after["device_markers"]
        print(label, exact, counts, sample.get("ms_per_token"), flush=True)
        return texts

    offset = None
    try:
        report["boot_s"] = wait_ready(PORT, proc, log)
        ping = report["ping"] = rpc("ping")
        checks["graph"] = not ping["enforce_eager"] and "FULL_DECODE_ONLY" in ping["graph_mode"]
        offset = log.stat().st_size
        evaluate("baseline")
        evaluate("baseline_repeat")
        evaluate(TAGS[0], TAGS[0])
        shifted = evaluate(TAGS[1], TAGS[1], True)
        checks["repeatable"] = evaluate("repeat_v2", changed=True) == shifted
        evaluate(TAGS[2], TAGS[2])
        evaluate("revert")
        rounds = report["hbm_rounds"] = []
        for i in range(5):
            for tag in TAGS[::2]:
                label = f"cycle_{i+1}_{tag}"
                evaluate(label, tag)
                rounds.append({k: samples[label]["after"][k] for k in ("hbm_allocated_mb", "device_used_mb")})
        evaluate("revert_final")
        for key, limit in (("hbm_allocated_mb", 32), ("device_used_mb", 256)):
            values = [r[key] for r in rounds]
            checks[key] = max(values)-min(values) <= limit
        checks["complete"] = True
    finally:
        stop_proc(proc)
        report["server_returncode"] = proc.poll()
        raw = log.read_bytes()
        if offset is not None:
            report["weight_reload_lines"] = [line for line in raw[offset:].decode(errors="replace").splitlines()
                if re.search("Loading model weights|Model loading took|Loading safetensors", line, re.I)]
            checks["no_reload"] = not report["weight_reload_lines"]
        checks["allocator"] = b"NPUCachingAllocator" not in raw
        checks["stopped"] = proc.poll() is not None


def main():
    import argparse
    global MODEL, PORT
    ap = argparse.ArgumentParser(description="VA-Baseline Native AscendC .so Hot-Swap Live Verification")
    ap.add_argument("build_dir", help="Directory built by build.sh + native.py")
    ap.add_argument("--model-path", default=MODEL, help="Local HF model directory")
    ap.add_argument("--port", type=int, default=PORT, help="Local serving port")
    args = ap.parse_args()
    MODEL = args.model_path
    PORT = args.port
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not vis or "," in vis:
        raise RuntimeError(f"Single-card only: set ASCEND_RT_VISIBLE_DEVICES to one card ID (got {vis!r})")
    build = Path(args.build_dir).resolve()
    report = dict(model=MODEL, compilation_config=CFG, variants=manifest(build),
                  micro=json.loads((build/"micro.json").read_text()), ok=False)
    try:
        live(report, build)
        report["ok"] = report["micro"]["ok"] and all(report["checks"].values())
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        (build/"track_a.json").write_text(json.dumps(report, indent=2))
        print("failed", [k for k, v in report.get("checks", {}).items() if not v])
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
