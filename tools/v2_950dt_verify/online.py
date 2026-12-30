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
    port = 31871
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
