"""End-to-end 3-Tier Hot-Update Piercing Verification Driver on Ascend A5 (vLLM-Ascend main).

Tests on an isolated container (never touches host / or other containers):
  - Phase `tier12`:
      * Baseline boot on 1x Ascend950DT (FULL_DECODE_ONLY ACLGraph, capture sizes [1,2,4,8])
      * Tier-1A: Live EngineCore scheduler parameter refresh (`hot_sched`, <1s, zero restart)
      * Tier-1B: Out-of-graph Python hot-swap (`apply_top_k_top_p`, recapture=False, <2s, call_counts>0, revert)
      * Tier-2A: In-graph PyTorch-NPU hot-swap (`AscendSiluAndMul.forward_oot`) + ACLGraph global pool
                 rebuild & recapture (0s weight reload, call_counts>0, lossless check, atomic revert)
      * Tier-2B: In-graph REAL `@triton.jit` Triton-Ascend kernel hot-swap (`AscendSiluAndMul.forward_oot`)
                 + ACLGraph global pool rebuild & recapture + lossless check + atomic revert
      * Tier-3B: `torch_npu` IPC handle probe + `sleep(level=1)` / `wake_up()` zero-disk-I/O timing
  - Phase `tier3`:
      * Cold baseline boot from NFS (`/mnt/weight/...`) with empty compile caches
      * Tier-3A-1: Same-topology TP=1 fast restart from `/dev/shm` tmpfs (0 disk I/O) + persistent caches
      * Tier-3A-2: Topology-change TP=1 -> TP=2 fast restart from `/dev/shm` tmpfs + persistent caches
"""

import argparse
import ast
import concurrent.futures
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

GOLDEN_PROMPTS = [
    "The capital of France is",
    "In computer architecture, a cache miss occurs when",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "List three primary colors in additive RGB lighting:",
]


def http_json(
    port: int,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    token: str = "",
    timeout: float = 180.0,
) -> Any:
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with _NO_PROXY.open(req, timeout=timeout) as resp:
        raw = resp.read()
        if not raw:
            return {"http_status": resp.status}
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {"http_status": resp.status, "text": raw.decode("utf-8", errors="replace")}


def wait_ready(port: int, proc: subprocess.Popen, log_path: pathlib.Path, timeout_s: float = 600.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM server exited early (rc={proc.returncode}):\n{tail}")
        try:
            res = http_json(port, "/health", timeout=3.0)
            if res is not None:
                return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM server did not become ready in {timeout_s}s:\n{tail}")


def stop_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        pass
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.25)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass
    time.sleep(2.0)


def parse_boot_log_breakdown(log_path: pathlib.Path) -> Dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    out: Dict[str, Any] = {}
    patterns = {
        "weight_load_s": r"Loading model weights took .*?(\d+\.\d+)\s*sec|Model loading took .*?and\s+(\d+\.\d+)\s*seconds",
        "graph_capture_s": r"Graph capturing finished in\s+(\d+(?:\.\d+)?)\s*secs?",
        "init_engine_s": r"init engine .*?took\s+(\d+\.\d+)\s*seconds",
        "compile_s": r"torch\.compile takes\s+(\d+\.\d+)\s*s",
    }
    for key, pat in patterns.items():
        m = re.search(pat, txt, flags=re.IGNORECASE)
        if m:
            val = next((g for g in m.groups() if g is not None), None)
            if val is not None:
                out[key] = float(val)
    # Grab any lines mentioning Loading weights / Graph capturing / StaticKernel for audit
    interesting = [
        ln.strip()
        for ln in txt.splitlines()
        if any(k in ln for k in ("Loading model weights", "Model loading took", "Graph capturing", "init engine", "static_kernel", "StaticKernel", "ACLGraph"))
    ]
    out["key_log_lines"] = interesting[-15:]
    return out


def query_completions(
    port: int,
    model_name: str,
    prompts: List[str],
    *,
    temperature: float = 0.0,
    max_tokens: int = 32,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    concurrency: int = 1,
) -> Tuple[List[str], float]:
    def _one(prompt: str) -> str:
        body: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        resp = http_json(port, "/v1/completions", payload=body, timeout=120.0)
        return str(resp["choices"][0]["text"])

    t0 = time.monotonic()
    if concurrency <= 1:
        texts = [_one(p) for p in prompts]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            texts = list(pool.map(_one, prompts))
    return texts, round(time.monotonic() - t0, 3)


def compare_golden(baseline: List[str], candidate: List[str]) -> Dict[str, Any]:
    exact = [a == b for a, b in zip(baseline, candidate)]
    common_prefix_ratios = []
    for a, b in zip(baseline, candidate):
        n = min(len(a), len(b))
        k = 0
        while k < n and a[k] == b[k]:
            k += 1
        common_prefix_ratios.append(round(k / max(1, max(len(a), len(b))), 4))
    return {
        "exact_match_all": all(exact),
        "exact_matches": sum(exact),
        "total": len(baseline),
        "prefix_match_ratios": common_prefix_ratios,
        "candidate_preview": [c[:80] for c in candidate],
    }


def launch_server(
    *,
    spike_dir: pathlib.Path,
    run_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    model_path: str,
    served_name: str,
    port: int,
    tp_size: int,
    visible_devices: str,
    token: str,
    generation: str,
    enable_sleep_mode: bool = True,
    enable_static_kernel: bool = False,
    safetensors_prefetch: bool = False,
    compilation_mode: int = 0,
    cudagraph_sizes: List[int] = None,
    log_name: str = "server.log",
) -> Tuple[subprocess.Popen, pathlib.Path, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("ascend_cache", "vllm_cache", "triton", "inductor", "torch_ext"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    py_path = f"{spike_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env.update(
        {
            "PYTHONPATH": py_path,
            "ASCEND_RT_VISIBLE_DEVICES": visible_devices,
            "OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK": "1",
            "OPEN_RSI_CONTROL_TOKEN": token,
            "OPEN_RSI_V12_CMD_DIR": str(run_dir),
            "OPEN_RSI_ENGINE_GENERATION": generation,
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False" if enable_sleep_mode else "expandable_segments:True",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NO_PROXY": "localhost,127.0.0.1,::1",
            "no_proxy": "localhost,127.0.0.1,::1",
            "ASCEND_CACHE_PATH": str(cache_dir / "ascend_cache"),
            "VLLM_CACHE_ROOT": str(cache_dir / "vllm_cache"),
            "TRITON_CACHE_DIR": str(cache_dir / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_dir / "inductor"),
            "TORCH_EXTENSIONS_DIR": str(cache_dir / "torch_ext"),
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        }
    )

    cg_sizes = cudagraph_sizes or [1, 2, 4, 8]
    comp_cfg = json.dumps({"mode": compilation_mode, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": cg_sizes})
    cmd = [
        sys.executable,
        "-m",
        "orsi_vllm_entrypoint",
        "--model",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp_size),
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--trust-remote-code",
        "--worker-extension-cls",
        "orsi_vllm_worker.RSIWorkerExtension",
        "--compilation-config",
        comp_cfg,
    ]
    add_cfg_dict: Dict[str, Any] = {}
    if enable_sleep_mode:
        cmd.append("--enable-sleep-mode")
        add_cfg_dict["weight_nz_mode"] = 0
    if safetensors_prefetch:
        cmd.extend(["--safetensors-load-strategy", "prefetch"])
    if enable_static_kernel:
        add_cfg_dict["ascend_compilation_config"] = {"enable_static_kernel": True}
    if add_cfg_dict:
        cmd.extend(["--additional-config", json.dumps(add_cfg_dict)])

    log_path = run_dir / log_name
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(run_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    lf.close()
    boot_s = wait_ready(port, proc, log_path, timeout_s=600.0)
    return proc, log_path, boot_s


def _is_triton_jit(fn_node: ast.AST) -> bool:
    for dec in getattr(fn_node, "decorator_list", []):
        src = ast.dump(dec)
        if "jit" in src or "triton" in src:
            return True
    return False


def build_tier1b_sampler_patch(orig_src: str) -> str:
    """Create a semantically identical modified version of apply_top_k_top_p.py (AST-resilient across vllm-ascend versions)."""
    tree = ast.parse(orig_src)
    lines = orig_src.splitlines()

    def _first_exec_stmt(fn: ast.FunctionDef) -> Optional[ast.stmt]:
        for stmt in fn.body:
            if isinstance(stmt, ast.Expr) and isinstance(getattr(stmt, "value", None), ast.Constant) and isinstance(stmt.value.value, str):
                continue
            return stmt
        return None

    candidates: List[Tuple[int, ast.FunctionDef]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not _is_triton_jit(node):
            pri = 0 if node.name == "apply_top_k_top_p" else (1 if ("top_k" in node.name or "apply" in node.name) else 3)
            candidates.append((pri, node))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and not _is_triton_jit(sub) and not sub.name.startswith("__"):
                    pri = 2 if ("top_k" in sub.name or "apply" in sub.name or "forward" in sub.name) else 4
                    candidates.append((pri, sub))
    if not candidates:
        raise ValueError("Cannot locate any non-triton Python function in apply_top_k_top_p.py")
    candidates.sort(key=lambda item: item[0])
    target_fn = candidates[0][1]
    stmt = _first_exec_stmt(target_fn)
    if stmt is None:
        raise ValueError(f"Empty function body in {target_fn.name}")
    stmt_line = lines[stmt.lineno - 1]
    indent = stmt_line[: len(stmt_line) - len(stmt_line.lstrip())]
    out = lines[: stmt.lineno - 1] + [f"{indent}_orsi_tier1b_fastpath = True"] + lines[stmt.lineno - 1 :]
    return "\n".join(out) + "\n"


def _replace_ascend_silu_forward_oot(orig_src: str, new_method_lines: List[str], prefix_code: str = "") -> str:
    """Replace AscendSiluAndMul.forward_oot via AST line spans so it works across vllm-ascend versions."""
    tree = ast.parse(orig_src)
    lines = orig_src.splitlines()
    target_cls = None
    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AscendSiluAndMul":
            target_cls = node
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward_oot":
                    target_fn = sub
                    break
            break
    if target_cls is None or target_fn is None or target_fn.end_lineno is None:
        raise ValueError("Cannot locate AscendSiluAndMul.forward_oot in activation.py")
    fn_start = target_fn.lineno - 1
    if target_fn.decorator_list:
        fn_start = min(fn_start, target_fn.decorator_list[0].lineno - 1)
    fn_end = target_fn.end_lineno
    cls_line = lines[target_cls.lineno - 1]
    cls_indent = cls_line[: len(cls_line) - len(cls_line.lstrip())]
    method_indent = cls_indent + "    "
    indented_method = [f"{method_indent}{ln}" if ln else "" for ln in new_method_lines]
    updated = lines[:fn_start] + indented_method + lines[fn_end:]
    if prefix_code:
        cls_start = target_cls.lineno - 1
        if target_cls.decorator_list:
            cls_start = min(cls_start, target_cls.decorator_list[0].lineno - 1)
        updated = updated[:cls_start] + prefix_code.strip().splitlines() + ["", ""] + updated[cls_start:]
    return "\n".join(updated) + "\n"


def build_tier2a_activation_pytorch_patch(orig_src: str) -> str:
    """Replace AscendSiluAndMul.forward_oot with an explicit PyTorch-NPU silu*gate rewrite."""
    method_lines = [
        "def forward_oot(self, x: torch.Tensor) -> torch.Tensor:",
        "    # [RedRSI Tier-2A Hot-Swap] in-graph PyTorch-NPU SiLU*Mul (recaptured into ACLGraph)",
        "    d = x.shape[-1] // 2",
        "    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]",
    ]
    return _replace_ascend_silu_forward_oot(orig_src, method_lines)


def build_tier2b_activation_triton_patch(orig_src: str) -> str:
    """Replace AscendSiluAndMul.forward_oot with a REAL @triton.jit Triton-Ascend kernel."""
    triton_kernel_code = '''
import triton
import triton.language as tl


@triton.jit
def _orsi_silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    d: tl.constexpr,
    stride_x_row,
    stride_out_row,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block = tl.program_id(1)
    if row_id >= n_rows:
        return
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < d
    row_x = x_ptr + row_id * stride_x_row
    a = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(row_x + d + offs, mask=mask, other=0.0).to(tl.float32)
    silu_a = a * tl.sigmoid(a)
    y = (silu_a * b).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row_id * stride_out_row + offs, y, mask=mask)
'''
    method_lines = [
        "def forward_oot(self, x: torch.Tensor) -> torch.Tensor:",
        "    # [RedRSI Tier-2B Hot-Swap] REAL Triton-Ascend fused SiLU*Mul kernel recaptured into ACLGraph",
        "    d = x.shape[-1] // 2",
        "    x_2d = x.reshape(-1, 2 * d).contiguous()",
        "    n_rows = x_2d.shape[0]",
        "    out_2d = torch.empty((n_rows, d), dtype=x.dtype, device=x.device)",
        "    block_d = 1024",
        "    grid = (n_rows, (d + block_d - 1) // block_d)",
        "    _orsi_silu_and_mul_kernel[grid](",
        "        x_2d,",
        "        out_2d,",
        "        n_rows,",
        "        d,",
        "        x_2d.stride(0),",
        "        out_2d.stride(0),",
        "        BLOCK_D=block_d,",
        "    )",
        "    return out_2d.reshape(*x.shape[:-1], d)",
    ]
    return _replace_ascend_silu_forward_oot(orig_src, method_lines, prefix_code=triton_kernel_code)


def run_phase_tier12(args: argparse.Namespace) -> Dict[str, Any]:
    spike_dir = pathlib.Path(args.spike_dir).resolve()
    work_root = pathlib.Path(args.work_root).resolve()
    cache_root = pathlib.Path(args.cache_root).resolve()
    run_dir = work_root / "run_tier12"
    cache_dir = cache_root / "cache_shared"
    token = secrets.token_hex(16)
    generation = secrets.token_hex(8)
    served_name = "qwen-spike"

    report: Dict[str, Any] = {"phase": "tier12", "model_path": args.model_path, "port": args.port}
    proc = None
    try:
        print(f"[Tier12] Launching live vLLM-Ascend on NPU {args.device0}, port {args.port} ...", flush=True)
        proc, log_path, boot_s = launch_server(
            spike_dir=spike_dir,
            run_dir=run_dir,
            cache_dir=cache_dir,
            model_path=args.model_path,
            served_name=served_name,
            port=args.port,
            tp_size=1,
            visible_devices=args.device0,
            token=token,
            generation=generation,
            enable_sleep_mode=args.enable_sleep_mode,
            enable_static_kernel=False,
            safetensors_prefetch=False,
            cudagraph_sizes=[1, 2, 4, 8],
            log_name="tier12_server.log",
        )
        boot_breakdown = parse_boot_log_breakdown(log_path)
        print(f"[Tier12] Server READY in {boot_s}s | breakdown={boot_breakdown}", flush=True)

        ping_res = http_json(args.port, "/orsi/control", {"action": "ping"}, token=token)
        worker0 = ping_res["results"][0]
        worker_pid = worker0["pid"]
        sched0 = http_json(args.port, "/orsi/control", {"action": "get_sched"}, token=token)
        ec_pid = sched0["results"][0]["pid"]
        targets = http_json(args.port, "/orsi/control", {"action": "inspect_targets"}, token=token)["results"][0]

        golden_texts, golden_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        report["baseline"] = {
            "boot_s": boot_s,
            "boot_breakdown": boot_breakdown,
            "worker_pid": worker_pid,
            "engine_core_pid": ec_pid,
            "runner_class": worker0.get("runner_class"),
            "graph_mode": worker0.get("graph_mode"),
            "graph_objects": worker0.get("graph_objects"),
            "initial_sched": sched0["results"][0],
            "relevant_modules": targets.get("relevant_modules"),
            "golden_eval_s": golden_s,
            "golden_preview": [g[:80] for g in golden_texts],
        }
        print(f"[Tier12] Baseline locked: worker_pid={worker_pid}, ec_pid={ec_pid}, runner={worker0.get('runner_class')}, graph_mode={worker0.get('graph_mode')}", flush=True)

        # ------------------------------------------------------------------
        # Tier-1A: Live EngineCore Scheduler Parameter Refresh (`hot_sched`)
        # ------------------------------------------------------------------
        print("[Tier-1A] Testing live EngineCore hot_sched (16/4096 -> 4/1024 -> 16/4096) ...", flush=True)
        t0 = time.monotonic()
        t1a_apply = http_json(
            args.port,
            "/orsi/control",
            {"action": "hot_sched", "updates": {"max_num_seqs": 4, "max_num_batched_tokens": 1024}},
            token=token,
        )
        t1a_apply_s = round(time.monotonic() - t0, 4)
        t1a_readback = http_json(args.port, "/orsi/control", {"action": "get_sched"}, token=token)["results"][0]
        # Run 6 concurrent requests (> max_num_seqs=4) to verify queueing works cleanly
        conc_prompts = GOLDEN_PROMPTS + GOLDEN_PROMPTS[:2]
        conc_texts, conc_s = query_completions(args.port, served_name, conc_prompts, temperature=0.0, max_tokens=32, concurrency=6)
        t1a_parity = compare_golden(golden_texts, conc_texts[: len(golden_texts)])
        # Restore baseline scheduler config
        t0 = time.monotonic()
        t1a_restore = http_json(
            args.port,
            "/orsi/control",
            {"action": "hot_sched", "updates": {"max_num_seqs": 16, "max_num_batched_tokens": 4096}},
            token=token,
        )
        t1a_restore_s = round(time.monotonic() - t0, 4)
        ping_after_1a = http_json(args.port, "/orsi/control", {"action": "ping"}, token=token)["results"][0]
        report["tier1a_hot_sched"] = {
            "ok": bool(t1a_apply.get("ok"))
            and t1a_readback.get("max_num_seqs") == 4
            and t1a_readback.get("max_num_running_reqs") == 4
            and t1a_readback.get("max_num_batched_tokens") == 1024
            and t1a_readback.get("max_num_scheduled_tokens") == 1024
            and t1a_readback.get("pid") == ec_pid
            and ping_after_1a.get("pid") == worker_pid
            and t1a_parity["exact_match_all"],
            "apply_wall_s": t1a_apply_s,
            "restore_wall_s": t1a_restore_s,
            "ec_pid_unchanged": t1a_readback.get("pid") == ec_pid,
            "worker_pid_unchanged": ping_after_1a.get("pid") == worker_pid,
            "readback_after_update": t1a_readback,
            "concurrent_6req_s": conc_s,
            "lossless_parity": t1a_parity,
            "restore_ok": bool(t1a_restore.get("ok")),
        }
        print(f"[Tier-1A] Result: ok={report['tier1a_hot_sched']['ok']}, apply={t1a_apply_s}s, parity={t1a_parity['exact_match_all']}", flush=True)

        # ------------------------------------------------------------------
        # Tier-1B: Out-of-Graph Python Hot-Swap (apply_top_k_top_p, recapture=False)
        # ------------------------------------------------------------------
        print("[Tier-1B] Testing out-of-graph Python hot_code (apply_top_k_top_p, recapture=False) ...", flush=True)
        sampler_mod = "vllm_ascend.worker.v2.sample.apply_top_k_top_p"
        import importlib.util
        _spec_s = importlib.util.find_spec(sampler_mod)
        sampler_file = targets.get("relevant_modules", {}).get(sampler_mod) or (_spec_s.origin if _spec_s and _spec_s.origin else "")
        if not sampler_file:
            raise RuntimeError(f"Cannot locate source file for {sampler_mod}")
        orig_sampler_src = pathlib.Path(sampler_file).read_text(encoding="utf-8")
        new_sampler_src = build_tier1b_sampler_patch(orig_sampler_src)

        t0 = time.monotonic()
        t1b_apply = http_json(
            args.port,
            "/orsi/control",
            {
                "action": "hot_code",
                "modules": [{"module_name": sampler_mod, "original_source": orig_sampler_src, "new_source": new_sampler_src}],
                "recapture_decode_graph": False,
            },
            token=token,
        )["results"][0]
        t1b_apply_s = round(time.monotonic() - t0, 4)
        # Trigger both top_k/top_p sampling (forces apply_top_k_top_p execution) and greedy golden parity
        _, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS[:2], temperature=0.7, top_p=0.95, top_k=50, max_tokens=16)
        t1b_texts, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        t1b_stats = http_json(args.port, "/orsi/control", {"action": "get_stats"}, token=token)["results"][0]
        t1b_parity = compare_golden(golden_texts, t1b_texts)
        t0 = time.monotonic()
        t1b_revert = http_json(args.port, "/orsi/control", {"action": "revert"}, token=token)["results"][0]
        t1b_revert_s = round(time.monotonic() - t0, 4)
        t1b_post_rev_texts, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS[:2], temperature=0.0, max_tokens=32)
        t1b_rev_parity = compare_golden(golden_texts[:2], t1b_post_rev_texts)
        call_sum_1b = sum(int(v) for v in (t1b_stats.get("call_counts") or {}).values())
        report["tier1b_hot_code_out_of_graph"] = {
            "ok": bool(t1b_apply.get("ok"))
            and (not t1b_apply.get("graph_recaptured"))
            and t1b_apply.get("pid") == worker_pid
            and call_sum_1b > 0
            and t1b_parity["exact_match_all"]
            and bool(t1b_revert.get("ok"))
            and t1b_rev_parity["exact_match_all"],
            "module": sampler_mod,
            "apply_wall_s": t1b_apply_s,
            "revert_wall_s": t1b_revert_s,
            "worker_pid_unchanged": t1b_apply.get("pid") == worker_pid,
            "graph_recaptured": t1b_apply.get("graph_recaptured"),
            "rebound_symbols": t1b_apply.get("rebound_symbols"),
            "call_counts": t1b_stats.get("call_counts"),
            "lossless_parity": t1b_parity,
            "revert_ok": t1b_revert.get("ok"),
            "post_revert_parity": t1b_rev_parity,
        }
        print(f"[Tier-1B] Result: ok={report['tier1b_hot_code_out_of_graph']['ok']}, apply={t1b_apply_s}s, calls={t1b_stats.get('call_counts')}", flush=True)

        # ------------------------------------------------------------------
        # Tier-2A: In-Graph PyTorch-NPU Hot-Swap + ACLGraph Pool Rebuild & Recapture
        # ------------------------------------------------------------------
        print("[Tier-2A] Testing in-graph AscendSiluAndMul PyTorch-NPU hot_code + ACLGraph recapture ...", flush=True)
        act_mod = "vllm_ascend.ops.activation"
        import importlib.util
        _spec_a = importlib.util.find_spec(act_mod)
        act_file = targets.get("relevant_modules", {}).get(act_mod) or (_spec_a.origin if _spec_a and _spec_a.origin else "")
        if not act_file:
            raise RuntimeError(f"Cannot locate source file for {act_mod}")
        orig_act_src = pathlib.Path(act_file).read_text(encoding="utf-8")
        new_act_pt_src = build_tier2a_activation_pytorch_patch(orig_act_src)

        t0 = time.monotonic()
        t2a_apply = http_json(
            args.port,
            "/orsi/control",
            {
                "action": "hot_code",
                "modules": [{"module_name": act_mod, "original_source": orig_act_src, "new_source": new_act_pt_src}],
                "recapture_decode_graph": True,
                "rpc_timeout": 180.0,
            },
            token=token,
            timeout=200.0,
        )["results"][0]
        t2a_apply_s = round(time.monotonic() - t0, 4)
        t2a_texts, t2a_eval_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        t2a_stats = http_json(args.port, "/orsi/control", {"action": "get_stats"}, token=token)["results"][0]
        t2a_parity = compare_golden(golden_texts, t2a_texts)
        t0 = time.monotonic()
        t2a_revert = http_json(args.port, "/orsi/control", {"action": "revert", "rpc_timeout": 180.0}, token=token, timeout=200.0)["results"][0]
        t2a_revert_s = round(time.monotonic() - t0, 4)
        t2a_post_rev_texts, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        t2a_rev_parity = compare_golden(golden_texts, t2a_post_rev_texts)
        call_sum_2a = sum(int(v) for v in (t2a_stats.get("call_counts") or {}).values())
        report["tier2a_in_graph_pytorch_aclgraph"] = {
            "ok": bool(t2a_apply.get("ok"))
            and bool(t2a_apply.get("graph_recaptured"))
            and bool((t2a_apply.get("graph_diag") or {}).get("pool_renewed"))
            and t2a_apply.get("pid") == worker_pid
            and call_sum_2a > 0
            and bool(t2a_revert.get("ok"))
            and t2a_rev_parity["exact_match_all"],
            "module": act_mod,
            "apply_wall_s": t2a_apply_s,
            "revert_wall_s": t2a_revert_s,
            "worker_pid_unchanged": t2a_apply.get("pid") == worker_pid,
            "graph_recaptured": t2a_apply.get("graph_recaptured"),
            "graph_stages": t2a_apply.get("graph_stages_recaptured"),
            "graph_diag": t2a_apply.get("graph_diag"),
            "rebound_symbols": t2a_apply.get("rebound_symbols"),
            "rebound_custom_op_instances": t2a_apply.get("rebound_custom_op_instances"),
            "call_counts_capture": t2a_apply.get("call_counts_after_apply"),
            "call_counts_total": t2a_stats.get("call_counts"),
            "eval_s": t2a_eval_s,
            "lossless_parity": t2a_parity,
            "revert_ok": t2a_revert.get("ok"),
            "revert_graph_diag": t2a_revert.get("graph_diag"),
            "post_revert_parity": t2a_rev_parity,
            "error": t2a_apply.get("error"),
            "traceback": t2a_apply.get("traceback"),
        }
        print(
            f"[Tier-2A] Result: ok={report['tier2a_in_graph_pytorch_aclgraph']['ok']}, "
            f"apply={t2a_apply_s}s, revert={t2a_revert_s}s, "
            f"diag={t2a_apply.get('graph_diag')}, calls={t2a_stats.get('call_counts')}, "
            f"exact={t2a_parity['exact_matches']}/{t2a_parity['total']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Tier-2B: In-Graph REAL @triton.jit Triton-Ascend Kernel + ACLGraph Recapture
        # ------------------------------------------------------------------
        print("[Tier-2B] Testing in-graph REAL @triton.jit Triton-Ascend kernel hot_code + ACLGraph recapture ...", flush=True)
        new_act_triton_src = build_tier2b_activation_triton_patch(orig_act_src)
        t0 = time.monotonic()
        t2b_apply = http_json(
            args.port,
            "/orsi/control",
            {
                "action": "hot_code",
                "modules": [{"module_name": act_mod, "original_source": orig_act_src, "new_source": new_act_triton_src}],
                "recapture_decode_graph": True,
                "rpc_timeout": 180.0,
            },
            token=token,
            timeout=200.0,
        )["results"][0]
        t2b_apply_s = round(time.monotonic() - t0, 4)
        if t2b_apply.get("ok"):
            t2b_texts, t2b_eval_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
            t2b_stats = http_json(args.port, "/orsi/control", {"action": "get_stats"}, token=token)["results"][0]
            t2b_parity = compare_golden(golden_texts, t2b_texts)
            t0 = time.monotonic()
            t2b_revert = http_json(args.port, "/orsi/control", {"action": "revert", "rpc_timeout": 180.0}, token=token, timeout=200.0)["results"][0]
            t2b_revert_s = round(time.monotonic() - t0, 4)
            t2b_post_rev_texts, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
            t2b_rev_parity = compare_golden(golden_texts, t2b_post_rev_texts)
        else:
            t2b_eval_s = 0.0
            t2b_stats = {}
            t2b_parity = {"exact_match_all": False}
            t2b_revert = {"ok": False}
            t2b_revert_s = 0.0
            t2b_rev_parity = {"exact_match_all": False}
        call_sum_2b = sum(int(v) for v in (t2b_stats.get("call_counts") or {}).values())
        report["tier2b_in_graph_triton_ascend_aclgraph"] = {
            "ok": bool(t2b_apply.get("ok"))
            and bool(t2b_apply.get("graph_recaptured"))
            and bool((t2b_apply.get("graph_diag") or {}).get("pool_renewed"))
            and t2b_apply.get("pid") == worker_pid
            and call_sum_2b > 0
            and bool(t2b_revert.get("ok"))
            and t2b_rev_parity["exact_match_all"],
            "module": act_mod,
            "apply_wall_s": t2b_apply_s,
            "revert_wall_s": t2b_revert_s,
            "worker_pid_unchanged": t2b_apply.get("pid") == worker_pid,
            "graph_recaptured": t2b_apply.get("graph_recaptured"),
            "graph_diag": t2b_apply.get("graph_diag"),
            "rebound_symbols": t2b_apply.get("rebound_symbols"),
            "rebound_custom_op_instances": t2b_apply.get("rebound_custom_op_instances"),
            "call_counts_capture": t2b_apply.get("call_counts_after_apply"),
            "call_counts_total": t2b_stats.get("call_counts"),
            "eval_s": t2b_eval_s,
            "lossless_parity": t2b_parity,
            "revert_ok": t2b_revert.get("ok"),
            "revert_graph_diag": t2b_revert.get("graph_diag"),
            "post_revert_parity": t2b_rev_parity,
            "error": t2b_apply.get("error"),
            "traceback": t2b_apply.get("traceback"),
        }
        print(
            f"[Tier-2B] Result: ok={report['tier2b_in_graph_triton_ascend_aclgraph']['ok']}, "
            f"apply={t2b_apply_s}s, revert={t2b_revert_s}s, "
            f"calls={t2b_stats.get('call_counts')}, exact={t2b_parity.get('exact_matches')}/{t2b_parity.get('total')}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Tier-3B Bonus: torch_npu IPC Handle Probe + Sleep(1)/WakeUp Timing
        # ------------------------------------------------------------------
        print("[Tier-3B] Probing torch_npu IPC support & SleepWakeupManager ...", flush=True)
        ipc_res = http_json(args.port, "/orsi/control", {"action": "probe_ipc"}, token=token)["results"][0]
        sleep_info: Dict[str, Any] = {"enabled": bool(args.enable_sleep_mode)}
        if args.enable_sleep_mode:
            try:
                t0 = time.monotonic()
                http_json(args.port, "/orsi/control", {"action": "sleep", "level": 1, "mode": "abort"}, token=token, timeout=180.0)
                sleep_s = round(time.monotonic() - t0, 3)
                is_slp = http_json(args.port, "/orsi/control", {"action": "is_sleeping"}, token=token)
                t0 = time.monotonic()
                http_json(args.port, "/orsi/control", {"action": "wake_up"}, token=token, timeout=240.0)
                wake_s = round(time.monotonic() - t0, 3)
                wake_texts, _ = query_completions(args.port, served_name, GOLDEN_PROMPTS[:2], temperature=0.0, max_tokens=32)
                wake_parity = compare_golden(golden_texts[:2], wake_texts)
                sleep_info.update(
                    {
                        "ok": wake_parity["exact_match_all"],
                        "sleep_level1_s": sleep_s,
                        "is_sleeping_check": is_slp,
                        "wake_up_s": wake_s,
                        "post_wakeup_parity": wake_parity,
                    }
                )
            except Exception as exc:
                sleep_info["ok"] = False
                sleep_info["error"] = f"{type(exc).__name__}: {exc}"
        report["tier3b_ipc_and_sleep_wakeup"] = {
            "ipc_probe": ipc_res,
            "sleep_wakeup": sleep_info,
        }
        print(f"[Tier-3B] IPC={ipc_res} | SleepWakeup={sleep_info}", flush=True)
    finally:
        stop_proc(proc)

    out_path = pathlib.Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Tier12] Saved report -> {out_path}", flush=True)
    return report


def run_phase_tier3(args: argparse.Namespace) -> Dict[str, Any]:
    spike_dir = pathlib.Path(args.spike_dir).resolve()
    work_root = pathlib.Path(args.work_root).resolve()
    cache_root = pathlib.Path(args.cache_root).resolve()
    served_name = "qwen-spike"
    report: Dict[str, Any] = {"phase": "tier3", "model_path": args.model_path, "port": args.port}

    # 1) Cold Baseline: NFS model + fresh empty compile caches (TP=1)
    cold_run = work_root / "tier3_cold_nfs"
    cold_cache = cache_root / "tier3_cache_cold"
    if cold_cache.exists():
        shutil.rmtree(cold_cache, ignore_errors=True)
    proc = None
    golden_texts: List[str] = []
    try:
        print("[Tier-3 Cold] Launching COLD baseline from NFS with empty compile caches (TP=1) ...", flush=True)
        token = secrets.token_hex(16)
        gen = secrets.token_hex(8)
        proc, log_p, cold_boot_s = launch_server(
            spike_dir=spike_dir,
            run_dir=cold_run,
            cache_dir=cold_cache,
            model_path=args.model_path,
            served_name=served_name,
            port=args.port,
            tp_size=1,
            visible_devices=args.device0,
            token=token,
            generation=gen,
            enable_sleep_mode=False,
            enable_static_kernel=args.enable_static_kernel,
            safetensors_prefetch=False,
            cudagraph_sizes=[1, 2, 4, 8],
            log_name="cold_nfs_tp1.log",
        )
        ping = http_json(args.port, "/orsi/control", {"action": "ping"}, token=token)["results"][0]
        golden_texts, eval_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        report["cold_nfs_tp1"] = {
            "boot_s": cold_boot_s,
            "worker_pid": ping["pid"],
            "breakdown": parse_boot_log_breakdown(log_p),
            "first_eval_s": eval_s,
        }
        print(f"[Tier-3 Cold] READY in {cold_boot_s}s | breakdown={report['cold_nfs_tp1']['breakdown']}", flush=True)
    finally:
        stop_proc(proc)
        proc = None

    # 2) Stage weights once into /dev/shm tmpfs (Zero-Disk-I/O resident RAM weight cache)
    shm_model_dir = work_root / "shm_models" / pathlib.Path(args.model_path).name
    t_stage0 = time.monotonic()
    if not (shm_model_dir / "config.json").is_file():
        print(f"[Tier-3 Stage] Copying {args.model_path} -> {shm_model_dir} (tmpfs RAM) ...", flush=True)
        shm_model_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(args.model_path, shm_model_dir, dirs_exist_ok=True)
    stage_s = round(time.monotonic() - t_stage0, 3)
    report["shm_stage"] = {"path": str(shm_model_dir), "stage_s": stage_s}

    # Persistent cache dir initialized from cold run (keeps CANN / Triton / vLLM compile caches)
    persist_cache = cache_root / "tier3_cache_persist"
    if persist_cache.exists():
        shutil.rmtree(persist_cache, ignore_errors=True)
    shutil.copytree(cold_cache, persist_cache, dirs_exist_ok=True)

    # 3) Tier-3A-1: Same-Topology TP=1 Fast Restart (Zero Disk I/O + Persistent Cache + prefetch)
    t3_tp1_run = work_root / "tier3_cached_tp1"
    try:
        print("[Tier-3A-1] Launching CACHED fast restart (TP=1, /dev/shm + persistent compile cache + prefetch) ...", flush=True)
        token = secrets.token_hex(16)
        gen = secrets.token_hex(8)
        proc, log_p, t3_tp1_boot_s = launch_server(
            spike_dir=spike_dir,
            run_dir=t3_tp1_run,
            cache_dir=persist_cache,
            model_path=str(shm_model_dir),
            served_name=served_name,
            port=args.port,
            tp_size=1,
            visible_devices=args.device0,
            token=token,
            generation=gen,
            enable_sleep_mode=False,
            enable_static_kernel=args.enable_static_kernel,
            safetensors_prefetch=True,
            cudagraph_sizes=[1, 2, 4, 8],
            log_name="cached_shm_tp1.log",
        )
        ping = http_json(args.port, "/orsi/control", {"action": "ping"}, token=token)["results"][0]
        texts, eval_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
        parity = compare_golden(golden_texts, texts)
        report["tier3_cached_shm_tp1"] = {
            "ok": parity["exact_match_all"],
            "boot_s": t3_tp1_boot_s,
            "worker_pid": ping["pid"],
            "new_process_verified": ping["pid"] != report["cold_nfs_tp1"]["worker_pid"],
            "speedup_vs_cold": round(report["cold_nfs_tp1"]["boot_s"] / max(0.1, t3_tp1_boot_s), 2),
            "breakdown": parse_boot_log_breakdown(log_p),
            "first_eval_s": eval_s,
            "lossless_parity": parity,
        }
        print(
            f"[Tier-3A-1] READY in {t3_tp1_boot_s}s (speedup={report['tier3_cached_shm_tp1']['speedup_vs_cold']}x vs cold {report['cold_nfs_tp1']['boot_s']}s) | parity={parity['exact_match_all']}",
            flush=True,
        )
    finally:
        stop_proc(proc)
        proc = None

    # 4) Tier-3A-2: Topology Change Fast Restart (TP=1 -> TP=2 on 2x Ascend950DT)
    if args.devices_tp2:
        t3_tp2_run = work_root / "tier3_cached_tp2"
        try:
            print(f"[Tier-3A-2] Launching TOPOLOGY CHANGE fast restart (TP=1 -> TP=2 on NPUs {args.devices_tp2}, /dev/shm + persistent cache) ...", flush=True)
            token = secrets.token_hex(16)
            gen = secrets.token_hex(8)
            proc, log_p, t3_tp2_boot_s = launch_server(
                spike_dir=spike_dir,
                run_dir=t3_tp2_run,
                cache_dir=persist_cache,
                model_path=str(shm_model_dir),
                served_name=served_name,
                port=args.port,
                tp_size=2,
                visible_devices=args.devices_tp2,
                token=token,
                generation=gen,
                enable_sleep_mode=False,
                enable_static_kernel=args.enable_static_kernel,
                safetensors_prefetch=True,
                cudagraph_sizes=[1, 2, 4, 8],
                log_name="cached_shm_tp2.log",
            )
            pings = http_json(args.port, "/orsi/control", {"action": "ping"}, token=token)["results"]
            texts, eval_s = query_completions(args.port, served_name, GOLDEN_PROMPTS, temperature=0.0, max_tokens=32)
            parity = compare_golden(golden_texts, texts)
            report["tier3_cached_shm_tp2_topology_change"] = {
                "ok": len(pings) == 2 and parity["exact_match_all"],
                "boot_s": t3_tp2_boot_s,
                "worker_pids": [w["pid"] for w in pings],
                "tp_size": pings[0].get("tensor_parallel_size") if pings else 0,
                "breakdown": parse_boot_log_breakdown(log_p),
                "first_eval_s": eval_s,
                "lossless_parity": parity,
            }
            print(
                f"[Tier-3A-2] TP=2 READY in {t3_tp2_boot_s}s | workers={len(pings)} | parity={parity['exact_matches']}/{parity['total']}",
                flush=True,
            )
        finally:
            stop_proc(proc)
            proc = None

    out_path = pathlib.Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Tier3] Saved report -> {out_path}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="vLLM-Ascend 3-Tier Hot-Swap Verification")
    p.add_argument("--phase", choices=["tier12", "tier3", "all"], required=True)
    p.add_argument("--model-path", default=os.environ.get("MODEL_PATH", "/mnt/weight/Qwen2.5-7B-Instruct"))
    p.add_argument("--spike-dir", default=str(pathlib.Path(__file__).resolve().parent))
    p.add_argument("--work-root", default="/tmp/vllm_ascend_hotswap_work")
    p.add_argument("--cache-root", default="/tmp/vllm_ascend_hotswap_cache")
    p.add_argument("--port", type=int, default=31888)
    p.add_argument("--device0", default="0")
    p.add_argument("--devices-tp2", default="")
    p.add_argument("--enable-sleep-mode", action="store_true", default=False)
    p.add_argument("--enable-static-kernel", action="store_true", default=False)
    p.add_argument("--output-json", default="./results_tier12.json")
    args = p.parse_args()

    if args.phase == "tier12":
        run_phase_tier12(args)
    elif args.phase == "tier3":
        run_phase_tier3(args)
    else:
        r12 = run_phase_tier12(args)
        r3 = run_phase_tier3(args)
        out = pathlib.Path(args.output_json)
        out.write_text(json.dumps({"tier12": r12, "tier3": r3}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
