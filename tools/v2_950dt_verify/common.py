"""Shared host-side isolation and evidence helpers. No accelerator imports."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SUITE = "/suite/vllm-ascend-hotswap"
IMAGE = "rsinner-w30084193/vllm-ascend:0.34.0rc1-switch13"
EXTENSION = "vllm_ascend_hotswap.adapters.vllm_ascend.HybridRsiVllmExtension"
BOOT = """load_cann_environment() {
    local script
    for script in /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/cann-*/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "$script" ]]; then
            source "$script"
            return $?
        fi
    done
    echo "CANN set_env.sh missing" >&2
    return 1
}
load_cann_environment || exit 1
exec "$@"
"""
MARKER = """def build(deps):
    def identity(output, marker):
        marker.add_(1)
        return output
    return identity
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            if os.geteuid() == 0:
                os.fchown(f.fileno(), path.parent.stat().st_uid, -1)
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()[:12]


def _check_output_retry(cmd, timeout, retries=3):
    for attempt in range(retries):
        try:
            return subprocess.check_output(cmd, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            if attempt + 1 >= retries:
                raise


def lease():
    name = os.environ.get("RSI_JOB", "")
    require(re.fullmatch(r"[\w.-]+", name), "set RSI_JOB to your active exclusive npu-lock lease name")
    status = _check_output_retry(["npu-lock", "status"], timeout=45, retries=3)
    active = [s for s in status.splitlines() if s.startswith("Active Lease")]
    require(
        len(active) == 1 and re.search(r"\s" + re.escape(name) + r" \(id=s00886374,", active[0]),
        "no matching active s00886374 lease",
    )
    ttl = re.search(r"expires_in\s*[:=]\s*([\d:hms]+)", active[0])
    if ttl:
        value = ttl[1]
        if re.fullmatch(r"\d+:\d{2}:\d{2}", value):
            seconds = sum(int(n) * scale for n, scale in zip(value.split(":"), (3600, 60, 1)))
        elif re.fullmatch(r"(?:\d+[hms])+", value):
            seconds = sum(
                int(n) * {"h": 3600, "m": 60, "s": 1}[unit]
                for n, unit in re.findall(r"(\d+)([hms])", value)
            )
        else:
            seconds = int(value)
        require(seconds > 90, "lease closing, reserve teardown time")
    return active[0]


def smi(cards):
    return {
        str(c): _check_output_retry(["npu-smi", "info", "-t", "proc-mem", "-i", str(c)], timeout=30, retries=3)
        for c in cards
    }


def idle(readings):
    require(
        readings
        and all(
            re.search(
                r"(?im)^\s*\|?\s*(?:No process in device\.|No running processes found in NPU[^|\n]*)\s*\|?\s*$",
                s,
            )
            and not re.search(r"(?i)(?:process\s*id|\bpid)\s*[:=]?\s*\d|error|failed|unsupported", s)
            for s in readings.values()
        ),
        "assigned devices busy or unreadable",
    )


def docker(name, cards, work, env, command, *, stage_b=False, image=IMAGE, model=None):
    visible = ",".join(map(str, cards))
    options = dict(
        ASCEND_VISIBLE_DEVICES=visible,
        ASCEND_RT_VISIBLE_DEVICES=visible,
        VAHS_ALLOWED_DEVICES=visible,
        RSI_ALLOWED_CARDS=visible,
        HCCL_DETERMINISTIC="true",
        LCCL_DETERMINISTIC="1",
        HF_HUB_OFFLINE=1,
        TRANSFORMERS_OFFLINE=1,
        PYTHONDONTWRITEBYTECODE=1,
        VLLM_USE_V2_MODEL_RUNNER=1,
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        MALLOC_ARENA_MAX=4,
        MALLOC_TRIM_THRESHOLD_=131072,
        MALLOC_MMAP_THRESHOLD_=131072,
        VLLM_CACHE_ROOT="/cache/vllm",
        TRITON_CACHE_DIR="/cache/triton",
        TORCHINDUCTOR_CACHE_DIR="/cache/inductor",
        ASCEND_CACHE_PATH="/cache/ascend",
        PYTHONPATH=SUITE,
        NO_PROXY="127.0.0.1,localhost",
        **env,
    )
    if not stage_b:
        options["PYTHONPATH"] += ":/suite/hotswap-bench"
    args = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--label",
        f"vahs.owner={name}",
        "--runtime=runc",
        "--init",
        "--privileged",
        "--cap-add=SYS_NICE",
        "--cap-add=IPC_LOCK",
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "nofile=65536:65536",
        "--network=host",
        "--ipc=private",
        "--shm-size=256g" if stage_b else "--shm-size=32g",
        "-w",
        "/work",
    ]
    if stage_b:
        args += ["-e", "OPEN_RSI_CONTROL_TOKEN", "-e", "VAHS_CONTROL_TOKEN"]
    args += [
        "--device=/dev/" + dev
        for dev in ["davinci_manager", "hisi_hdc", *(f"davinci{c}" for c in cards)]
    ]
    mounts = [f"{ROOT}:{SUITE}:ro", f"{work}:/work", f"{work}/cache:/cache"]
    if not stage_b:
        mounts += [
            f"{ROOT.parent}/hotswap-bench:/suite/hotswap-bench:ro",
            "/home/zhanglulin/w30084193/models:/models:ro",
        ]
    for p in (
        model if model else "/data/weight",
        "/usr/local/sbin",
        "/etc/hixlep",
        "/usr/local/Ascend/driver",
        "/usr/local/Ascend/firmware",
        "/usr/local/dcmi",
        "/usr/local/bin/npu-smi",
        "/etc/ascend_install.info",
    ):
        mounts.append(f"{p}:{p}:ro")
    for mount in mounts:
        args.extend(["-v", mount])
    for k, v in options.items():
        args.extend(["-e", f"{k}={v}"])
    return args + [image, "bash", "-c", BOOT, "vahs", *command]
