"""Shared host-side isolation and evidence helpers. No accelerator imports."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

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


def _check_output_retry(cmd, timeout, retries=3, *, budget=None):
    deadline = time.monotonic() + budget if budget is not None else None
    for attempt in range(retries):
        try:
            remaining = timeout if deadline is None else min(timeout, deadline - time.monotonic())
            if remaining <= 0:
                raise subprocess.TimeoutExpired(cmd, budget)
            return subprocess.check_output(cmd, text=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            if attempt + 1 >= retries:
                raise


def lease(*, minimum=90, budget=15):
    if os.getenv("VAHS_WORK_DEADLINE"):
        import math
        remaining=float(os.environ["VAHS_WORK_DEADLINE"])-time.monotonic()
        require(remaining>0,"campaign work cutoff")
        budget=min(budget,remaining)
        minimum=max(minimum,math.ceil(remaining)+601)
    name = os.environ.get("RSI_JOB", "")
    require(re.fullmatch(r"[\w.-]+", name), "set RSI_JOB to your active exclusive npu-lock lease name")
    status = _check_output_retry(["npu-lock", "status"], timeout=5, retries=3, budget=min(15, budget))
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
        require(seconds > 90 and seconds >= minimum, "lease closing, reserve teardown time")
    elif minimum > 90:
        raise RuntimeError("missing expires_in")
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


def docker(name, cards, work, env, command, *, stage_b=False, image=IMAGE, model=None, campaign=None, native_dir=None, mount_redrsi=False, numa=None, references=None):
    visible = ",".join(map(str, cards))
    env = dict(env)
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
        ACLNN_CACHE_LIMIT=env.pop("ACLNN_CACHE_LIMIT", "1024"),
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
    if campaign:
        args += ["--label", f"vahs.campaign={campaign}"]
    if native_dir:
        mounts.append(f"{native_dir}:/native:ro")
    if references:
        mounts.append(f"{references}:/references:ro")
    if mount_redrsi:
        mounts.append(f"{ROOT.parent}/RedRSI-Serve:/suite/redrsi-serve:ro")
    if numa:
        command = ["numactl", f"--cpunodebind={numa}", f"--interleave={numa}", *command]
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


FROZEN = {
    "vllm_entrypoint.py": "c82585e01efa",
    "runtime/hotswap.py": "d88cd297e5f0",
    "runtime/workspace.py": "c6f83e83d210",
    "runtime/lifecycle.py": "66641e750136",
}


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revisions():
    red = ROOT.parent / "RedRSI-Serve/redrsi_serve"
    hsb = ROOT.parent / "hotswap-bench"
    frozen = {name: file_sha(red/name) for name in FROZEN}
    catalog = json.loads((hsb/"catalog.json").read_text())
    members = {name:file_sha(hsb/name) for name in catalog}
    require(len(members)==31 and members==catalog and
            file_sha(hsb/"catalog.json")=="762883688c72a95a4df2ea6154837a90ae088c0ca5de2341c298f8b46c60a524"
            and file_sha(hsb/"catalog_v3.json")=="ba7e291867365dd13c613d2763b0ed3bbbb6d29d32812649907238aab896a3d1","HSB catalog drift")
    require(all(frozen[k].startswith(v) for k,v in FROZEN.items()),"RedRSI content drift")
    refs = subprocess.check_output(["git","-C",str(ROOT),"rev-parse","main","HEAD"],text=True,timeout=5).split()
    return dict(main=refs[0],head=refs[1],hsb=members,redrsi=frozen)


def preflight_campaign(out, cards=range(8), *, min_lease=3000):
    from tools.dual4_ds41_rsi.ring_manager import numa_kib
    require(bool(re.fullmatch(r"RSI(?:-[\w.-]+)?", os.getenv("RSI_JOB", ""))), "expected RSI_JOB=RSI-* lease")
    active = lease(minimum=min_lease)
    atomic(out.parent/"revisions.json",revisions())
    readings = smi(cards)
    idle(readings)
    mem = Path("/proc/meminfo").read_text()
    available=int(mem.split("MemAvailable:")[1].split()[0])
    free=[sum(numa_kib(Path(f"/sys/devices/system/node/node{i}/meminfo").read_text())
              for i in pair) for pair in ((0,1),(2,3))]
    require(available>=450*2**20 and min(free)>=220*2**20,"insufficient host/NUMA RAM")
    image = subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",IMAGE],text=True,timeout=10).strip()
    atomic(out/"environment.json",dict(lease=active,smi=readings,image_digest=image,
           meminfo=mem,numa_available_kib=free,host=os.uname().nodename))


def campaign_ids(campaign):
    require(bool(re.fullmatch(r"vahs-[a-f0-9]{12}",campaign)), "invalid cleanup label")
    return subprocess.check_output(["docker","ps","-aq","--filter","label=vahs.campaign="+campaign],text=True,timeout=8).split()


def retire(cid, log):
    try:
        subprocess.run(["docker","stop","-t","15",cid],timeout=20,check=True,stdout=subprocess.DEVNULL)
    finally:
        try:
            with log.open("wb") as f:
                subprocess.run(["docker","logs","--tail","300",cid],stdout=f,stderr=f,timeout=5)
        finally:
            subprocess.run(["docker","rm","-f",cid],timeout=10,check=True,stdout=subprocess.DEVNULL)


def seal_campaign(out, campaign, cards=range(8)):
    from concurrent.futures import ThreadPoolExecutor
    import time
    seal = dict(campaign=campaign,errors=[],time=time.time())
    def attempt(key,fn):
        try:
            seal[key] = fn()
        except Exception as exc:
            seal["errors"].append(f"{key}: {exc}")
    def cleanup():
        cids = campaign_ids(campaign)
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(lambda cid: retire(cid,out/(cid+"_worker_tail.log")),cids))
        require(not campaign_ids(campaign),"campaign containers remain")
        return cids
    attempt("removed",cleanup)
    for token in (out/"rings").glob("*.token"):
        token.unlink(missing_ok=True)
    attempt("smi",lambda:smi(cards))
    attempt("idle",lambda:idle(seal["smi"]) or True)
    attempt("revisions_unchanged",lambda:require(revisions()==json.loads((out/"revisions.json").read_text()),"frozen revision drift") or True)
    attempt("lease",lease)
    seal["ok"]=not seal["errors"]
    atomic(out/"lease_and_teardown.json",seal)
    def manifest(root):
        with (root/"SHA256SUMS").open("w") as f:
            for path in sorted(root.rglob("*")):
                if path.is_symlink() or not path.is_file() or path==root/"SHA256SUMS" or "cache" in path.relative_to(root).parts or path.suffix==".token":
                    continue
                f.write(f"{file_sha(path)}  {path.relative_to(root)}\n")
    for path in sorted(out.rglob("HW-*"),key=lambda p:-len(p.parts)):
        if path.is_dir():
            manifest(path)
    manifest(out)
    require(seal["ok"],str(seal["errors"]))
