"""Host only. Run on blue-4-3 with RSI_JOB=RSI-1h-0925 after actual lock acquisition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import math
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify import common as host
from tools.v2_950dt_verify.run_stage_a import TRACKS
from tools.v2_950dt_verify.reuse import validated_copy, record_slot
from tools.dual4_ds41_rsi import ring_manager as rings

# A dependency owns its cards until docker wait AND removal complete.
SLOTS = [
    ("w1_q32_suite", 0, 1, 2, ("cold_norm",), ("08", "09", "03", "11", "13")),
    ("w2_q32_suite", 1, 1, 2, (), ("14", "15", "16", "17")),
    ("cold_norm", 2, 1, 2, (), ("09",)),
    ("cold_native", 3, 1, 3, (), ("02",)),
    ("w2_redrsi_plugin", 2, 2, 6, ("cold_norm", "cold_native"), ("18", "19")),
    ("cold_native_tp2", 4, 2, 6, (), ("10",)),
    ("w1_tp2_suite", 4, 2, 6, ("cold_native_tp2",), ("06", "07", "10", "11", "13", "14")),
    ("bench", 4, 2, 5, ("w1_tp2_suite",), ("20",)),
    ("lazy_q27", 0, 1, 1, ("w1_q32_suite",), ("05",)),
    ("lazy_q32", 1, 1, 2, ("w2_q32_suite",), ("05",)),
    ("soak", 6, 2, 6, ("native", "runtime"), ("12B",)),
    ("m3_rss10", 6, 2, 6, (), ("12A",)),
    ("native", 6, 1, 3, ("m3_rss10", "cold_native"), ("02",)),
    ("runtime", 7, 1, 4, ("m3_rss10",), ("03", "04", "18")),
]
RESERVE = 600
A_END = 25 * 60
B_END = 2850
LIMIT = 3000
MOD = "tools.v2_950dt_verify.live"


def lease_floor(runtime, minimum=0):
    return max(minimum, math.ceil(runtime) + RESERVE + 1)


def plan(root, campaign, *, wave_a_s=A_END, work_s=B_END, limit_s=LIMIT, min_lease=0):
    host.require(30 < wave_a_s < work_s < limit_s, "invalid campaign timing")
    root = root.resolve()
    build = root / "HW-01"
    native = build / "native"

    def cpu(name, script):
        return [
            "docker",
            "run",
            "--name",
            campaign + "-" + name,
            "--label",
            "vahs.campaign=" + campaign,
            "--network=none",
            "--ipc=private",
            "-v",
            f"{host.ROOT}:{host.SUITE}:ro",
            "-v",
            f"{native}:/native",
            "-v",
            f"{build}:/work",
            "-w",
            "/work",
            "-v",
            "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
            "-v",
            "/data/weight:/data/weight:ro",
            "-e",
            "ASCEND_RT_VISIBLE_DEVICES=",
            "-e",
            "VLLM_USE_V2_MODEL_RUNNER=1",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "PYTHONPATH=" + host.SUITE,
            host.IMAGE,
            "bash",
            "-c",
            host.BOOT,
            "preflight",
            "bash",
            "-ec",
            script,
        ]

    ds = [rings.plan(i, root / "rings", campaign=campaign) for i in range(2)]
    cpu_cmds = [
        cpu(
            "build",
            f"bash {host.SUITE}/va_ascendc_hotswap/build.sh /native && python3 -m tools.v2_950dt_verify.dso_budget",
        ),
        cpu("probe", "python3 -m tools.v2_950dt_verify.container_probe"),
    ]
    slots = {}
    for arm, first, width, track, after, ids in SLOTS:
        cards = list(range(first, first + width))
        work = root / arm
        name = campaign + "-" + arm
        numa = "0,1" if first < 4 else "2,3"
        port = 31870 + first
        env = dict(
            VAHS_ARM=arm,
            VAHS_CAMPAIGN_ARM=1,
            VLLM_HTTP_PORT=port,
            MASTER_PORT=32500 + first,
            VLLM_PORT=18100 + first,
            HCCL_IF_BASE_PORT=29000 + first * 64,
            OMP_NUM_THREADS=4,
            VAHS_ENABLE_CANN_ALLGATHER_GUARD=int(width > 1),
            VAHS_ENABLE_SCHED_HOOK=1,
            OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1,
            VAHS_POPULATE_BOOT_AOT=int(arm in ("w1_q32_suite", "w1_tp2_suite")),
            VAHS_CANN_VERSION=os.getenv("VAHS_CANN_VERSION", "9.3"),
        )
        if (width == 2 and arm != "soak") or arm in ("cold_native", "native"):
            env["VAHS_CAPTURE_SIZES"] = "1,2,4"
        if arm in ("cold_native_tp2", "w1_tp2_suite"):
            env["TASK_QUEUE_ENABLE"] = 0
        if arm in ("soak", "bench"):
            env.update(VAHS_ALLOW_FAULT_INJECT=1, HYBRIDRSI_ALLOW_FAULT_INJECT=1)
        if arm in ("w2_q32_suite", "w1_tp2_suite", "w2_redrsi_plugin"):
            env["VAHS_SHADOW_FACTORY"] = "tools.v2_950dt_verify.shadow_factory:build"
            env["VAHS_SHADOW_DEVICE"] = ",".join(map(str, cards))
        key = next(k for k in TRACKS if k.startswith(f"t{track}_"))
        command = ["python3", "-m", MOD, key, "sequence", arm]
        if arm == "w2_redrsi_plugin":
            command = [
                "bash",
                "-ec",
                f"mkdir /work/pkg; cp -R {host.SUITE}/vllm_ascend_hotswap {host.SUITE}/pyproject.toml {host.SUITE}/*.py /work/pkg/; python3 -m pip install --no-index --no-deps --no-build-isolation /work/pkg; exec python3 -m {MOD} {key} sequence {arm}",
            ]
        refs = {
            "w1_q32_suite": "cold_norm",
            "native": "cold_native",
            "w1_tp2_suite": "cold_native_tp2",
        }.get(arm)
        docker = host.docker(
            name,
            cards,
            work,
            env,
            command,
            campaign=campaign,
            numa=numa,
            native_dir=native
            if arm in ("native", "cold_native", "cold_native_tp2", "w1_tp2_suite")
            else None,
            mount_redrsi=arm == "w2_redrsi_plugin",
            references=root / refs if refs else None,
        )
        slots[arm] = dict(
            track=key,
            model=TRACKS[key][1],
            reference=refs,
            cards=cards,
            after=after,
            work=str(work),
            port=port,
            numa=numa,
            docker=docker,
            hw=ids,
        )

    def ancestors(arm, seen=()):
        host.require(arm not in seen, "slot dependency cycle")
        return {a for parent in slots[arm]["after"] for a in (parent, *ancestors(parent, (*seen, arm)))}

    for arm, slot in slots.items():
        cmd = slot["docker"]
        host.require(
            f"--cpunodebind={slot['numa']}" in cmd and f"VLLM_HTTP_PORT={slot['port']}" in cmd,
            "missing isolation",
        )
        for other, prior in slots.items():
            if arm != other and other not in ancestors(arm) and arm not in ancestors(other):
                host.require(
                    set(slot["cards"]).isdisjoint(prior["cards"]) and slot["port"] != prior["port"],
                    "overlap",
                )
    host.require(
        len(set(d["ports"]["http"] for d in ds)) == 2
        and sorted(c for d in ds for c in d["cards"]) == list(range(8)),
        "DS conflict",
    )
    for cmd in [*cpu_cmds, *(s["docker"] for s in slots.values()), *(d["docker"] for d in ds)]:
        host.require("vahs.campaign=" + campaign in cmd, "unowned command")
        for i, arg in enumerate(cmd):
            if arg == "-v":
                source, target, *mode = cmd[i + 1].split(":")
                host.require(
                    Path(source).is_absolute()
                    and Path(target).is_absolute()
                    and (mode == ["ro"] or Path(source).is_relative_to(root)),
                    "unsafe mount",
                )
    return dict(
        campaign=campaign,
        preflight=cpu_cmds,
        wave_a=slots,
        wave_b=ds,
        cutoffs_s=dict(wave_a=wave_a_s, work=work_s, teardown=limit_s),
        teardown="HW-21",
        reserve_s=RESERVE,
        min_lease_s=lease_floor(work_s, min_lease),
    )


def slot_passed(directory, arm):
    required = (arm, "restart") if arm == "runtime" else (arm,)
    if not directory.is_dir() or directory.is_symlink():
        return False
    for name in required:
        path = directory / (name + ".json")
        if not path.is_file() or path.is_symlink():
            return False
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(result, dict) or result.get("ok") is not True:
            return False
    return True


def reuse_slots(src, root, slots):
    return validated_copy(
        src,
        root,
        slots,
        json.loads((root / "revisions.json").read_text()),
        json.loads((root / "HW-01/environment.json").read_text()),
    )


def run(root, spec, *, reuse_refs=None, min_lease=0, wave_a_s=A_END, work_s=B_END, limit_s=LIMIT):
    start = time.monotonic()
    campaign = spec["campaign"]

    def left(end):
        seconds = start + end - time.monotonic()
        if seconds <= 0:
            raise TimeoutError(f"cutoff T+{end}s")
        return seconds

    def call(cmd, end, log):
        with log.open("wb") as f:
            env = dict(os.environ, VAHS_WORK_DEADLINE=str(start + work_s))
            proc = subprocess.Popen(
                cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env
            )
            try:
                if proc.wait(timeout=left(end)):
                    raise RuntimeError(f"failed, see {log}")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=2)

    def gate(end):
        host.lease(minimum=lease_floor(left(work_s)), budget=min(15, left(end)))
        left(end)

    def slot(arm):
        row = spec["wave_a"][arm]
        work = Path(row["work"])
        end = wave_a_s - 30
        host.idle(host.smi(row["cards"]))
        gate(end)
        cid = subprocess.check_output(row["docker"], text=True, timeout=min(left(end), 30)).strip()
        try:
            status = subprocess.check_output(
                ["docker", "wait", cid], text=True, timeout=left(end)
            ).strip()
            host.require(status == "0", f"{arm} exited {status}")
            host.require(slot_passed(work, arm), f"{arm} missing or failed result")
            record_slot(work, arm, row)
        finally:
            host.retire(cid, work / "worker_tail.log")

    errors = {}
    build = root / "HW-01"
    (build / "native").mkdir(parents=True)
    for s in spec["wave_a"].values():
        (Path(s["work"]) / "cache").mkdir(parents=True)
    skipped_refs = set()
    host.atomic(root / "plan.json", spec)
    os.environ["VAHS_CAMPAIGN"] = campaign

    def interrupted(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        host.preflight_campaign(build, min_lease=lease_floor(left(work_s), min_lease))
        if reuse_refs:
            skipped_refs = reuse_slots(Path(reuse_refs), root, spec["wave_a"])
            host.atomic(root / "reuse.json", dict(source=str(reuse_refs), slots=sorted(skipped_refs)))
        for ring in spec["wave_b"]:
            host.atomic(build / (ring["ring"] + ".json"), ring["flags"])
        if not reuse_refs:
            with ThreadPoolExecutor(2) as pool:
                jobs = [
                    pool.submit(call, cmd, 90, build / f"cpu-{i}.log")
                    for i, cmd in enumerate(spec["preflight"])
                ]
                for job in jobs:
                    job.result()
            for cid in host.campaign_ids(campaign):
                host.retire(cid, build / (cid + ".log"))
        from concurrent.futures import wait, FIRST_COMPLETED

        pending = {k: v for k, v in spec["wave_a"].items() if k not in skipped_refs}
        with ThreadPoolExecutor(5) as pool:
            running = {}
            while pending or running:
                for arm, row in list(pending.items()):
                    if not set(row["after"]).intersection(set(running.values()) | pending.keys()):
                        # Card ownership serializes unrelated checks. Only a
                        # failed numerical producer invalidates its consumers.
                        if row["reference"] in errors:
                            errors[arm] = "failed dependency"
                        else:
                            running[pool.submit(slot, arm)] = arm
                        pending.pop(arm)
                for job in wait(running, return_when=FIRST_COMPLETED).done:
                    arm = running.pop(job)
                    if job.exception():
                        errors[arm] = repr(job.exception())
                    host.atomic(
                        root / "progress.json",
                        dict(errors=errors, remaining=sorted([*pending, *running.values()])),
                    )
        host.idle(host.smi(range(8)))
        gate(work_s)
        args = ["--out", str(root / "rings"), "--ring", "both"]
        call([sys.executable, str(Path(rings.__file__)), "start", *args], work_s, root / "boot.log")
        gate(work_s)
        call(
            [
                sys.executable,
                str(Path(rings.__file__).with_name("run_ds_hw.py")),
                *args,
                "--deadline",
                str(start + work_s),
            ],
            work_s,
            root / "ds.log",
        )
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (root / "rings").mkdir(exist_ok=True)
        (root / "rings" / "STOP_REQUESTED").touch()
        host.atomic(root / "errors.json", errors)
        try:
            host.seal_campaign(root, campaign)
        finally:
            signal.signal(signal.SIGTERM, previous)
    host.require(not errors and time.monotonic() - start <= limit_s, f"incomplete campaign {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lease-minutes", type=int, help="lease window, including the recovery reserve")
    parser.add_argument("--reuse-refs", type=Path, default=None)
    parser.add_argument("--min-lease-s", type=int, default=0)
    parser.add_argument("--wave-a-s", type=int)
    parser.add_argument("--work-s", type=int)
    parser.add_argument("--limit-s", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("live run requires a fresh --out")
    root = (args.out or Path("/data/vahs-dry-run")).resolve()
    window = args.lease_minutes * 60 if args.lease_minutes is not None else None
    if args.limit_s is None:
        args.limit_s = (
            window if window is not None else (args.work_s + 150 if args.work_s is not None else LIMIT)
        )
    if args.work_s is None:
        args.work_s = args.limit_s - (RESERVE + 1 if window is not None else 150)
    if args.wave_a_s is None:
        args.wave_a_s = A_END if args.work_s == B_END else int(args.work_s * 0.65)
    spec = plan(
        root,
        "vahs-" + uuid.uuid4().hex[:12],
        wave_a_s=args.wave_a_s,
        work_s=args.work_s,
        limit_s=args.limit_s,
        min_lease=args.min_lease_s,
    )
    if window is not None:
        host.require(spec["min_lease_s"] <= window and args.limit_s <= window, "lease window too short")
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, **spec)))
        return
    import re

    host.require(
        bool(re.fullmatch(r"RSI(?:-[\w.-]+)?", os.getenv("RSI_JOB", ""))), "expected RSI_JOB=RSI-* lease"
    )
    host.lease(minimum=spec["min_lease_s"])
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=False)
    run(
        root,
        spec,
        reuse_refs=args.reuse_refs,
        min_lease=args.min_lease_s,
        wave_a_s=args.wave_a_s,
        work_s=args.work_s,
        limit_s=args.limit_s,
    )


if __name__ == "__main__":
    main()
