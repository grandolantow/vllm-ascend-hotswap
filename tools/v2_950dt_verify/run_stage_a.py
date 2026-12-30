"""Launch one isolated live track under an existing exclusive RSI_JOB lease."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify.common import IMAGE, atomic, docker, idle, lease, require, smi

BF16 = "/models/Qwen3.8-27B"
W8 = "/data/weight/z00963898/Qwen3-32B-W8A8"
SMALL = "/data/weight/Qwen3.5-4B"
TRACKS = {
    "t1_lazy_plan_ab": ([0], BF16, ["vanilla", "reference0", "lazy"], [2, 3, 5, 12, 13]),
    "t2_w8a8_rmsnorm": ([1], W8, ["reference3", "cold_norm", "norm"], [6, 8, 12]),
    "t3_ascendc_so": ([2], BF16, ["reference0", "cold_native", "native"], [3, 7, 17]),
    "t4_l3_l4_escaped": ([3], BF16, ["reference_runtime", "nz", "runtime", "restart"], [4, 10, 11]),
    "t5_hsb_v31_tp2": ([4, 5], SMALL, ["bench"], [6, 11, 14]),
    "t6_tp2_27b_rss15": (
        [6, 7],
        BF16,
        [
            "reference0",
            "reference3",
            "soak",
            "cold_silu",
            "silu",
            *(f"cold_silu_{i}" for i in range(10)),
            "soak3",
        ],
        [6, 9, 11, 13],
    ),
    "t7_online_http": ([0], BF16, ["reference_runtime", "online"], [2, 11]),
}
TASKS = "GB05,GB07,GB08,GB09,GB11,GB13,BB02,BB07"


def plan(track, out, cards=None):
    default, model, arms, checks = TRACKS[track]
    cards = default if cards is None else cards
    require(
        len(cards) == len(default)
        and all(type(i) is int and 0 <= i <= 7 for i in cards)
        and (len(cards) == 1 or cards in ([0, 1], [2, 3], [4, 5], [6, 7])),
        "invalid physical card assignment",
    )
    name = "vahs_" + track + "_" + uuid.uuid4().hex[:12]
    work = Path(out).resolve() / name
    first = cards[0]
    inject = int(
        len(cards) > 1
        and os.environ.get("VAHS_ALLOW_FAULT_INJECT") == "1"
        and os.environ.get("HYBRIDRSI_ALLOW_FAULT_INJECT") == "1"
    )
    env = dict(
        MASTER_PORT=32500 + first,
        VLLM_PORT=18100 + first,
        HCCL_IF_BASE_PORT=29600 + first * 16,
        VAHS_ENABLE_CANN_ALLGATHER_GUARD=int(len(cards) > 1),
        HYBRIDRSI_ALLOW_FAULT_INJECT=inject,
        VAHS_ALLOW_FAULT_INJECT=inject,
        VAHS_ENABLE_SCHED_HOOK=int(track.startswith(("t5", "t6", "t7"))),
        OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=int(track.startswith(("t5", "t6", "t7"))),
    )
    command = ["python3", "-m", "tools.v2_950dt_verify.live", track]
    return dict(
        track=track,
        cards=cards,
        tp=len(cards),
        model=model,
        arms=arms,
        mode=3 if model == W8 else 0,
        arm_modes={
            arm: 3
            if arm in ("reference3", "soak3", "norm", "cold_norm", "silu") or arm.startswith("cold_silu")
            else 0
            for arm in arms
        },
        image=IMAGE,
        name=name,
        work=str(work),
        checks=[f"CHK-{c:02d}" for c in checks],
        tasks=TASKS.split(",") if model == SMALL else [],
        docker=docker(name, cards, work, env, command),
    )


def run(p, out, dry):
    path = Path(out) / f"v2_{p['track']}_results.json"
    result = {**p, "dry_run": dry, "status": "PLANNED" if dry else "FAILED"}
    if not dry:
        work = Path(p["work"])
        cid = None
        try:
            result["lease"] = lease()
            result["before"] = smi(p["cards"])
            idle(result["before"])
            (work / "cache").mkdir(parents=True)
            cid = subprocess.check_output(p["docker"], text=True).strip()
            image = subprocess.check_output(
                ["docker", "inspect", "--format", "{{.Image}}", cid], text=True
            ).strip()
            require(image.startswith("sha256:") and len(image) == 71, "unknown container image ID")
            result["image_id"] = image
            wait = subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE, text=True)
            try:
                while True:
                    try:
                        rc = int(wait.communicate(timeout=60)[0])
                        break
                    except subprocess.TimeoutExpired:
                        lease()
            finally:
                if wait.poll() is None:
                    wait.terminate()
                    wait.wait()
            result["rc"] = rc
            result["evidence"] = {
                a: json.loads((work / f"{a}.json").read_text())
                for a in p["arms"]
                if (work / f"{a}.json").is_file()
            }
            require(
                rc == 0 and all(result["evidence"].get(a, {}).get("ok") is True for a in p["arms"]),
                "incomplete track, see container.log",
            )
            result["status"] = "PASS"
        except (Exception, KeyboardInterrupt) as e:
            result["error"] = repr(e)
        finally:
            if cid:
                try:
                    try:
                        with (work / "container.log").open("w") as f:
                            subprocess.run(["docker", "logs", cid], stdout=f, stderr=f, timeout=30)
                    finally:
                        subprocess.run(["docker", "rm", "-f", cid], check=True, stdout=subprocess.DEVNULL)
                    lease()
                    result["after"] = smi(p["cards"])
                    idle(result["after"])
                except Exception as e:
                    result.update(status="FAILED", teardown_error=repr(e))
    sha = atomic(path, result)
    return dict(result, result_path=str(path), sha12=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--cards", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("stage_a"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cards = list(map(int, ",".join(args.cards).split(","))) if args.cards else None
        p = plan(args.track, args.out, cards)
    except (ValueError, RuntimeError) as e:
        parser.error(str(e))
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    result = run(p, args.out, args.dry_run)
    print(json.dumps(result))
    return int(result["status"] == "FAILED")


if __name__ == "__main__":
    sys.exit(main())
