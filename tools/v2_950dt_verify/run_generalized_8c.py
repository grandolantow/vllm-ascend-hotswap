"""Wave 0. Run with python -m tools.v2_950dt_verify.run_generalized_8c."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify import common as host
from tools.v2_950dt_verify.run_stage_a import BF16, SMALL, W8
from tools.dual4_ds41_rsi.ring_manager import MODEL

SLOTS = (
    ("gen_q27_multi_m3", BF16),
    ("gen_q32_w8a8_m3", W8),
    ("gen_q27_native_m0", BF16),
    ("gen_q27_compound_m3", BF16),
    ("gen_q32_shadow_m3", W8),
    ("gen_q27_trial_plugin", BF16),
    ("gen_q4_hsb_online", SMALL),
    ("gen_ds_moe_or_q4_aa", MODEL),
)
RESERVE = 600
MODULE = "tools.v2_950dt_verify.generalized_cases"


def plan(out, campaign, cards=range(8), only=(), lease_minutes=660):
    cards = list(cards)
    host.require(len(cards) == len(set(cards)) and set(cards) <= set(range(8)), "invalid cards")
    host.require(set(only) <= {n for n, _ in SLOTS}, "unknown slot")
    work_s = min(2100, lease_minutes * 60 - RESERVE - 1)
    host.require(work_s > 0, "insufficient lease for reserve")
    slots = []
    for i, (name, model) in enumerate(SLOTS):
        if i not in cards or only and name not in only:
            continue
        work = out.resolve() / name
        ports = dict(
            VLLM_HTTP_PORT=31870 + i,
            MASTER_PORT=32500 + i,
            VLLM_PORT=18100 + i,
            HCCL_IF_BASE_PORT=29000 + 64 * i,
            VLLM_DP_MASTER_PORT=32800 + i,
        )
        env = dict(
            **ports,
            OMP_NUM_THREADS=4,
            VAHS_ENABLE_SCHED_HOOK=1,
            OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1,
            VAHS_CANN_VERSION=os.getenv("VAHS_CANN_VERSION", "9.3"),
            VAHS_CAPTURE_SIZES="1,2,4",
        )
        if i in (4, 5):
            env.update(
                VAHS_SHADOW_FACTORY="tools.v2_950dt_verify.shadow_factory:build", VAHS_SHADOW_DEVICE=i
            )
        if i == 1:
            env["VAHS_POPULATE_BOOT_AOT"] = 1
        cmd = ["python3", "-m", MODULE, str(i), model]
        if i in (5, 6):
            cmd = [
                "bash",
                "-ec",
                f'mkdir pkg; cp -R {host.SUITE}/vllm_ascend_hotswap {host.SUITE}/pyproject.toml {host.SUITE}/*.py pkg/; python3 -m pip install --no-index --no-deps --no-build-isolation ./pkg; exec "$@"',
                "wave0",
                *cmd,
            ]
        args = host.docker(
            campaign + "-" + name,
            [i],
            work,
            env,
            cmd,
            campaign=campaign,
            numa="0,1" if i < 4 else "2,3",
            mount_redrsi=i == 5,
        )
        slots.append(
            dict(
                card=i,
                name=name,
                model=model,
                mode=0 if i in (2, 6) else 3,
                plugin_mode=3 if i in (5, 6) else None,
                layers=3 if i == 7 else 2 if model == W8 else 4,
                ports=ports,
                work=str(work),
                cache=str(work / "cache"),
                docker=args,
            )
        )
    host.require(slots, "empty selection")
    return dict(
        campaign=campaign, lease_minutes=lease_minutes, reserve_s=RESERVE, work_s=work_s, slots=slots
    )


def summarize(out, spec, errors):
    rows = []
    for slot in spec["slots"]:
        name = slot["name"]
        error = errors.get(name)
        receipt = {}
        try:
            path = Path(slot["work"]) / "result.json"
            host.require(not path.is_symlink(), "symlink receipt")
            data = json.loads(path.read_text())
            host.require(isinstance(data, dict), "invalid card receipt")
            receipt = data
            host.require(
                receipt["card"] == slot["card"] and receipt["ok"] is True,
                receipt.get("error") or "incomplete",
            )
        except Exception as exc:
            error = str(exc) if not error else f"{error}: {exc}"
        rows.append(
            dict(
                card=slot["card"],
                name=name,
                ok=not error,
                error=error,
                model=receipt.get("source", slot["model"]),
                layers=receipt.get("layers"),
            )
        )
    result = dict(ok=all(r["ok"] for r in rows), cards=rows)
    host.atomic(out / "generalized_summary.json", result)
    return result


def run(out, spec):
    out.mkdir(parents=True, exist_ok=False)
    host.atomic(out / "plan.json", spec)
    slots = spec["slots"]
    cards = [s["card"] for s in slots]
    deadline = time.monotonic() + spec["work_s"]
    stop = threading.Event()

    def left():
        remaining = deadline - time.monotonic()
        host.require(not stop.is_set() and remaining > 0, "interrupted or Wave 0 timeout")
        return remaining

    def launch(slot):
        work = Path(slot["work"])
        try:
            (work / "cache").mkdir(parents=True)
            if slot["card"] == 5:
                (work / "HW-19").mkdir()
            host.lease(minimum=int(left()) + RESERVE + 1, budget=min(15, left()))
            cid = subprocess.check_output(slot["docker"], text=True, timeout=min(60, left())).strip()
            with subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE, text=True) as waiter:
                try:
                    while True:
                        try:
                            code = waiter.communicate(timeout=min(3, left()))[0].strip()
                            host.require(
                                waiter.returncode == 0 and code == "0", f"docker wait exit {code}"
                            )
                            break
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if waiter.poll() is None:
                        waiter.kill()
            return None
        except Exception as exc:
            return str(exc) or type(exc).__name__

    admitted = False
    errors = {}
    old = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        host.preflight_campaign(out / "preflight", cards, min_lease=spec["work_s"] + RESERVE + 1)
        admitted = True
        with ThreadPoolExecutor(len(slots)) as pool:
            errors.update(
                (s["name"], e) for s, e in zip(slots, pool.map(launch, slots), strict=True) if e
            )
    except Exception as exc:
        errors = {s["name"]: str(exc) for s in slots}
    finally:
        try:
            result = summarize(out, spec, errors)
        finally:
            try:
                if admitted:
                    host.seal_campaign(out, spec["campaign"], cards)
                else:
                    # Before admission there are no containers or cards to inspect.
                    with (out / "SHA256SUMS").open("x") as manifest:
                        for path in sorted(out.rglob("*")):
                            if path.is_file() and path.name != "SHA256SUMS":
                                manifest.write(f"{host.file_sha(path)}  {path.relative_to(out)}\n")
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
    return result["ok"] and not stop.is_set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lease-minutes", type=int, default=660)
    parser.add_argument("--cards", nargs="+", default=["0,1,2,3,4,5,6,7"])
    parser.add_argument("--only", nargs="+", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    spec = plan(
        args.out,
        "vahs-" + secrets.token_hex(6),
        [int(n) for n in ",".join(args.cards).split(",")],
        [n for group in args.only for n in group.split(",")],
        args.lease_minutes,
    )
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return 0
    return int(not run(args.out, spec))


if __name__ == "__main__":
    sys.exit(main())
