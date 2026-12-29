"""Durable per-ring event streams, independently checked as one breaker domain."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify.common import atomic

SCHEMA = "v2.hotswap_event/2"
STOP = "STOP_AND_TRIAGE.json"
SLOTS = ("slot_a_lat", "slot_b_tput")
P0 = {"HSW_SILENT_BYPASS", "HSW_PARTIAL_RANK_COMMIT", "HSW_WEIGHT_CORRUPTION"}
REJECTS = {
    "AGENT_SYNTAX_ERROR",
    "AGENT_SCHEMA_REJECT",
    "AGENT_RANGE_REJECT",
    "AGENT_DEAD_BRANCH_REJECT",
    "AGENT_ACCURACY_REJECT",
    "AGENT_INSUFFICIENT_SPEEDUP",
    "AGENT_L4_ESCALATED",
}


def normalize_tier(value):
    match = re.fullmatch(r"(?:L)?([1-4])(?:_\w+)?", str(value).strip().upper())
    return f"L{match[1]}" if match else "UNKNOWN"


def error_signature(detail):
    # Ignore ephemeral addresses, request IDs and rank prefixes, retain the cause.
    text = " ".join(str(detail).split())
    return re.sub(r"0x[0-9a-f]+|\b[0-9a-f]{32,64}\b|\brank[ =:]*(?:\d+)\b", "#", text, flags=re.I)


def classify(event):
    issue = event.get("issue_classification", {})
    code = issue.get("code")
    severity = issue.get("severity", "NONE")
    tier = normalize_tier(event.get("tier"))
    w = event.get("witness") or {}
    r = event.get("resources") or {}
    ranks = event.get("ranks") or []
    verified = event.get("verdict") in ("HOT_VERIFIED", "RECOMPILED_VERIFIED", "GENERATION_VERIFIED")
    drift = event.get("operation") == "rollback" and any(
        (x.get("candidate_hits") or 0) > 0
        or (x.get("max_abs_logit_diff_vs_base") or 0) > 0
        or (x.get("qt01_kl") or 0) > 1e-4
        for x in (event, w, *ranks)
    )
    if w.get("weight_digest_preserved") is False or any(
        x.get("weight_digest_preserved") is False for x in ranks
    ):
        code = "HSW_WEIGHT_CORRUPTION"
    elif verified and (
        drift
        or w.get("ok") is False
        or any(x.get("runtime_readback_ok") is False for x in ranks)
        or w.get("min_rank_infer_hits") == 0
        or w.get("aot_loaded", 0) > 0
        or w.get("decode_py", 0) > 0
        or (
            (tier == "L2" or event.get("recapture_decode_graph") is True)
            and w.get("min_rank_graph_replays") == 0
        )
        or w.get("aot_artifacts_loaded_delta", 0) > 0
        or w.get("max_rank_decode_py_calls_delta", 0) > 0
        or w.get("dynamo_graph_breaks_delta", 0) > 0
        or any(x.get("infer_hits") == 0 or x.get("decode_py_calls", 0) > 0 for x in ranks)
    ):
        code = "HSW_SILENT_BYPASS"
    elif verified and (
        (not ranks and event.get("operation") in ("apply", "rollback"))
        or (
            ranks
            and (
                len({x.get("version") for x in ranks}) > 1
                or {x.get("rank") for x in ranks}
                != set(range(event["topology"]["dp"] * event["topology"]["tp"]))
                or len({x["pid"] for x in ranks if "pid" in x}) not in (0, len(ranks))
                or any(
                    x.get("graph_map_preserved") is False or x.get("pid_preserved") is False
                    for x in ranks
                )
            )
        )
    ):
        code = "HSW_PARTIAL_RANK_COMMIT"
    if code in P0 or severity == "P0_SFS":
        severity = "P0_SFS"
    else:
        if (event.get("cleanliness") or {}).get("all_restored") is False or any(
            x.get("all_restored") is False for x in ranks
        ):
            code = "HSW_POST_TX_HOOK_LEAK"
        elif event.get("verdict") == "RECOVERY_REQUIRED":
            code = "HSW_RECOVERY_FENCE_TRIP"
        elif (
            r.get("max_resident_banks", 0) > 2
            or r.get("memory_leak")
            or (
                event.get("operation") == "rollback"
                and (
                    r.get("max_rank_alloc_delta_mb", 0) > 4.0
                    or r.get("max_rank_reserved_delta_mb", 0) > 64.0
                    or r.get("fd_delta_from_boot", 0) > 0
                )
            )
        ):
            code = "HSW_MEMORY_LEAK"
        if (severity == "P2_ENV" or (code or "").startswith("ENV_")) and code == issue.get("code"):
            severity = "P2_ENV"
        elif code in REJECTS and (
            event.get("server_untouched") is True or event.get("clean_rollback") is True
        ):
            severity = "NON_ISSUE"
        elif code or severity == "P1_INFRA":
            if code in REJECTS:
                code = "HSW_ROLLBACK_DIRTY"
            severity = "P1_INFRA"
        else:
            severity = "NONE"
    sig = issue.get("root_error_sig")
    if not sig and severity == "P1_INFRA" and issue.get("detail"):
        sig = error_signature(issue["detail"])
    key = f"{code}|{tier}|{sorted(event.get('target_symbols', []))}|{event.get('phase')}|{sig}"
    return dict(
        severity=severity,
        code=code,
        counts_toward_breaker=severity in ("P0_SFS", "P1_INFRA"),
        root_error_sig=sig,
        fingerprint=hashlib.sha256(key.encode()).hexdigest()[:12] if severity == "P1_INFRA" else None,
        detail=issue.get("detail"),
    )


def emit(slot, operation, *, code=None, severity="NONE", root_error_sig=None, detail=None, **payload):
    slot = Path(slot)
    slot.mkdir(parents=True, exist_ok=True)
    index = SLOTS.index(slot.name) if slot.name in SLOTS else int(slot.name == "ring1")
    event = dict(
        track_id=slot.name,
        cards=list(range(index * 4, index * 4 + 4)),
        topology=dict(dp=4, tp=1, ep=4),
        trial_id=None,
        iteration=None,
        tx_id=None,
        incarnation_epoch=None,
        operation=operation,
        tier=None,
        recapture_clean_graph=False,
        target_symbols=[],
        native_artifact_sha256=None,
        phase=operation,
        verdict=None,
        server_untouched=False,
        timings_ms={},
        witness={},
        cleanliness={},
        ranks=[],
        resources={},
        artifact_refs={},
        issue_classification=dict(
            code=code, severity=severity, root_error_sig=root_error_sig, detail=detail
        ),
    )
    event.update(payload)
    with (slot / "hotswap_events.jsonl").open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        end = f.seek(0, os.SEEK_END)
        seq = 1
        if end:
            size = 4096
            while True:
                f.seek(max(0, end - size))
                lines = f.read().splitlines()
                if len(lines) > 1 or size >= end:
                    break
                size *= 2
            seq = json.loads(lines[-1])["seq"] + 1
        event.update(
            schema_version=SCHEMA,
            event_id="evt_" + uuid.uuid4().hex,
            seq=seq,
            mono_ns=time.monotonic_ns(),
            ts_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        )
        event["issue_classification"] = classify(event)
        f.write(json.dumps(event, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
    return event


def evaluate(root, now_ns=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _evaluate(root, time.monotonic_ns() if now_ns is None else now_ns)


def _evaluate(root, now):
    rows = []
    state_path = root / "monitor_state.json"
    last = json.loads(state_path.read_text()) if state_path.exists() else {}
    positions = last.get("positions", {})
    paths = list(root.glob("*/hotswap_events.jsonl"))
    if positions.keys() - {p.parent.name for p in paths}:
        raise ValueError("missing event stream")
    for path in paths:
        with path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            key = path.parent.name
            inode = os.fstat(f.fileno()).st_ino
            previous_inode, offset, i = positions.get(key, (inode, 0, 0))
            if previous_inode != inode or f.seek(0, os.SEEK_END) < offset:
                raise ValueError(f"stream replaced or truncated {path}")
            f.seek(offset)
            for i, line in enumerate(f, i + 1):
                row = json.loads(line)
                if row["schema_version"] != SCHEMA or row["seq"] != i or row["track_id"] != key:
                    raise ValueError(f"invalid stream {path}:{i}")
                rows.append(row)
            positions[key] = [inode, f.tell(), i]
    p0 = last.get("p0_sfs_count", 0)
    peak = last.get("max_consecutive_same_p1_repeats", 0)
    p1 = Counter(last.get("p1_counts", {}))
    previous, streak, fences = (last.get(key, {}) for key in ("previous", "streak", "fences"))
    history = last.get("rollback_alloc_history", {})
    growth = last.get("last_rollback_growth", {})
    for row in sorted(rows, key=lambda x: x["mono_ns"]):
        slot = row["track_id"]
        resources = row.get("resources") or {}
        if row["operation"] == "rollback" and "max_rank_alloc_delta_mb" in resources:
            # Four consecutive samples prove three growth steps. Keep samples
            # across incremental evaluations, never mix rings or include applies.
            samples = history.setdefault(slot, [])
            samples.append(resources["max_rank_alloc_delta_mb"])
            del samples[:-4]
            if len(samples) == 4 and all(b - a > 0.5 for a, b in zip(samples, samples[1:])):
                row["resources"] = {**resources, "memory_leak": True}
                growth[slot] = dict(code="HSW_MEMORY_LEAK", seq=row["seq"], samples_mb=samples.copy())
        issue = classify(row)
        if issue["code"] == "HSW_RECOVERY_FENCE_TRIP" or row["verdict"] == "RECOVERY_REQUIRED":
            fences.setdefault(slot, row["mono_ns"])
        if row["operation"] == "confirm_restart" and row["verdict"] in ("RECOVERED", "HOT_VERIFIED"):
            fences.pop(slot, None)
            history.pop(slot, None)
        if issue["severity"] == "P0_SFS":
            p0 += 1
        elif issue["severity"] == "P1_INFRA":
            key = issue["fingerprint"]
            p1[key] += 1
            streak[slot] = streak.get(slot, 0) + 1 if previous.get(slot) == key else 1
            previous[slot] = key
            peak = max(peak, streak[slot])
        elif row["operation"] != "heartbeat" and issue["severity"] == "NONE":
            previous.pop(slot, None)
    ages = {slot: (now - start) / 1e9 for slot, start in fences.items()}
    reasons = [
        name
        for name, tripped in (
            ("P0_SFS", p0 >= 1),
            ("distinct_P1", len(p1) >= 4),
            ("repeat_P1", peak >= 5),
            ("fenced", max(ages.values(), default=0) > 300),
        )
        if tripped
    ]
    stop = root / STOP
    state = dict(
        events=last.get("events", 0) + len(rows),
        positions=positions,
        rollback_alloc_history=history,
        last_rollback_growth=growth,
        previous=previous,
        streak=streak,
        fences=fences,
        p0_sfs_count=p0,
        distinct_p1_fingerprints=len(p1),
        p1_counts=dict(p1),
        max_consecutive_same_p1_repeats=peak,
        fenced_s=ages,
        breaker_tripped=bool(reasons or stop.exists()),
        reasons=reasons,
        mono_ns=now,
    )
    if reasons and not stop.exists():
        atomic(stop, state)
    atomic(root / "monitor_state.json", state)
    return state


async def watch(root, heartbeat=None):
    due = 0
    pending = None
    while True:
        if evaluate(root)["breaker_tripped"]:
            return 42
        if (root / "STOP_REQUESTED").exists():
            return 0
        if pending and pending.done():
            pending.result()
            pending = None
        if heartbeat and not pending and time.monotonic() >= due:
            pending = asyncio.create_task(asyncio.to_thread(heartbeat))
            due = time.monotonic() + 60
        await asyncio.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once:
        state = evaluate(args.out)
        print(json.dumps(state))
        sys.exit(42 if state["breaker_tripped"] else 0)
    sys.exit(asyncio.run(watch(args.out)))
