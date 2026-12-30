"""Fail-closed checks for raw generation, memory and benchmark evidence."""

import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import linear_regression, median
import subprocess
import sys
import time

from vllm_ascend_hotswap.core.cold_verify import tax_ok, top20_metrics
from vllm_ascend_hotswap.core.types import ProbeOutcome
from vllm_ascend_hotswap.core.witness import recovery_coverage
from .common import require, smi
from .run_stage_a import TASKS


def rollback_metrics(receipt, elapsed_ms, expected_probes=()):
    """Score the externally timed call, including all recovery probes and transport."""
    phase = receipt["phase_timings"]
    switch, wall, witness = (phase[k] for k in ("switch_ms", "wall_ms", "witness_ms"))
    require(
        math.isfinite(elapsed_ms)
        and 0 <= switch <= wall <= elapsed_ms
        and 0 <= witness <= phase["verify_ms"] + phase["clean_verify_ms"] + 1e-6
        and math.isclose(switch, wall - witness, abs_tol=1e-6),
        "inconsistent rollback timing",
    )
    report = receipt["witness"]
    ranks = report["ranks"]
    profiles = receipt["capture_profile_ms"]
    probes = [ProbeOutcome(**p) for p in report["probes"]]
    correct = bool(
        receipt["version"] == report["expected_version"] == "Base"
        and receipt["verdict"] == "RECOMPILED_VERIFIED"
        and report["ok"] is True
        and report["dispatch_verified"] is True
        and ranks
        and len(profiles) == len(ranks) == len({r["rank"] for r in ranks})
        and all(profile == {} for profile in profiles)
        and all(
            r["version"] == "Base"
            and r["compiler_witness"]["compiler_source"] == "snapshot_restore"
            and r["compiler_witness"]["backend_compilations_delta"] == 0
            and r["compiler_witness"]["wrappers_reset_count"] == 0
            and r["compiler_witness"]["aot_artifacts_loaded_delta"] == 0
            for r in ranks
        )
        and recovery_coverage(expected_probes, probes, numeric=True)
    )
    sla = elapsed_ms < 600.0
    return dict(
        rollback_correctness_ok=correct,
        rollback_sla_600ms_ok=sla,
        hw11_ok=correct and sla,
        switch_ms=switch,
        witness_ms=witness,
        elapsed_ms=elapsed_ms,
    )


def snapshot_switch_ms(receipt, elapsed_ms):
    result = rollback_metrics(receipt, elapsed_ms)
    require(result["hw11_ok"], f"HW-11 rollback failed {result}")
    return result["switch_ms"]


def w8_fusions(counts):
    from vllm_ascend_hotswap.adapters.compiler import validate_w8a8_fusions

    validate_w8a8_fusions(counts)
    require(
        counts["fusible_add_rmsnorm_quant_edges"] == 127
        and counts["fusible_qknorm_rope_edges"] == 128
        and not counts.get("unclassified_norms", 0),
        "fusion lost",
    )


def fusion_trace(profile):
    hw=profile["traces"][1]["duration_us"]
    def duration(name):
        return sum(v for k,v in hw.items() if name.lower() in k.lower())
    require(duration("aclnnAddRmsNormQuant")>1000 and duration("split_qkv_rmsnorm_rope")>500
            and duration("_triton_rope")==0,"missing fused HW path")


def native_parity(diff, parity, restored, tokens, base_tokens, exact_diff=None):
    return restored == 0 and (
        tokens == base_tokens and 0 <= diff <= 1e-3
        if exact_diff is None
        else parity == 0 and diff > exact_diff
    )


def task_timings(card):
    return {task: {k: row[k] for k in ("T_verified", "T_op_ack")} for task, row in card["tasks"].items()}


def difference(left, right):
    import numpy as np

    a, b = (np.fromfile(x, dtype=np.float32) for x in (left, right))
    require(a.size > 0 and a.shape == b.shape, "incomplete logits")
    delta = float(np.abs(a - b).max())
    require(math.isfinite(delta), "nonfinite logits")
    return delta


def qt01(base, restored):
    require(len(base) == len(restored) == 16, "QT01 prompts")

    def pairs(batch):
        return [[[(int(k), v) for k, v in row.items()] for row in prompt] for prompt in batch]

    try:
        top20_metrics(pairs(base), pairs(restored), strict=True)
    except ValueError as exc:
        raise RuntimeError("QT01 drift") from exc
    mismatches = 0
    kls = []
    for a, b in zip(base, restored):
        require(len(a) == len(b) == 16, "QT01 decode")
        for x, y in zip(a, b):
            require(len(x) == len(y) == 20, "QT01 top-k")
            require(all(math.isfinite(v) for v in (*x.values(), *y.values())), "nonfinite QT01")
            mismatches += int(list(x) != list(y))
            if x.keys() == y.keys():
                kls.append(math.fsum(math.exp(lp) * (lp - y[k]) for k, lp in x.items()))
    require(
        not mismatches and base == restored and len(kls) == 256 and all(k == 0 for k in kls), "QT01 drift"
    )
    return dict(
        kl_max=max(kls), p99=sorted(kls)[253], topk_mismatch=mismatches, nonfinite=0, steps=len(kls)
    )


def tpot_ok(ratio, noise):
    return tax_ok(0, ratio, noise)


def check_w8_tax(dk, ratio, noise):
    require(tax_ok(dk, ratio, noise, "plan_a"), f"W8A8 tax: dk={dk}, TPOT={ratio}, AA={noise}")


def aa_noise(a,b):
    require(a["process"]!=b["process"] and a["topology"]==b["topology"],"A/A process or topology")
    for row in (a,b):
        require(len(row["tpot_ms"])>=5 and all(math.isfinite(x) and x>0 for x in row["tpot_ms"]),"A/A timing")
    return abs(median(b["tpot_ms"])/median(a["tpot_ms"])-1)


def compare(base, row, marker=False):
    ratio = median(row["tpot_ms"]) / median(base["tpot_ms"])
    noise=base["aa_noise"]
    if "qt" in base:
        qt01(base["qt"],row["qt"])
    dk = row["kernels"] - base["kernels"]
    require(row["tokens"] == base["tokens"] and len(row["tokens"]) == 256, "256-token drift")
    require(tpot_ok(ratio, noise), f"TPOT ratio {ratio} outside bounds, AA {noise}")
    require(tax_ok(dk, ratio, noise, "plan_a" if marker else "lazy"), f"unexpected kernel delta {dk}")
    return dict(dk=dk, tpot_ratio=ratio, aa_noise=noise)


def hbm():
    from vllm_ascend_hotswap.adapters.attach import assigned_devices

    readings = smi(assigned_devices())
    values = []
    for output in readings.values():
        matches = re.findall(
            r"Process\s+Memory(?:\s+Usage)?\s*(?:\(\s*Mi?B\s*\))?\s*:\s*(\d+)", output, re.I
        )
        require(matches, "no scoped HBM evidence")
        values.append(sum(map(int, matches)))
    return sum(values)


def engine_pid(pids, ack, driver):
    # The reclaim hook returns only {ok: True}. With spawn, both TP workers
    # are children of the EngineCore which answered the utility call.
    parents = {parent for _, parent in pids}
    require(
        len(pids) == 2 and len(parents) == 1 and len({pid for pid, _ in pids}) == 2,
        "ambiguous worker parents",
    )
    core = parents.pop()
    require(
        core > 1
        and core not in {driver, *(pid for pid, _ in pids)}
        and ack.get("pid", core) == core
        and ack.get("ok") is True,
        "unconfirmed EngineCore",
    )
    return core


def proc(pid):
    root = Path("/proc") / str(pid)

    def fields(name):
        return {
            k: int(v.split()[0])
            for line in (root / name).read_text().splitlines()
            if ":" in line
            for k, v in [line.split(":", 1)]
            if v.endswith(" kB")
        }

    status = fields("status")
    with (root / "maps").open() as f:
        maps = sum(1 for _ in f)
    return dict(
        pid=pid,
        VmRSS=status["VmRSS"],
        RssAnon=status["RssAnon"],
        smaps_rollup=fields("smaps_rollup"),
        maps=maps,
        fd=len(list((root / "fd").iterdir())),
    )


def convergence(rows):
    require(len(rows) == 15, "incomplete soak")
    start, tail, end = rows[0], rows[5], rows[-1]
    keys = {"driver", "engine_core", "worker0", "worker1"}
    for row in rows:
        require(set(row["processes"]) == keys and len(row["devices"]) == 2, "missing PID or device")
        for key in keys:
            p, q = row["processes"][key], start["processes"][key]
            require(p["pid"] == q["pid"] and p["fd"] == q["fd"], "PID/FD drift")
        for d, a in zip(row["devices"], start["devices"]):
            require(
                all(d[k] == a[k] for k in ("pid", "device", "allocated_mb", "reserved_mb"))
                and all(d.get(k + "_delta", 0) == 0 for k in ("allocated_mb", "reserved_mb", "fd_count")),
                "allocator drift",
            )

    def rss(row, which=keys):
        return sum(row["processes"][k]["VmRSS"] for k in which)

    def growth(first):
        return max(b["device_mb"] - a["device_mb"] for a, b in zip(first["devices"], end["devices"]))

    slope = linear_regression(range(10), [rss(r) for r in rows[5:]]).slope
    host = ("driver", "engine_core")
    aa_noise=start["aa_noise"]
    result = dict(
        slope_kib=slope,
        aa_noise=aa_noise,
        net_kib=rss(end) - rss(tail),
        host_kib=rss(end, host) - rss(tail, host),
        hbm_mb=growth(start),
        tail_hbm_mb=growth(tail),
        maps_delta={k: end["processes"][k]["maps"] - tail["processes"][k]["maps"] for k in keys},
        tpot_ratio=median(r["tpot_ms"] for r in rows[10:]) / median(r["tpot_ms"] for r in rows[5:10]),
    )
    require(
        slope <= 512
        and result["net_kib"] <= 8192
        and result["host_kib"] <= 2048
        and growth(start) <= 16
        and growth(tail) <= 4
        and all(v <= (2 if k in host else 0) for k, v in result["maps_delta"].items())
        and tpot_ok(result["tpot_ratio"], aa_noise),
        f"soak drift {result}",
    )
    return result


def catalog(root):
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    digest = sha(root / "catalog.json")
    require(
        digest == "762883688c72a95a4df2ea6154837a90ae088c0ca5de2341c298f8b46c60a524"
        and sha(root / "catalog_v3.json")
        == "ba7e291867365dd13c613d2763b0ed3bbbb6d29d32812649907238aab896a3d1",
        "catalog differs from 3b6b2aa",
    )
    files = json.loads((root / "catalog.json").read_text())
    require(
        len(files) == 31 and all(sha(root / k) == v for k, v in files.items()), "catalog member mismatch"
    )
    subprocess.run([sys.executable, "-m", "hsb", "validate"], check=True, cwd=root)
    return digest


def bench(model):
    from vllm_ascend_hotswap.adapters import hsb_bridge

    root = Path("/suite/hotswap-bench")
    before = catalog(root)
    os.environ["HSB_ENDPOINT"] = "/tmp/vahs.sock"
    cmd = [sys.executable, "-m", hsb_bridge.MODULE]
    host = subprocess.Popen(cmd + ["host", "--db", "bench.sqlite", "--model", model])
    runs = []
    try:
        deadline = time.monotonic() + 900
        while not Path(os.environ["HSB_ENDPOINT"]).is_socket():
            require(host.poll() is None and time.monotonic() < deadline, "bridge boot failed")
            time.sleep(1)
        # Five GB11 runs including the full pack, three cycles each.
        for i in range(5):
            tasks = TASKS if not i else "GB11"
            out = Path(f"hsb_{i}")
            rc = subprocess.run(cmd + ["run", "--out", str(out), "--only", tasks]).returncode
            (score,) = out.rglob("scorecard.json")
            replay = [sys.executable, "-m", "hsb", "replay", str(score.parent.resolve())]
            replay_rc = subprocess.run(replay, cwd=root).returncode
            strict = subprocess.run(replay + ["--require-pass"], cwd=root).returncode
            card = json.loads(score.read_text())
            require(
                rc == replay_rc == strict == 0
                and card["execution_complete"]
                and card["integrity_verified"]
                and card["pack_passed"]
                and card["Zero_SFS_veto"] is False
                and card["executed_trials"] == len(tasks.split(","))
                and set(card["tasks"]) == set(tasks.split(",")),
                f"frozen replay failed {score}",
            )
            runs.append(
                dict(
                    score=str(score),
                    task_timings_ms=task_timings(card),
                    hsb_rc=rc,
                    replay_rc=replay_rc,
                    replay_require_pass_rc=strict,
                    Zero_SFS_veto=card["Zero_SFS_veto"],
                    memory=hsb_bridge.submit({"op": "memory"}),
                )
            )
    finally:
        host.terminate()
        try:
            host.wait(30)
        except subprocess.TimeoutExpired:
            host.kill()
            host.wait()
        require(catalog(root) == before, "catalog changed")
    require(all(len(row["memory"]) == 2 for row in runs), "missing TP2 telemetry")
    for a, b in zip(runs[1]["memory"], runs[-1]["memory"]):
        require(
            all(a[k] == b[k] for k in ("device", "pid", "allocated_mb", "reserved_mb", "fd_count"))
            and b["device_mb"] - a["device_mb"] <= 8,
            "GB11 resource drift",
        )
    return dict(catalog_sha256=before, catalog_files=31, runs=runs)


def compiled_convergence(rows):
    require(
        len(rows) == 10 and len({r["candidate"] for r in rows}) == 10,
        "ten distinct compiled candidates required",
    )
    base = rows[0]
    keys = {"worker0", "worker1", "engine_core", "driver"}
    rss = []
    for r in rows:
        require(
            set(r["processes"]) == keys and len(r["devices"]) == 2 and r["rollback_diff"] == 0,
            "incomplete compiled soak",
        )
        for name in keys:
            p, q = r["processes"][name], base["processes"][name]
            require(
                p["pid"] == q["pid"]
                and p["fd"] == q["fd"]
                and p["maps"] - q["maps"] <= (0 if name.startswith("worker") else 2),
                "process drift",
            )
            require(p["RssAnon"] >= 0 and p["smaps_rollup"], "missing RSS detail")
            if name.startswith("worker"):
                require(
                    p["anatomy"]["mallinfo2"] and p["anatomy"]["gc_objects_count"] > 0,
                    "missing allocator detail",
                )
        for d, q in zip(r["devices"], base["devices"]):
            require(
                all(d[k] == q[k] for k in ("pid", "device", "allocated_mb", "reserved_mb"))
                and d["device_mb"] - q["device_mb"] <= 16,
                "allocator drift",
            )
        rss.append(sum(r["processes"][k]["VmRSS"] for k in keys))
    tail = rows[2]
    delta = {k: rows[-1]["processes"][k]["VmRSS"] - tail["processes"][k]["VmRSS"] for k in keys}
    require(delta["driver"] + delta["engine_core"] <= 2048, "driver + EngineCore RSS drift")
    require(max(delta["worker0"], delta["worker1"]) <= 4096, "worker RSS drift")
    hbm = [d["device_mb"] - q["device_mb"] for d,q in zip(rows[-1]["devices"],tail["devices"],strict=True)]
    require(max(hbm) <= 4, "tail HBM drift")
    slope = linear_regression(range(3,11), rss[2:]).slope
    require(slope <= 512 and rss[-1] - rss[2] <= 8192, "compiled RSS drift")
    return dict(slope_kib=slope, net_kib=rss[-1] - rss[2], processes_kib=delta, tail_hbm_mib=hbm)


def overlap_pair(proof,runs):
    a,b=runs["async"],runs["serial"]
    start=min(r["started"] for r in proof["jobs"])
    end=max(r["finished"] for r in proof["jobs"])
    eval_time=proof["end"]-proof["start"]
    overlap=max(0,min(end,proof["end"])-max(start,proof["start"]))
    def phase(run):
        return run["run"]["apply"]["receipt"]["phase_timings"]
    def steps(run):
        values=run["step_ms"]
        require(len(values)==64*len(run["times"]) and values and
                all(math.isfinite(t) and t>0 for t in values),"invalid evaluation steps")
        return median(values)
    cs=phase(b)["recompile_ms"]/1000
    es=b["wall"]-b["run"]["apply"]["elapsed_ms"]/1000
    require(min(cs,es)>0 and min(cs,es)/(cs+es)>=.25,"unbalanced serial run")
    return dict(overlap_ratio=overlap/min(end-start,eval_time),hidden=(b["wall"]-a["wall"])/min(es,cs),
        gain=1-a["wall"]/b["wall"],pause=phase(a)["pause_to_resume_ms"]/phase(b)["pause_to_resume_ms"],
        load_ms=phase(a)["invalidate_ms"], tpot=median(a["times"])/median(b["times"]),step=steps(a)/steps(b))


def check_overlap(pairs):
    def mid(k):
        return median(r[k] for r in pairs)
    require(len(pairs)==5 and mid("overlap_ratio")>=.8 and min(r["overlap_ratio"] for r in pairs)>=.6
        and mid("hidden")>=.6 and mid("gain")>=.15 and mid("pause")<=.35 and max(r["load_ms"] for r in pairs)<=500
        and max(max(r["step"],r["tpot"]) for r in pairs)<=1.03,"shadow overlap gate")
