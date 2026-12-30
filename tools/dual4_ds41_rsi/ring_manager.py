"""Dual DS-V4.1-Flash rings. Start requires an active exclusive lease named by RSI_JOB.
apply_patch --patch takes JSON {intent, probes, restore_probes} with independent
expected_digest values. Rollback automatically reverses the saved probe sets.
"""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import secrets
import random
import re
import signal
from statistics import median, quantiles
from urllib.error import HTTPError
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.dual4_ds41_rsi.event_monitor import (
    STOP,
    SLOTS,
    emit,
    error_signature,
    evaluate,
    normalize_tier,
    watch,
)
from tools.v2_950dt_verify.common import BOOT, IMAGE, SUITE, atomic, docker, idle, lease, require, smi
from tools.v2_950dt_verify.online import Client

MODEL = "/data/weight/DeepSeek-V4.1-Flash-1214"
COMMANDS = ("start", "health", "benchmark", "apply_patch", "rollback", "stop")
RINGS = ("ring0", "ring1")


def plan(
    i,
    root,
    *,
    image=IMAGE,
    model=MODEL,
    language_model_only=False,
    input_tokens=None,
    output_tokens=None,
    concurrency=None,
    campaign=None,
):
    input_tokens = (16384 if i else 4096) if input_tokens is None else input_tokens
    output_tokens = (512 if i else 256) if output_tokens is None else output_tokens
    require(
        input_tokens > 0
        and output_tokens > 1
        and input_tokens + output_tokens <= (20480 if i else 16384),
        "invalid token budget",
    )
    require(
        not concurrency or all(0 < c <= (32 if i else 16) for c in concurrency), "invalid concurrency"
    )
    require(
        Path(model).is_absolute() and ".." not in Path(model).parts and ":" not in model and model != "/",
        "use an absolute local model directory",
    )
    slot = SLOTS[i]
    cards = list(range(4 * i, 4 * i + 4))
    numa = os.getenv(("STAGE_B_NUMA_A", "STAGE_B_NUMA_B")[i], ("0,1", "2,3")[i])
    require(
        re.fullmatch(r"(?:0|[1-9]\d*)(?:,(?:0|[1-9]\d*))*", numa)
        and len(set(numa.split(","))) == len(numa.split(",")),
        "invalid NUMA list",
    )
    work = root.resolve() / slot
    name = "va_v2_stageb_" + slot
    ports = dict(
        http=31971 + 10 * i,
        dp_rpc=29881 + 10 * i,
        master=32971 + 10 * i,
        dp_master=34071 + 10 * i,
        hccl=29600 + 100 * i,
        hccl_range=("60000-60999", "61000-61999")[i],
    )
    ip = os.environ.get("HOST_IP", "195.61.4.3")
    nic = os.environ.get("NET_IF", "enp161s0f0")
    env = dict(
        MASTER_PORT=ports["master"],
        VLLM_DP_MASTER_PORT=ports["dp_master"],
        HCCL_IF_BASE_PORT=ports["hccl"],
        HCCL_NPU_SOCKET_PORT_RANGE=ports["hccl_range"],
        HCCL_IF_IP=ip,
        VLLM_HOST_IP=ip,
        HCCL_SOCKET_IFNAME=nic,
        GLOO_SOCKET_IFNAME=nic,
        HCCL_OP_EXPANSION_MODE="CCU_SCHED",
        HCCL_BUFFSIZE=1600,
        HCCL_CONNECT_TIMEOUT=1200,
        HCCL_EXEC_TIMEOUT=2040,
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000,
        TASK_QUEUE_ENABLE=1,
        OMP_PROC_BIND="false",
        OMP_NUM_THREADS=8,
        RAYON_NUM_THREADS=4,
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        VAHS_ENABLE_CANN_ALLGATHER_GUARD=1,
        OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1,
        VAHS_ENABLE_SCHED_HOOK=1,
        OPEN_RSI_V12_CMD_DIR="/work",
        VAHS_CMD_DIR="/work",
        OPEN_RSI_ENGINE_GENERATION=slot,
        VAHS_ENGINE_GENERATION=slot,
    )
    if campaign:
        env.update(VAHS_SHADOW_FACTORY="tools.v2_950dt_verify.shadow_factory:build",
                   VAHS_SHADOW_DEVICE=",".join(map(str,cards)),
                   VAHS_SHADOW_FALLBACK_TICKET="/work/shadow-context.claim",
                   VAHS_CANN_VERSION=os.environ["VAHS_CANN_VERSION"] if "VAHS_CANN_VERSION" in os.environ else "9.3")
    comp = {"cudagraph_mode": "FULL_DECODE_ONLY", "mode": 3}
    if not i:
        comp["cudagraph_capture_sizes"] = [1, 2, 4, 8, 16]
    flags = [
        "--model",
        model,
        "--trust-remote-code",
        "--data-parallel-size",
        "4",
        "--data-parallel-address",
        "127.0.0.1",
        "--data-parallel-rpc-port",
        str(ports["dp_rpc"]),
        "--tensor-parallel-size",
        "1",
        "--enable-expert-parallel",
        "--gpu-memory-utilization",
        "0.92",
        "--max-model-len",
        "20480" if i else "16384",
        "--max-num-seqs",
        "32" if i else "16",
        "--max-num-batched-tokens",
        "4096",
        "--block-size",
        "128",
        "--quantization",
        "deepseek_v4_fp8",
        "--tokenizer-mode",
        "deepseek_v41",
        "--no-swa-bounded-replay",
        "--safetensors-load-strategy",
        "lazy",
        "--skip-mm-profiling",
        "--limit-mm-per-prompt",
        '{"image":0}',
        "--engram-config",
        '{"cpu_offload":true,"dp_shared_memory":true}',
        "--compilation-config",
        json.dumps(comp),
        "--additional-config",
        '{"multistream_overlap_shared_expert":true}',
        "--speculative-config",
        '{"method":"ngram","num_speculative_tokens":2,"prompt_lookup_max":5,"prompt_lookup_min":1}',
        "--worker-extension-cls",
        "tools.dual4_ds41_rsi.worker.RingWorker",
    ]
    if i:
        flags += ["--max-cudagraph-capture-size", "64"]
    if language_model_only:
        flags.append("--language-model-only")
    cmd = [
        "numactl",
        "--cpunodebind=" + numa,
        "--interleave=" + numa,
        "python3",
        SUITE + "/orsi_vllm_entrypoint.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(ports["http"]),
        *flags,
    ]
    return dict(
        ring=RINGS[i],
        slot=slot,
        name=name,
        cards=cards,
        numa=numa,
        ports=ports,
        work=str(work),
        cache=str(work / "cache"),
        model=model,
        image=image,
        topology=dict(dp=4, tp=1, ep=4),
        profile="TPUT-BATCH" if i else "LAT-INT",
        concurrency=concurrency or ([16, 24, 32] if i else [1, 2, 3, 4]),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        shared_prefix_tokens=input_tokens * 95 // 100 if i else 0,
        objective="max_output_tok_s" if i else "min_tpot_itl",
        flags=flags,
        docker=docker(name, cards, work, env, cmd, stage_b=True, image=image, model=model, campaign=campaign),
    )


def numa_kib(text):
    fields = {k: int(v) for k, v in re.findall(r"(\S+):\s+(\d+)\s+kB", text)}
    return fields["MemFree"] + (
        fields["FilePages"]
        if "FilePages" in fields
        else sum(fields[k] for k in ("Active(file)", "Inactive(file)", "SReclaimable"))
    )


def preflight(plans):
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    require(ram >= 450 * 2**20, "need 450 GiB available")
    script = """import json,sys,vllm,vllm_ascend
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.transformers_utils.config import get_config
from vllm.utils.argparse_utils import FlexibleArgumentParser
p=FlexibleArgumentParser()
AsyncEngineArgs.add_cli_args(p)
for flags in json.loads(sys.argv[1]):
    ea=AsyncEngineArgs.from_cli_args(p.parse_args(flags))
    assert ea.tensor_parallel_size==1 and ea.data_parallel_size==4 and ea.engram_config
    assert get_config(ea.model,trust_remote_code=True).model_type=='deepseek_v41'
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            *(["--label","vahs.campaign="+os.environ["VAHS_CAMPAIGN"]] if os.getenv("VAHS_CAMPAIGN") else []),
            "--network=none",
            *(
                arg
                for path in (
                    plans[0]["model"],
                    "/usr/local/Ascend/driver",
                    "/usr/local/Ascend/firmware",
                    "/usr/local/dcmi",
                    "/usr/local/sbin",
                    "/etc/ascend_install.info",
                    "/etc/hixlep",
                )
                for arg in ("-v", f"{path}:{path}:ro")
            ),
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "ASCEND_RT_VISIBLE_DEVICES=",
            plans[0]["image"],
            "bash",
            "-c",
            BOOT,
            "preflight",
            "python3",
            "-c",
            script,
            json.dumps([p["flags"] for p in plans]),
        ],
        check=True,
        timeout=60,
        stdout=sys.stderr,
    )
    for p in plans:
        free = sum(
            numa_kib(Path(f"/sys/devices/system/node/node{n}/meminfo").read_text())
            for n in p["numa"].split(",")
        )
        require(free >= 220 * 2**20, "insufficient NUMA memory")
        idle(smi(p["cards"]))


def owned(root, p):
    cid = (root / (p["ring"] + ".cid")).read_text().strip()
    label = subprocess.check_output(
        ["docker", "inspect", "-f", '{{index .Config.Labels "vahs.owner"}}', cid], text=True, timeout=10
    ).strip()
    require(label == p["name"], "ownership mismatch")
    return cid


def client(root, p):
    launch = root / (p["ring"] + ".launch.json")
    model = json.loads(launch.read_text())["model"] if launch.exists() else p["model"]
    return Client(p["ports"]["http"], model, (root / (p["ring"] + ".token")).read_text())


def start(root, plans):
    preflight(plans)
    require(not any((root / p["slot"]).exists() for p in plans), "use a fresh --out for start")
    def launch(p):
        lease()
        work = Path(p["work"])
        (work / "cache").mkdir(parents=True)
        atomic(root / (p["ring"] + ".launch.json"), dict(model=p["model"], image=p["image"]))
        token = secrets.token_urlsafe(32)
        (root / (p["ring"] + ".token")).write_text(token)
        env = dict(os.environ, VAHS_CONTROL_TOKEN=token, OPEN_RSI_CONTROL_TOKEN=token)
        if os.getenv("VAHS_CAMPAIGN"):
            from tools.dual4_ds41_rsi.run_ds_hw import dp4_probes
            from tools.v2_950dt_verify.common import retire
            cold=work.with_name(work.name+"-cold")
            (cold/"cache").mkdir(parents=True)
            cmd=[arg.replace(str(work)+"/",str(cold)+"/").replace(str(work)+":",str(cold)+":")
                 for arg in p["docker"]]
            cmd[cmd.index("--name")+1]+="-cold"
            cmd[cmd.index("vahs.owner="+p["name"])]+="-cold"
            cid=subprocess.check_output(cmd,text=True,env=env).strip()
            try:
                oracle=client(root,p)
                oracle.ready(600,lambda:subprocess.check_output(
                    ["docker","inspect","-f","{{.State.Running}}",cid],text=True).strip()=="true")
                initial=oracle.control("tx_inspect")
                descriptors,sizes,base=dp4_probes(oracle,initial)
                atomic(work/"cold_reference.json",dict(model=p["model"],flags=p["flags"],image=p["image"],
                       descriptors=descriptors,sizes=sizes,base=base,
                       workers=[r["incarnation"]["worker_uuid"] for r in initial]))
            finally:
                retire(cid,cold/"worker_tail.log")
            lease()
        cid = subprocess.check_output(p["docker"], text=True, env=env).strip()
        (root / (p["ring"] + ".cid")).write_text(cid)
        c = client(root, p)

        def alive():
            lease()
            return (
                subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.State.Running}}", cid], text=True
                ).strip()
                == "true"
            )

        c.ready(600, alive)
        require(c.control("tx_status") == dict(head="Base", pending=False), "unclean boot")
        emit(work, "start", phase="ready", **telemetry(work))
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(launch, plans))
        with (root / "watchdog.log").open("a") as log:
            watcher = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--out", str(root), "--watch", "--ring", plans[0]["ring"] if len(plans)==1 else "both"],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
        return dict(watchdog_pid=watcher.pid, started=[p["ring"] for p in plans])
    except BaseException:
        stop(root, plans)
        raise


def stop(root, plans):
    (root / "STOP_REQUESTED").touch()

    def teardown(p):
        path = root / (p["ring"] + ".cid")
        if not path.exists():
            return
        cid = owned(root, p)
        try:
            subprocess.run(
                ["docker", "stop", "-t", "20", cid], stdout=subprocess.DEVNULL, timeout=25, check=True
            )
            with (root / p["slot"] / "worker_tail.log").open("w") as f:
                subprocess.run(["docker", "logs", "--tail", "250", cid], stdout=f, stderr=f, timeout=5)
        finally:
            subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, check=True, timeout=15)
        path.unlink()
        (root / (p["ring"] + ".token")).unlink(missing_ok=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(teardown, plans))
    lease()
    after = smi([c for p in plans for c in p["cards"]])
    atomic(root / "after.json", after)
    idle(after)
    return dict(idle_cards=list(after))


def telemetry(work, tx=None, fresh=None):
    ranks = [json.loads((work / f"worker_{n}.json").read_text()) for n in range(4)]
    if fresh is not None:
        updates = sorted((x["telemetry"] for x in fresh), key=lambda x: x["rank"])
        require(len(updates) == 4, "missing live telemetry")
        for row, current in zip(ranks, updates):
            require(
                all(row[k] == current[k] for k in ("rank", "pid", "device")), "heartbeat identity drift"
            )
            row.update(current)
    require([x["rank"] for x in ranks] == list(range(4)), "partial rank inventory")
    if tx:
        require(all(x.get("tx_id") == tx for x in ranks), "stale rank receipts")
    expected = set(range(4)) if work.name == SLOTS[0] else set(range(4, 8))
    require({int(x["device"]) for x in ranks} == expected, "rank/card mismatch")
    return dict(
        ranks=ranks,
        resources=dict(
            per_card_hbm_mb={x["device"]: x["device_mb"] for x in ranks},
            max_rank_alloc_delta_mb=max(x.get("alloc_delta_mb", 0) for x in ranks),
            max_rank_reserved_delta_mb=max(x.get("res_delta_mb", 0) for x in ranks),
            worker_rss_kib_delta_from_boot=sum(x.get("rss_kib_delta", 0) for x in ranks),
            maps_delta_from_boot=sum(x.get("maps_count_delta", 0) for x in ranks),
            fd_delta_from_boot=sum(x.get("fd_count_delta", 0) for x in ranks),
            max_resident_banks=max(x.get("banks", 0) for x in ranks),
        ),
    )


def prompts(p, concurrency):
    shared = p["shared_prefix_tokens"]
    rng = random.Random(95000 + concurrency)
    prefix = rng.choices(range(1000, 30000), k=shared)
    return [
        prefix + [100 + i] + rng.choices(range(1000, 30000), k=p["input_tokens"] - shared - 1)
        for i in range(concurrency)
    ]


def benchmark(c, p, work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".bench.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _benchmark(c, p, work)


def _benchmark(c, p, work):
    scores = []
    for concurrency in p["concurrency"]:
        require(not (work.parent / STOP).exists(), "breaker tripped")
        batch = prompts(p, concurrency)
        begin = time.monotonic()
        with ThreadPoolExecutor(concurrency) as pool:
            rows = list(
                pool.map(
                    lambda prompt: c.completion(prompt, p["output_tokens"], True),
                    batch,
                )
            )
        elapsed = time.monotonic() - begin
        atomic(work / f"streams_{concurrency}.json", rows)
        gaps = [dt for row in rows for dt in row["itl_ms"]]
        scores.append(
            dict(
                concurrency=concurrency,
                input_tokens=p["input_tokens"],
                output_tokens=p["output_tokens"],
                shared_prefix_tokens=p["shared_prefix_tokens"],
                tpot_ms=median(r["tpot_ms"] for r in rows),
                itl_p95_ms=quantiles(gaps, n=100, method="inclusive")[94] if len(gaps) > 1 else gaps[0],
                output_tok_s=sum(r["tokens"] for r in rows) / elapsed,
            )
        )
    best = (
        max(scores, key=lambda r: r["output_tok_s"])
        if p["ring"] == "ring1"
        else min(scores, key=lambda r: (r["tpot_ms"], r["itl_p95_ms"]))
    )
    result = dict(scores=scores, best=best)
    atomic(work / "benchmark.json", result)
    emit(work, "benchmark", artifact_refs={"metrics": "benchmark.json"})
    return result


def transaction(c, work, action, patch):
    rollback = action == "rollback"
    saved = work / "active.json"
    if rollback:
        patch = json.loads(saved.read_text())
    require(patch and patch.get("probes") and patch.get("restore_probes"), "missing independent canaries")
    require(rollback or not saved.exists(), "rollback current candidate first")
    change = patch["intent"]
    trial = uuid.uuid4().hex
    atomic(work / (trial + ".json"), patch)
    common = dict(
        trial_id=trial,
        tier=normalize_tier(
            change.get("requested_tier") or patch.get("requested_tier") or patch.get("tier")
        ),
        iteration=patch.get("iteration"),
        target_symbols=list(change.get("slots", {}))
        + [x["module_name"] for x in change.get("modules", [])]
        + [x["target_symbol"] for x in change.get("native_artifacts", [])],
        native_artifact_sha256=next((x["sha256"] for x in change.get("native_artifacts", [])), None),
        recapture_clean_graph=change.get("recapture_clean_graph", False) and not rollback,
        artifact_refs={"candidate_diff": trial + ".json", "worker_log_tail": "worker_tail.log"},
    )
    if not rollback:
        try:
            for source in change.get("slots", {}).values():
                compile(source, "<candidate>", "exec")
            for mod in change.get("modules", []):
                compile(mod["new_source"], mod["rel_path"], "exec")
        except SyntaxError as e:
            emit(
                work,
                "apply",
                code="AGENT_SYNTAX_ERROR",
                root_error_sig=type(e).__name__,
                phase="prepare",
                verdict="REJECTED",
                server_untouched=True,
                detail=str(e),
                **common,
            )
            return dict(verdict="REJECTED", server_untouched=True, error=str(e))
    op = "rollback" if rollback else "apply"
    try:
        return _control_transaction(c, work, op, patch, common)
    except HTTPError as exc:
        try:
            pending = c.control("tx_status")["pending"]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            pending = None
        code = "HSW_RECOVERY_FENCE_TRIP" if pending else "HSW_UNEXPECTED_CONTROL_500"
        verdict = "RECOVERY_REQUIRED" if pending else "UNVERIFIED"
        emit(
            work,
            op,
            code=code,
            phase="abort",
            verdict=verdict,
            detail=str(exc),
            root_error_sig=type(exc).__name__,
            **common,
        )
        return dict(verdict=verdict, error=str(exc), pending=pending)


def _control_transaction(c, work, op, patch, common):
    rollback = op == "rollback"
    saved = work / "active.json"
    trial = common["trial_id"]
    change = patch["intent"]
    before = c.control("tx_inspect")
    require(len(before) == 4 and {x["rank"] for x in before} == set(range(4)), "missing preflight rank")
    result = c.control(
        "tx_rollback" if rollback else "tx_apply",
        probes=patch["restore_probes" if rollback else "probes"],
        restore_probes=patch["probes" if rollback else "restore_probes"],
        **({} if rollback else {"intent": change}),
    )
    atomic(work / (trial + "_receipt.json"), result)
    common["artifact_refs"]["receipt"] = trial + "_receipt.json"
    common["tier"] = normalize_tier(result.get("effective_tier") or result.get("tier") or common["tier"])
    if result.get("verdict") not in ("RECOMPILED_VERIFIED", "HOT_VERIFIED"):
        status = c.control("tx_status")
        clean = False
        if not status["pending"] and status["head"] == before[0]["version"]:
            after = c.control("tx_inspect")

            def identity(rows):
                return {x["rank"]: (x["incarnation"], x["logical_state"], x["version"]) for x in rows}

            clean = identity(after) == identity(before) and c.control("check_cleanliness")["ok"]
        reason = result.get("error") or result.get("reasons") or result.get("verdict", "missing verdict")
        reason = "; ".join(map(str, reason)) if isinstance(reason, list) else str(reason)
        code = "HSW_RECOVERY_FENCE_TRIP" if status["pending"] else "HSW_ROLLBACK_DIRTY"
        untouched = result.get("server_untouched", False)
        if clean and not rollback:
            code = "HSW_UNEXPECTED_WORKER_REJECT"
            if result.get("needs_cold_restart") or "unsupported tier" in reason:
                code = "AGENT_L4_ESCALATED"
            elif "parity" in reason:
                code = "AGENT_ACCURACY_REJECT"
            elif "no_infer_hits" in reason or "SILENT_MISS" in reason:
                code = "AGENT_DEAD_BRANCH_REJECT"
            elif "native artifact" in reason:
                code = "HSW_ASCENDC_ABI_OR_HANDLE_BUG"
            elif untouched and re.search(
                r"\b(invalid schema|schema validation|schema error|unknown field|unexpected keyword argument)\b",
                reason,
                re.I,
            ):
                code = "AGENT_SCHEMA_REJECT"
            elif untouched and re.search(
                r"\b(out of range|must be positive|invalid range)\b", reason, re.I
            ):
                code = "AGENT_RANGE_REJECT"
        emit(
            work,
            op,
            code=code,
            detail=reason,
            root_error_sig=error_signature(reason),
            phase="abort",
            verdict="REJECTED",
            server_untouched=untouched,
            clean_rollback=clean,
            **common,
        )
        return result
    if rollback:
        saved.unlink()
    else:
        atomic(saved, patch)
    try:
        w = result.get("witness") or {}
        rows = w["ranks"]
        require(
            len(rows) == 4
            and {x["rank"] for x in rows} == set(range(4))
            and all(x["version"] == result["version"] for x in rows),
            "partial worker witness",
        )
        data = telemetry(work, result["tx_id"])
        require(
            all(x["version"] == result["version"] for x in data["ranks"]), "committed version mismatch"
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        emit(work, op, phase="commit", code="HSW_PARTIAL_RANK_COMMIT", detail=str(exc), **common)
        return dict(verdict="UNVERIFIED", error=str(exc))
    ranks = data["ranks"]
    prior = {row["rank"]: row for row in before}
    for row in rows:
        rank = ranks[row["rank"]]
        rank["pid_preserved"] &= row["incarnation"] == prior[row["rank"]]["incarnation"]
    hits = [x["infer_hits"] for x in ranks if x["infer_hits"] is not None]
    compiler = [x["compiler_witness"] for x in rows if x["compiler_witness"]]
    witness = dict(
        ok=w["ok"],
        candidate_hits=max(w.get("candidate_hits") or 0, sum(x.get("candidate_hits", 0) for x in ranks)),
        **{k: w[k] for k in ("max_abs_logit_diff_vs_base", "qt01_kl") if k in w},
        min_rank_infer_hits=min(hits, default=None),
        min_rank_graph_replays=min(x["replays_delta"] for x in ranks),
        max_rank_decode_py_calls_delta=max(x["decode_py_calls"] for x in ranks),
        aot_artifacts_loaded_delta=max((x["aot_artifacts_loaded_delta"] for x in compiler), default=0),
        dynamo_graph_breaks_delta=max(x["dynamo_graph_breaks_delta"] for x in rows),
        weight_digest_preserved=all(
            x["logical_state"]["weight_content_digest"]
            == prior[x["rank"]]["logical_state"]["weight_content_digest"]
            for x in rows
        ),
    )
    audit = c.control("check_cleanliness")
    emit(
        work,
        op,
        phase="commit",
        tx_id=result["tx_id"],
        verdict=result["verdict"],
        timings_ms=result["phase_timings"],
        incarnation_epoch=rows[0]["incarnation"]["incarnation_epoch"],
        cleanliness=dict(
            all_restored=audit["ok"]
            and len(audit["results"]) == 4
            and all(x["all_restored"] for x in ranks)
            and all(x["clean"] for x in audit["results"])
        ),
        witness=witness,
        **common,
        **data,
    )
    return result


def sample(c, work):
    with (work / ".bench.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            data = telemetry(work)
            data["resources"]["rank_sample"] = "last_transaction"
            return data
        return _sample_locked(c, work)


def _sample_locked(c, work):
    try:
        with c.open("/orsi/control", {"action": "rss_anatomy"}, timeout=30) as response:
            data = telemetry(work, fresh=json.load(response)["results"])
        data["resources"]["rank_sample"] = "live"
    except OSError as exc:
        fenced = isinstance(exc, HTTPError) and exc.code == 503 and b"RECOVERY_REQUIRED" in exc.read()
        if fenced:
            # One incident starts the timer. A heartbeat is not another attempt.
            if work.name not in evaluate(work.parent)["fences"]:
                emit(work, "diagnostic", verdict="RECOVERY_REQUIRED", code="HSW_RECOVERY_FENCE_TRIP")
        else:
            timeout = isinstance(getattr(exc, "reason", exc), TimeoutError)
            emit(
                work,
                "diagnostic",
                code="ENV_WATCHDOG_RSS_TIMEOUT" if timeout else "HSW_COLLECTIVE_RPC_TIMEOUT",
                severity="P2_ENV" if timeout else "P1_INFRA",
                root_error_sig=type(exc).__name__,
                detail=str(exc),
            )
        data = telemetry(work)
        data["resources"]["rank_sample"] = "last_transaction"
    return data


def supervise(root, plans):
    def heartbeat():
        lease()
        for p in plans:
            work = Path(p["work"])
            cid = owned(root, p)
            ps = subprocess.check_output(
                ["docker", "top", cid, "-eo", "pid,rss,comm"], text=True, timeout=10
            )
            # Do not contend with the transaction's admission fence.
            with (work / ".tx.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    data = telemetry(work)
                    data["resources"]["rank_sample"] = "last_transaction"
                else:
                    c = client(root, p)
                    data = sample(c, work)
            data["resources"]["live_processes"] = ps.splitlines()[1:]
            emit(work, "heartbeat", **data)

    try:
        rc = asyncio.run(watch(root, heartbeat))
        if not rc:
            return 0
    except Exception as exc:
        atomic(root / STOP, dict(reasons=["watchdog failure"], detail=repr(exc)))
    lines = ["# Stage B triage", (root / STOP).read_text()]
    try:
        lines.append(str(stop(root, plans)))
    except Exception as exc:
        lines.append(f"Teardown unverified {exc!r}")
    for p in plans:
        for line in (root / p["slot"] / "hotswap_events.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
                issue = event["issue_classification"]
            except (ValueError, KeyError):
                lines.append(f"- {p['ring']} invalid event")
                continue
            if issue["counts_toward_breaker"]:
                lines.append(
                    f"- {p['ring']} {issue['code']} {issue['fingerprint']} {event['artifact_refs']}"
                )
    (root / "TRIAGE_SUMMARY.md").write_text("\n".join(lines))
    return 42


def execute(root, p, action, patch):
    work = Path(p["work"])
    with (work / ".tx.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(not (root / STOP).exists() and not (root / "STOP_REQUESTED").exists(), "stopped")
        owned(root, p)
        c = client(root, p)
        if action == "rollback":
            require((work / "active.json").exists(), "no saved candidate to roll back")
        if action == "apply_patch":
            require(not (work / "active.json").exists(), "rollback current candidate first")
        try:
            if action == "health":
                return dict(models=c.health(), status=c.control("tx_status"))
            if action == "benchmark":
                return benchmark(c, p, work)
            return transaction(c, work, action, patch)
        except Exception as exc:
            code = "HSW_COLLECTIVE_RPC_TIMEOUT"
            try:
                if c.control("tx_status")["pending"]:
                    code = "HSW_RECOVERY_FENCE_TRIP"
            except Exception:
                pass
            emit(work, action, code=code, detail=repr(exc), root_error_sig=type(exc).__name__)
            raise
        finally:
            evaluate(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=COMMANDS, default="start")
    parser.add_argument("--single-ring", action="store_true")
    parser.add_argument("--ring", choices=(*RINGS, "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path("/data/hotswap_bench_live/stage_b_v2"))
    parser.add_argument("--image", default=os.getenv("STAGE_B_IMAGE", IMAGE))
    parser.add_argument("--model", default=os.getenv("STAGE_B_MODEL", MODEL))
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--concurrency", type=lambda x: list(map(int, x.split(","))))
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--watch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    if args.single_ring and args.ring == "both":
        parser.error("--single-ring requires --ring ring0 or --ring ring1")
    plans = [
        plan(
            i,
            root,
            image=args.image,
            model=args.model,
            language_model_only=args.language_model_only,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            concurrency=args.concurrency,
            campaign=os.getenv("VAHS_CAMPAIGN"),
        )
        for i in range(2)
        if args.ring in ("both", RINGS[i])
    ]
    if len(plans) == 2 and args.command == "start":
        require(
            set(plans[0]["numa"].split(",")).isdisjoint(plans[1]["numa"].split(",")),
            "overlapping NUMA nodes",
        )
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, command=args.command, rings=plans)))
        return 0
    os.umask(0o077)
    if args.watch:
        return supervise(root, plans)
    if args.command != "stop":
        lease()
    root.mkdir(parents=True, exist_ok=True)
    if args.command == "start":
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        require(len(plans) == 2 or args.single_ring, "single launch requires --single-ring")
        require(
            not (root / STOP).exists() and not (root / "STOP_REQUESTED").exists(), "use a fresh --out"
        )
        result = start(root, plans)
    elif args.command == "stop":
        require(len(plans) == 2 or args.single_ring, "single stop requires --single-ring")
        result = stop(root, plans)
    else:
        if args.command == "apply_patch" and not args.patch:
            parser.error("apply_patch requires --patch")
        patch = json.loads(args.patch.read_text()) if args.patch else None
        with ThreadPoolExecutor(2) as pool:
            jobs = {p["ring"]: pool.submit(execute, root, p, args.command, patch) for p in plans}
            result = {k: v.result() for k, v in jobs.items()}
    print(json.dumps(result))
    if (root / STOP).exists() and args.command != "stop":
        return 42
    if args.command in ("apply_patch", "rollback"):
        return int(
            any(x.get("verdict") not in ("HOT_VERIFIED", "RECOMPILED_VERIFIED") for x in result.values())
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
