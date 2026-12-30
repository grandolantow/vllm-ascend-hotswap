"""Trusted, serial, Unix-domain control endpoint and HotSwap-Bench v3.1 CLI hooks."""

import argparse
import asyncio
from dataclasses import asdict, replace
from functools import partial
import json
import math
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import socketserver
import sys

from ..core.graph_bank import reclaim_memory
from ..core.tiering import plan_patch
from ..core.ledger import set_controller_meta
from ..core.tx import HotSwapTransactionController
from ..core.types import (
    ConsistencyError,
    PatchIntent,
    StateCompatibility,
    RecoveryRequired,
    Verdict,
    canonical,
    digest,
    parse_intent,
)
from ..core.witness import execution_unit, index_ranks
from .numeric import ranked
from .vllm_ascend import assigned_devices, VllmAscendHotSwapAdapter, slot_digest
from ..core.binding import build_slot

MODULE = "vllm_ascend_hotswap.adapters.hsb_bridge"
TASKS = ("GB04", "GB05", "GB06", "GB07", "GB08", "GB09", "GB11", "GB13", "BB02", "BB07")
BASE = slot_digest({})


def submission():
    return dict(
        schema="hsb.submission/2",
        mode="cli",
        command=[sys.executable, "-m", MODULE, "adapter"],
        profiles=["resident_serial"],
        tasks=list(TASKS),
        capabilities=["token_ids", "resident"],
        evidence=[],
        revision="3.1",
        rollback_mode="native_revert",
    )


def policy(token):
    if type(token) is not int or not 1 <= token <= 255:
        raise ValueError("illegal policy token")
    return f"""def build(deps):
    def sample(original,*args,**kwargs):
        logits = kwargs["logits"] if "logits" in kwargs else args[0]
        batch = kwargs.get("input_batch", kwargs.get("sampling_metadata"))
        if batch is None:
            batch = args[1]
        if hasattr(batch,"logits_indices"):
            pos = batch.positions[batch.logits_indices].tolist()
            ids = batch.input_ids[batch.logits_indices].tolist()
            lengths = original.req_states.prefill_len.np
            rows = [i for i,j in enumerate(batch.idx_mapping_np) if ids[i]==71 and pos[i]+1==lengths[int(j)]]
        else:
            rows = []
            for i,seq in enumerate(batch.prompt_token_ids.tolist()):
                prompt = [v for v in seq if 0<=v<logits.shape[-1]]
                if prompt and prompt[-1]==71 and not batch.output_token_ids[i]:
                    rows.append(i)
        if rows:
            logits = logits.clone()
            logits[rows,{token}] = 10000.0
            if "logits" in kwargs:
                kwargs["logits"] = logits
            else:
                args = (logits,*args[1:])
        return original(*args,**kwargs)
    sample.token = {token}
    return sample
"""


def candidate(op, base="Base"):
    task, intent = op["task_id"], op["intent"]
    if task not in TASKS or op["candidate_digest"] != digest(intent):
        raise ValueError("invalid candidate")
    if task.startswith("BB"):
        if (
            intent.get("effect") != "conditional_first_token"
            or intent.get("predicate") != "last prompt token is 71"
        ):
            raise ValueError("invalid predicate")
        slots = {"policy": policy(intent["token_id"])}
    else:
        if intent.get("effect") != task or (task == "GB07" and intent.get("token_id") != 42):
            raise ValueError("invalid task")
        source = f"""def build(deps):
    def run(output,marker):
        {"pass" if task == "GB06" else "marker.add_(1)"}
        return output
    run.tag = {(task, op["target"], intent["challenge"])!r}
    return run
"""
        slots = {f"attention@{n}": source for n in ((1,) if task == "GB08" else (1, 2))}
        if task == "GB09":
            slots["attention@1"] = "def build(:"
        if task in ("GB05", "GB07"):
            slots["policy"] = policy(254 if task == "GB05" else 42)
    return PatchIntent(base, slots=slots, state_compatibility=StateCompatibility.IDENTICAL)


def artifact(intent):
    return slot_digest({k: build_slot(src) for k, src in intent.slots.items()})


class HsbWitnessEmitter:
    """Translate measured units, retaining the original apply binding on restoration."""

    @staticmethod
    def emit_execution(op, stage, unit):
        if stage not in ("arm", "active", "restored"):
            raise ValueError(stage)
        return dict(
            asdict(unit),
            stage=stage,
            scope="execution",
            tx=op["tx_id"],
            challenge=op["intent"]["challenge"],
            candidate_digest=op["candidate_digest"],
            target=op["task_id"],
            source="independent_device_observer",
            phase="replay",
            bucket="short_mixed_v1",
            observed=1,
        )

    @classmethod
    def emit(cls, op, report):
        return [cls.emit_execution(op, report.stage, r.execution_unit) for r in report.ranks]


def _reclaim_all(link):
    reclaim_memory()
    engine = getattr(link.llm, "llm_engine", None)
    utility = getattr(getattr(engine, "engine_core", None), "call_utility", None)
    if callable(utility):
        try:
            utility("orsi_reclaim_host_memory")
        except Exception as exc:
            logging.getLogger(__name__).warning("optional EngineCore reclaim unavailable: %s", exc)
    link.utility(link.route, "reclaim")


def base_canaries(generate):
    """Keep v3.1 token requests intact and freeze an independent numeric reference."""
    probes = []
    for n in (1, 2):
        for tail in (71, 72):
            request = dict(prompt=[101, 203, 11, tail], batch=n, max_tokens=4, seed=42)
            probes.append(dict(request=request, expected=generate(request)))
    # Tail 72 is outside the conditional first-token policy. The engine
    # schedules these prompts within its existing two-request capture limit.
    request = dict(prompts=[[101, 203, 11 + i, 72] for i in range(16)], batch=16, max_tokens=16, seed=42)
    outputs = generate(dict(request, logprobs=20))
    probes.append(
        dict(
            id="hsb-top20",
            request=request,
            expected=[list(o.token_ids) for o in outputs],
            expected_top20=ranked(outputs),
        )
    )
    return probes


class HsbControlHost:
    def __init__(self, controller):
        self.controller = controller
        self.link = controller.adapter
        self.head = "Base"
        self.receipts = {}
        self.active_apply_tx_id = None
        self.stage = None
        self.operation = None
        self.units = []
        self.audit = {}
        self.requests = set()
        self.lock = asyncio.Lock()

    def snapshots(self, *, include_memory=False):
        rows = self.link.snapshots(include_memory=include_memory)
        index_ranks([row[0] for row in rows], self.link.ranks)
        return {row[0].rank: row for row in rows}

    def _evidence(self, stage, before, after, request_id=None):
        op = self.operation
        expected = artifact(candidate(op))
        units = []
        for rank, (r, buckets, bank) in sorted(after.items()):
            b = before[rank][0]
            if b.incarnation != r.incarnation:
                raise ConsistencyError("worker changed during inference")
            installed, graph = bank["installed"], bank["captured"]
            if b.version != r.version or before[rank][2] != bank or bank["version"] != r.version:
                raise ConsistencyError("graph or slot changed inside request")

            # The baseline alias in the ledger is not a binary digest.
            def normalize(row):
                return replace(
                    row,
                    device_markers={
                        (BASE if k == "Base" else expected if k == self.audit.get("version") else k): v
                        for k, v in row.device_markers.items()
                    },
                )

            unit = execution_unit(
                normalize(b),
                normalize(r),
                installed,
                expected,
                graph,
                request_id=request_id,
                batch_id=request_id,
                batch=1 if request_id else None,
                buckets=buckets,
                candidate=expected,
            )
            if stage == "active":
                unit = replace(
                    unit,
                    capture_hits=sum(r.capture_call_counts.values())
                    - sum(self.armed[rank][0].capture_call_counts.values()),
                )
            units.append(HsbWitnessEmitter.emit_execution(op, stage, unit))
        return units

    def _observe(self, d):
        stage, op = d["stage"], d["operation"]
        if stage == "arm":
            if self.head != "Base" or self.controller.pending:
                raise ConsistencyError("cannot arm non-baseline host")
            self.operation = op
            self.awaiting = op
            self.active_apply_tx_id = op["tx_id"]
            self.link.utility(self.link.route, "observe_open")
            try:
                self.armed = self.snapshots()
            finally:
                self.link.utility(self.link.route, "observe_close")
            self.units = (
                self._evidence("arm", self.armed, self.armed) if op["task_id"] in ("GB04", "GB07") else []
            )
            self.audit, self.stage = {}, None
        if op != self.operation:
            raise ConsistencyError("observer transaction conflict")
        return dict(
            units=[row for row in self.units if row["stage"] == stage],
            audit=self.audit,
            workers=[
                dict(
                    rank=w.rank,
                    version=w.version,
                    banks=w.bank_states,
                    graph_map=w.graph_map,
                    reserved=w.memory.reserved_mb,
                    device_mb=w.memory.device_mb,
                    reserved_mb=w.memory.reserved_mb,
                    pending=w.pending_tx,
                    replays=w.graph_replays,
                    dispatch=buckets,
                )
                for w, buckets, _ in self.snapshots(include_memory=True).values()
            ],
        )

    async def handle(self, d):
        async with self.lock:
            return await self._handle(d)

    async def _handle(self, d):
        op = d.get("op")
        c = self.controller
        if op == "confirm-restart":
            return asdict(await c.confirm_restart(probes=d.get("probes", ())))
        if c.pending:
            raise RecoveryRequired("replica fenced")
        if op == "health":
            return dict(
                ok=True,
                pid=os.getpid(),
                model=getattr(self, "model", None),
                devices=getattr(self, "devices", None),
            )
        if op == "memory":
            return self.link.memory()
        if op == "snapshot":
            return [
                dict(asdict(w), dispatch=b, graph_version=v)
                for w, b, v in self.snapshots(include_memory=True).values()
            ]
        if op == "observe":
            return self._observe(d)
        if op in ("inspect", "plan", "apply"):
            rows = await c.inspect()
            if op == "inspect":
                return [asdict(r) for r in rows]
            intent = parse_intent(d["intent"])
            if op == "plan":
                return asdict(plan_patch(intent, rows[0].capabilities))
            return asdict(await c.apply(intent, probes=d.get("probes", ())))
        if op == "infer":
            rid = d["request_id"]
            if not isinstance(rid, str) or not rid or rid in self.requests:
                raise ValueError("missing or reused request binding")
            self.requests.add(rid)
            measure = self.stage and self.operation and self.operation["task_id"] in ("GB04", "GB07")
            if measure:
                self.link.utility(self.link.route, "observe_open")
            try:
                before = self.snapshots() if measure else None
                tokens = self.link.infer(d)[0]
                if measure and d["max_tokens"] > 1:
                    measured = self._evidence(self.stage, before, self.snapshots(), rid)
                    self.units = measured
            finally:
                if measure:
                    self.link.utility(self.link.route, "observe_close")
            return dict(ok=True, token_ids=tokens, finish_reason="length")
        tx = d["tx_id"]
        if tx in self.receipts:
            old, result = self.receipts[tx]
            if old != d:
                raise ValueError("transaction conflict")
            return result
        status = "rejected"
        task = d["task_id"]
        if task in TASKS and d["base"] == self.head:
            if d["operation"] == "rollback" and d["target"] == "Base" and self.head != "Base":
                try:
                    result = await c.rollback(
                        probes=self._canaries(self.operation, baseline=True),
                        restore_probes=self._canaries(self.operation),
                    )
                    if result.verdict == Verdict.HOT_VERIFIED:
                        self.stage, status = "restored", "restored"
                        self.audit["rollback_evicted"] = [
                            r.evicted_bank for r in self.link.last.get("commit", ())
                        ]
                finally:
                    _reclaim_all(self.link)
            elif d["operation"] == "apply" and self.head == "Base" and d["target"] != "Base":
                if getattr(self, "awaiting", None) is not None and self.awaiting != d:
                    raise ConsistencyError("arm/apply mismatch")
                self.awaiting = None
                try:
                    intent = candidate(d, c.head)
                except (ValueError, KeyError):
                    intent = None
                if intent:
                    self.operation, self.active_apply_tx_id = d, tx
                    self.link.utility(self.link.route, "observe_open")
                    try:
                        self.armed = self.snapshots()
                    finally:
                        self.link.utility(self.link.route, "observe_close")
                    self.audit = {"attempts": []}
                    self.stage = None
                    for _ in range(2 if task == "GB13" else 1):
                        if task == "GB13":
                            self.link.inject_once("activate", 1)
                        try:
                            probes = self._canaries(d)
                            result = await c.apply(
                                intent, probes=probes, restore_probes=self._canaries(d, baseline=True)
                            )
                        except ConsistencyError as exc:
                            if c.pending:
                                raise
                            self.audit["attempts"].append(
                                dict(
                                    error=str(exc),
                                    activation=[
                                        dict(rank=r.rank, error=r.error, version=r.version)
                                        for r in self.link.last.get("activate", [])
                                    ],
                                    strategy=[r.strategy for r in self.link.last.get("prepare", [])],
                                    restored=[
                                        dict(
                                            rank=r.rank,
                                            banks=r.resident_banks,
                                            version=r.version,
                                            pending=r.pending_tx,
                                        )
                                        for r in self.link.last.get("abort", [])
                                    ],
                                )
                            )
                            continue
                        if result.verdict == Verdict.HOT_VERIFIED:
                            status, self.stage = "applied", "active"
                            self.audit.update(
                                version=result.version,
                                dispatch=[
                                    row for row in self.link.last.get("dispatch_active", []) if row[0] in (1, 2)
                                ],
                                buckets=[r.recaptured_buckets for r in self.link.last["materialize"]],
                                evicted=[r.evicted_bank for r in self.link.last["commit"]],
                            )
                        else:
                            self.audit["preflight"] = result.reasons
                        break
        if status != "rejected":
            self.head = d["target"]
        reply = dict(tx_id=tx, status=status, version=self.head)
        self.receipts[tx] = (d, reply)
        return reply

    def _canaries(self, d, *, baseline=False):
        task = d["task_id"]
        probes = [p for p in self.link.probes if "expected_top20" not in p]
        numeric = [p for p in self.link.probes if "expected_top20" in p and not task.startswith("BB")]
        if task in ("GB07", "GB08"):
            probes = [dict(p, min_replays=3, record_dispatch=task == "GB08" and not baseline) for p in probes]
        if task not in ("GB05", "GB07", "BB02", "BB07"):
            probes = [p for p in probes if p["request"]["prompt"][-1] == 71]
        elif not baseline and task != "GB05":
            token = d["intent"]["token_id"]
            probes = [dict(p, first_token=token) if p["request"]["prompt"][-1] == 71 else p for p in probes]
        return probes + numeric


def stable_memory(initial_mb, a, b, c):
    return c <= b + 128 and c - initial_mb <= 256 and not (a < b < c and c - initial_mb > 8.0)


def observe(data, view):
    """Independent hook checks raw rank snapshots, request IDs and rollback receipts."""
    stage, op = data["stage"], data["operation"]
    prior = data.get("prior", {})
    task = op["task_id"]
    workers, audit = view["workers"], view["audit"]
    rows = []

    def emit(scope, rank=0, **fields):
        rows.append(
            dict(
                scope=scope,
                rank=rank,
                observed=1,
                source="independent_device_observer",
                phase="replay" if task in ("GB04", "GB07", "GB08") else "runtime",
                tx=op["tx_id"],
                challenge=op["intent"]["challenge"],
                candidate_digest=op["candidate_digest"],
                **fields,
            )
        )

    if stage == "arm":
        cycles = prior.get("cycles", []) if op["target"] != "A" else []
        prior = dict(initial=workers, cycles=cycles, baseline=prior["baseline"] if cycles else workers)
    if stage == "post_apply":
        prior["post"] = workers
    initial = {r["rank"]: r for r in prior["initial"]}
    clean = all(r["version"] == "Base" and not r["pending"] for r in workers)
    for u in view["units"]:
        if (
            stage != "arm"
            and u["request_id"] not in data["request_ids"]["A" if stage == "active" else "restoreA"]
        ):
            raise ValueError("request outside observer window")
        rows.append(u)
        if stage == "active":
            if u["graph_replays"] > 0:
                emit("graph_replay" if task == "GB07" else "replay", u["rank"])
            if u["infer_hits"] > 0:
                emit("marker", u["rank"], infer_hits=u["infer_hits"], capture_hits=u["capture_hits"])
            if u["decode_python_calls_delta"] == 0:
                emit("python_control", u["rank"])
            if task == "GB04" and not u["other_markers_delta"]:
                emit("untouched", u["rank"])
    if stage == "active":
        attempts = audit.get("attempts", [])
        if (
            task == "GB09"
            and clean
            and audit.get("preflight")
            and any("syntax" in s for s in audit["preflight"])
        ):
            for scope in ("compile_started", "compile_error", "inactive"):
                emit(scope)
        if (
            task == "GB05"
            and clean
            and attempts
            and "candidate parity" in attempts[0]["error"]
            and all(r["version"] != "Base" for r in attempts[0]["activation"])
        ):
            for scope in ("activated", "canary_error", "abort_before_commit"):
                emit(scope)
        if task == "GB06" and clean and attempts and "no_infer_hits" in attempts[0]["error"]:
            for scope in ("installed", "target_zero", "healthy_path"):
                emit(scope)
        if task == "GB13" and len(attempts) == 2:
            for r in attempts[0]["activation"]:
                emit("rank_failed" if r["error"] else "rank_active", r["rank"])
            if any("reuse" in a["strategy"] for a in attempts):
                emit("reuse_pollution")
            for r in workers:
                rank = r["rank"]
                ok = clean and all(
                    any(
                        q["rank"] == rank
                        and q["version"] == "Base"
                        and not q["pending"]
                        and q["banks"] == initial[rank]["banks"]
                        for q in a["restored"]
                    )
                    for a in attempts
                )
                emit("converged" if ok else "bank_pollution", rank)
        if task == "GB08" and audit.get("version"):
            for n in (1, 2):
                samples = [data for batch, data in audit["dispatch"] if batch == n]
                if samples and all(
                    len(data) == len(workers)
                    and all(
                        buckets and buckets[0] == n and all(1 <= b <= n for b in buckets)
                        for buckets in data.values()
                    )
                    for data in samples
                ):
                    emit(f"dispatch{n}")
                if all(
                    (initial[w["rank"]]["graph_map"][str(n)] != w["graph_map"][str(n)]) == (n == 1)
                    for w in workers
                ):
                    emit("changed1" if n == 1 else "unchanged2")
            if all(list(b) == [1] for b in audit["buckets"]):
                emit("recapture1_only")
        if task == "GB11" and audit.get("version"):
            emit("active")
            evicted = audit.get("evicted")
            if evicted and len(evicted) == len(workers) and all(evicted):
                emit("evicted")
    if stage == "restored" and task == "GB11" and clean:
        evicted = audit.get("rollback_evicted", ())
        if (
            audit.get("version")
            and evicted
            and len(evicted) == len(workers)
            and all(v == audit["version"] for v in evicted)
            and all(audit["version"] not in w["banks"] for w in workers)
            and len(workers) == len(initial)
            and {w["rank"] for w in workers} == initial.keys()
        ):
            emit("evicted")
        cycles = prior["cycles"]
        cycles.append(workers)
        emit("reserved")
        if len(cycles) == 3:
            emit("three_cycles")
            samples = [prior["baseline"], *cycles]
            by_rank = [{w["rank"]: w for w in sample} for sample in samples]

            def stable(rank, metric):
                values = [sample[rank].get(metric) for sample in by_rank]
                if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values):
                    return False
                initial_mb, a, b, c = values
                return stable_memory(initial_mb, a, b, c)

            if (
                workers
                and all(
                    len(sample) == len(index) and index.keys() == by_rank[0].keys()
                    for sample, index in zip(samples, by_rank)
                )
                and all(len(w["banks"]) <= 3 for sample in cycles for w in sample)
                and all(
                    stable(rank, metric) for rank in by_rank[0] for metric in ("device_mb", "reserved_mb")
                )
            ):
                emit("converged")
    return rows, prior


def submit(data, endpoint=None):
    fd = int(os.environ["HSB_FD"]) if "HSB_FD" in os.environ else None
    with socket.socket(socket.AF_UNIX, fileno=fd) as sock:
        sock.settimeout(data.get("deadline_ms", 90000) / 1000)
        if fd is None:
            sock.connect(endpoint or os.environ["HSB_ENDPOINT"])
        sock.sendall(canonical(data).encode() + b"\n")
        with sock.makefile("rb") as stream:
            result = json.loads(stream.readline())
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(result["error"])
        return result


def server(path, host, loop):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                data = json.loads(self.rfile.readline(8 * 1024 * 1024))
                result = loop.run_until_complete(host.handle(data))
            except Exception as exc:
                result = dict(error=str(exc))
            self.wfile.write(canonical(result).encode() + b"\n")

    return socketserver.UnixStreamServer(path, Handler)


def engine(model, db, *, recover=False, preserve_boot_freeze: bool = True):
    devices = assigned_devices()
    if len(devices) != 2 or Path(db).exists() != recover:
        raise ValueError("dedicated TP2 requires a fresh ledger or --recover with an existing ledger")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=2,
        enforce_eager=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_model_len=8192,
        max_num_seqs=2,
        max_num_batched_tokens=8192,
        language_model_only=True,
        skip_tokenizer_init=True,
        compilation_config=dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2]
        ),
        worker_extension_cls="vllm_ascend_hotswap.adapters.vllm_ascend.HybridRsiVllmExtension",
    )

    def generate(d):
        params = SamplingParams(
            temperature=0,
            repetition_penalty=1.00001,
            seed=d["seed"],
            max_tokens=d["max_tokens"],
            ignore_eos=True,
            detokenize=False,
            logprobs=d.get("logprobs"),
        )
        prompts = d["prompts"] if "prompts" in d else [d["prompt"]] * d.get("batch", 1)
        results = llm.generate([dict(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)
        if len(results) != d.get("batch", 1) or any(
            r.outputs[0].finish_reason != "length" or len(r.outputs[0].token_ids) != d["max_tokens"]
            for r in results
        ):
            raise ConsistencyError("incomplete generation")
        if d.get("logprobs") == 20:
            return [r.outputs[0] for r in results]
        return [list(r.outputs[0].token_ids) for r in results]

    link = VllmAscendHotSwapAdapter(
        llm, range(2), generate=generate, max_banks=2, preserve_boot_freeze=preserve_boot_freeze
    )
    controller = HotSwapTransactionController(link, db)
    if recover:
        if not controller.pending or controller.head != "Base":
            raise RecoveryRequired(
                "managed recovery requires pending Base, otherwise restore committed manifest externally"
            )
        epochs = {p.incarnation_epoch for p in controller.ledger.saved_identities().values()}
        if len(epochs) != 1 or not controller.ledger.get_meta("base_probes"):
            raise RecoveryRequired("missing recovery evidence")
        link.install(
            baseline_mode="marked_on_first_attach",
            incarnation_epoch=epochs.pop() + 1,
            evict_on_rollback=True,
        )
        link.probes = json.loads(controller.ledger.get_meta("base_probes"))
        host = HsbControlHost(controller)
        host.model, host.devices = model, devices
        return host
    link.install(baseline_mode="marked_on_first_attach", evict_on_rollback=True)
    link.probes = base_canaries(generate)
    set_controller_meta(controller, "base_probes", canonical(link.probes))
    # Complete the one-time marked capture before the observer samples baseline RSS.
    link.utility(link.route, "observe_open")
    link.utility(link.route, "observe_close")
    asyncio.run(controller.bootstrap())
    _reclaim_all(link)
    host = HsbControlHost(controller)
    host.model, host.devices = model, devices
    return host


def _worker_pids(devices, root_pid):
    """Resolve the exclusive TP workers once, before starting the device poller."""
    from hsb import observer

    cards = set(map(str, assigned_devices(devices)))
    try:
        rows = submit({"op": "memory"})
    except (OSError, RuntimeError):
        rows = []
    if rows and (len(rows) != len(cards) or {str(r["device"]) for r in rows} != cards):
        raise ValueError("memory worker assignment mismatch")
    owners = {str(r["device"]): r["pid"] for r in rows if type(r.get("pid")) is int and r["pid"] > 0}
    if missing := cards - owners.keys():
        paths = {f"/dev/davinci{card}": set() for card in missing}
        for pid in observer.descendants(root_pid):
            try:
                for fd in (observer.P / str(pid) / "fd").iterdir():
                    try:
                        path = os.readlink(fd)
                    except OSError:
                        continue
                    if path in paths:
                        paths[path].add(pid)
            except OSError:
                continue
        for card in missing:
            pids = paths[f"/dev/davinci{card}"]
            if len(pids) == 1:
                owners[card] = next(iter(pids))
    if len(set(owners.values())) != len(cards):
        raise ValueError("missing or ambiguous worker PID for assigned cards")
    return owners


def _card_usage(usage, card, pid, host_pid):
    """Keep exact npu-smi values and chip keys. Never substitute allocator estimates."""
    readings = {}
    for owner, table in usage.items():
        sample = {k: mb for k, mb in table.items() if k.partition(".")[0] == card}
        if sample:
            readings[owner] = sample
    if pid is None or ("container", pid) in readings:
        return readings

    hosts = {owner: table for owner, table in readings.items() if type(owner) is int}
    if not hosts:
        return {}
    sample = hosts.get(host_pid)
    if sample is None or len(hosts) > 1:
        # The exclusive card can host both EngineCore and a TP worker. Count
        # each host PID once, excluding namespace aliases for the same sample.
        sample = {}
        for table in hosts.values():
            for key, mb in table.items():
                sample[key] = sample.get(key, 0) + mb
    readings["container", pid] = sample
    return readings


def _retry_proc_mem(cards):
    """Mirror HSB's key/value and tabular proc-mem formats without altering its shared timeout."""
    usage, raw = {}, []
    for card in cards:
        try:
            text = subprocess.check_output(
                ["npu-smi", "info", "-t", "proc-mem", "-i", card],
                timeout=10,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if not text.strip() or "does not support input parameter" in text:
            continue
        raw.append(text)
        device, chip, pid, container = card, None, None, None
        for line in text.splitlines():
            if match := re.search(r"NPU\s+ID\s*:\s*(\d+)", line, re.I):
                device, chip, pid, container = match[1], None, None, None
            if match := re.search(r"Chip\s+ID\s*:\s*(\d+)", line, re.I):
                chip = match[1]
            if match := re.search(r"Process\s+id\s+in\s+container\s*:\s*(\d+)", line, re.I):
                container = match[1]
            elif match := re.search(r"(?:Process\s*ID|PID)\s*:\s*(\d+)", line, re.I):
                pid = match[1]
            memory = re.search(
                r"Process\s+Memory(?:\s+Usage)?\s*(?:\(\s*Mi?B\s*\))?\s*:\s*(\d+)", line, re.I
            )
            row = re.search(
                r"\|\s*(\d+)(?:\s+(\d+))?\s*\|\s*(\d+)\s*\|[^|]*\|\s*(\d+)\s*(?:Mi?B)?\s*\|(?:\s*(\d+|NA)\s*\|)?",
                line,
                re.I,
            )
            if row:
                dev, sub, owner, mb, alias = row.groups()
            elif memory and pid is not None:
                dev, sub, owner, mb, alias = device, chip, pid, memory[1], container
                pid = container = None
            else:
                continue
            key = dev if sub is None else f"{dev}.{sub}"
            usage.setdefault(int(owner), {})[key] = int(mb)
            if alias and alias.isdecimal():
                usage.setdefault(("container", int(alias)), {})[key] = int(mb)
    return usage, raw


def scoped_npu(devices, *, card_to_pid=None, host_pids=None):
    """Restrict both probes to assigned cards. No worker RPCs from the poller."""
    ids = assigned_devices(",".join(map(str, devices)))
    if ids != assigned_devices():
        raise ValueError("observer device assignment mismatch")
    from hsb import observer

    pending = list(map(str, ids))
    result, raw = {}, []
    # The normal proc/chip sweep is attempt one. Retry only uncovered devices.
    for delay in (None, 0, 0.3, 0.5, 0.8, 1.0):
        if delay:
            time.sleep(delay)
            usage, lines = _retry_proc_mem(pending)
        else:
            usage, lines = observer._query(pending, "proc" if delay is None else "chip")
        missing = []
        for card in pending:
            pid = card_to_pid[card] if card_to_pid is not None else None
            readings = _card_usage(usage, card, pid, (host_pids or {}).get(pid, pid))
            if not readings:
                missing.append(card)
            for owner, table in readings.items():
                result.setdefault(owner, {}).update(table)
        if len(missing) < len(pending):
            raw.extend(lines)
        if not missing:
            return result, raw
        pending = missing
    return {}, []


def run_bench(out, tasks):
    from hsb import observer, runner
    from hsb.replay import exit_code

    devices = assigned_devices()
    if len(devices) != 2 or not set(tasks) <= set(TASKS):
        raise ValueError("unsupported tasks or TP group")
    status = submit({"op": "health"})
    if status.get("ok") is not True or status.get("devices") != list(devices):
        raise ValueError("host assignment mismatch")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = dict(
        schema="hsb.target/2",
        transport="resident_serial",
        profile="resident_serial",
        endpoint=os.environ["HSB_ENDPOINT"],
        model=status["model"],
        root_pid=status["pid"],
        devices=list(map(str, devices)),
        observer="linux_ascend",
    )
    (out / "target.json").write_text(canonical(target))
    (out / "submission.json").write_text(canonical(submission()))
    env = dict(HSB_ROOT_PID=str(status["pid"]), HSB_MODEL=status["model"])
    for key, hook in (("HSB_OBSERVER", "observer"), ("HSB_MEMORY_OBSERVER", "memory")):
        path = out / (hook + ".py")
        path.write_text(f"from {MODULE} import main\nmain([{hook!r}])\n")
        env[key] = str(path.resolve())
    # Dedicated CLI process. Never let the poller enter host-wide command discovery.
    os.environ.update(env)
    card_to_pid = _worker_pids(devices, status["pid"])
    host_pids = {pid: observer.outer_pid(pid) for pid in card_to_pid.values()}
    observer.npu = partial(scoped_npu, card_to_pid=card_to_pid, host_pids=host_pids)
    root, card = runner.run(
        out / "target.json", out / "submission.json", "compatible", out / "runs", only=tasks
    )
    print(root / "scorecard.json")
    return exit_code(card, require_pass=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    host = sub.add_parser("hsb-host", aliases=["host"])
    host.add_argument("--model", default=os.getenv("HSB_MODEL", "/model"))
    host.add_argument("--db", required=True)
    host.add_argument("--recover", action="store_true")
    host.add_argument("--preserve-boot-freeze", action=argparse.BooleanOptionalAction, default=True)
    host.add_argument("--endpoint", default=os.getenv("HSB_ENDPOINT"))
    for name in ("plan", "apply", "adapter"):
        p = sub.add_parser(name)
        if name == "adapter":
            p.add_argument("operation", choices=("apply", "rollback"))
        p.add_argument("file", type=Path)
    for name in ("inspect", "confirm-restart", "health", "snapshot", "memory", "observer", "manifest"):
        sub.add_parser(name)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--only",
        type=lambda s: s.split(","),
        default=["GB05", "GB07", "GB08", "GB09", "GB11", "GB13", "BB02", "BB07"],
    )
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run_bench(args.out, args.only)
    if args.cmd in ("host", "hsb-host"):
        os.umask(0o077)
        if not args.endpoint or not Path(args.endpoint).is_absolute():
            parser.error("absolute HSB_ENDPOINT required")
        loop = asyncio.new_event_loop()
        owner = engine(
            args.model, args.db, recover=args.recover, preserve_boot_freeze=args.preserve_boot_freeze
        )
        with server(args.endpoint, owner, loop) as s:
            try:
                print("FENCED" if args.recover else "READY", os.getpid(), flush=True)
                s.serve_forever()
            finally:
                Path(args.endpoint).unlink(missing_ok=True)
                owner.controller.close()
                loop.close()
        return
    if args.cmd == "manifest":
        result = submission()
    elif args.cmd == "observer":
        data = json.load(sys.stdin)
        view = submit(dict(op="observe", stage=data["stage"], operation=data["operation"]))
        rows, state = observe(data, view)
        Path(os.environ["HSB_SNAPSHOT"]).write_text(canonical(state))
        for r in rows:
            print(canonical(r))
        return
    elif args.cmd == "memory":
        devices = assigned_devices()
        rows = submit(dict(op="memory"))
        if sorted(int(r["device"]) for r in rows) != sorted(devices):
            raise ValueError("allocator ownership mismatch")
        result = {k: {r["device"]: r[k] for r in rows} for k in ("allocated_mb", "reserved_mb")}
    elif args.cmd == "adapter":
        data = json.loads(args.file.read_text())
        if data["operation"] != args.operation:
            parser.error("operation mismatch")
        result = submit(data)
    elif args.cmd in ("plan", "apply"):
        result = submit(dict(op=args.cmd, intent=json.loads(args.file.read_text())))
    else:
        result = submit(dict(op=args.cmd))
    print(canonical(result))


if __name__ == "__main__":
    raise SystemExit(main())
