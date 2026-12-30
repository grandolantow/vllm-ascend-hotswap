"""HW-19, isolated consumer workspace. Never make a git commit on the host."""

import ast
from dataclasses import replace
import inspect
import json
import os
import pathlib
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import time
from urllib.error import HTTPError

from vllm_ascend_hotswap.adapters.compat import RSIWorkerExtension
from vllm_ascend_hotswap.core.types import to_wire
from .common import FROZEN, atomic, file_sha, require
from . import probes
from .suites import equivalent
from vllm_ascend_hotswap.client import HotSwapClient
from vllm_ascend_hotswap.integrations.redrsi import evaluate, patch, Rejected
from vllm_ascend_hotswap import ConsistencyError


def expected_rejection(index, trial):
    pattern = (
        r"Top[-_ ]?20 (?:support or order mismatch|drift|mismatch|parity failed)|"
        r"\bKL(?: divergence)? (?:mismatch|drift|exceeded)|"
        r"(?:numerical|logits?|greedy token)[_ -](?:parity[_ -])?(?:mismatch|failed|drift)|"
        r"candidate parity missing or failed: \[\{"
        if index == 2
        else r"invalid recompile|unchanged (?:IR|FX)|no[- ]?op|identical (?:IR|FX)|dead[- ]code"
    )
    reason = trial.get("error") or trial.get("reasons")
    if trial.get("state") == "VERIFIED_TRIAL" or trial.get("verdict") in (
        "HOT_VERIFIED",
        "RECOMPILED_VERIFIED",
    ):
        return False
    return bool(re.search(pattern, str(reason), re.I))


class ColdPlugin(RSIWorkerExtension):
    def init_worker_extension(self):
        cls, _, patch = probes.source(False)
        saved = json.loads(Path("HW-19/accepted.json").read_text())
        require(saved["original_source"] == patch.original_source, "cold source drift")
        node = next(
            n
            for n in ast.walk(ast.parse(saved["new_source"]))
            if isinstance(n, ast.FunctionDef) and n.name == "forward_oot"
        )
        ns = vars(inspect.getmodule(cls)).copy()
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<cold-R1>", "exec"), ns)
        cls.forward_oot = ns["forward_oot"]


def policy(root):
    source = Path("/suite/redrsi-serve/redrsi_serve")
    target = root / "redrsi_serve"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))
    for path, prefix in FROZEN.items():
        require(
            file_sha(target / path) == file_sha(source / path)
            and file_sha(target / path).startswith(prefix),
            "consumer revision drift",
        )
    # Use the frozen function verbatim, without importing the legacy patching engine.
    src = target / "runtime/hotswap.py"
    tree = ast.parse(src.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "baseline_gain_floor"
    )
    ns = dict(json=json, pathlib=pathlib, re=re)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), "exec"), ns)
    return ns["baseline_gain_floor"]


def same_kernel(module):
    # The positive last dimension selects the same native SwiGLU kernel.
    source = module.original_source
    call = "torch_npu.npu_swiglu(x)"
    require(source.count(call) == 1, "ambiguous SwiGLU")
    return replace(module, new_source=source.replace(call, "torch_npu.npu_swiglu(x, x.ndim - 1)"))


class Consumer:
    requested_min_gain_pct = 1.2

    def __init__(self, root, index, c, golden, ids, verify, floor):
        self.run_dir = root
        self.engine_dir = root / f"engine-{index}"
        self.engine_dir.mkdir(parents=True)
        self.index = index
        self.path = f"HW-19/R{index}.json"
        self.c, self.golden, self.ids, self.verify = c, golden, ids, verify
        self.prompt = golden[0]["prompts"][0]
        self.baseline_gain_floor = floor
        self.row = dict(case=index, calls=[], gain_test=index == 1)
        self.observing = False
        self.client = HotSwapClient(self.send, ranks=range(2), mode="native", generation=c.generation)

    def send(self, command):
        action = command["action"]
        self.row["calls"].append(action)
        if action == "tx_stage":
            self.row["tx_id"] = command["tx_id"]
        try:
            result = self.c.control(**command)
        except HTTPError as exc:
            self.row[action] = dict(error=exc.read().decode())
            raise
        self.row[action] = result
        if action in ("tx_observe_start", "tx_observe_stop"):
            self.observing = result["observing"]
        atomic(self.path, self.row)
        if action == "tx_commit" and self.index == 7:
            self.row["injection"] = "discarded runtime commit ACK"
            raise ConnectionError("lost ACK")
        return result

    def git(self, *args, check=True):
        return subprocess.run(
            [
                "git",
                "-C",
                str(self.engine_dir),
                "-c",
                "user.name=HW19",
                "-c",
                "user.email=hw19@localhost",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=.git/hooks",
                *args,
            ],
            capture_output=True,
            text=True,
            check=check,
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        )

    def prepare(self, intent):
        self.row["intent"] = to_wire(intent)
        (module,) = intent.modules
        require(
            not Path(module.rel_path).is_absolute() and ".." not in Path(module.rel_path).parts,
            "source outside isolated engine",
        )
        self.git("init", "-q", "-b", "hw19")
        self.source = self.engine_dir / module.rel_path
        self.source.parent.mkdir(exist_ok=True, parents=True)
        self.source.write_text(module.original_source)
        self.git("add", ".")
        self.git("commit", "-qm", "Base")
        self.parent = self.git("rev-parse", "HEAD").stdout.strip()
        self.row.update(parent=self.parent, source_before=file_sha(self.source))
        self.source.write_text(module.new_source)
        self.row["source_after"] = file_sha(self.source)
        self.git("add", ".")
        if self.index == 6:
            hook = self.engine_dir / ".git/hooks/pre-commit"
            hook.parent.mkdir(exist_ok=True)
            hook.write_text("#!/bin/sh\necho HW19_R6_REFUSAL >&2\nexit 1\n")
            hook.chmod(0o700)

    def unit_tests(self):
        compile(self.source.read_text(), str(self.source), "exec")
        return (
            self.row["source_before"] != self.row["source_after"]
            and self.git("diff", "--cached", "--check").returncode == 0
        )

    def golden_accuracy(self):
        return self.c.completion(self.prompt, 64) == self.ids

    def untimed_jit_warmup(self):
        require(self.golden_accuracy(), "warmup drift")
        if self.index == 8:
            self.row["successor"] = to_wire(patch("Base", modules=(equivalent(3),)))
            self.client.prepare_next(self.row["successor"])

    def fast_probe(self):
        require(self.observing, "missing FastProbe window")
        return self.golden_accuracy()

    def dead_code_slo(self, fast, evidence):
        return (
            fast
            and not self.observing
            and all(
                r["graph_replays"] > 0
                and not r["decode_python_calls"]
                and r["symbol_bucket_markers"]
                and all(
                    any(v > 0 for v in cells.values()) for cells in r["symbol_bucket_markers"].values()
                )
                for r in evidence["ranks"]
            )
        )

    def measure(self, key, n, repeat=1):
        require(not self.observing, "hooks during benchmarking")
        samples = self.row[key] = []
        for _ in range(n):
            begin = time.monotonic()
            for _ in range(repeat):
                require(self.golden_accuracy(), "benchmark token drift")
            samples.append((time.monotonic() - begin) * 1000)
        return median(samples)

    def matched_wave_applicable(self):
        return self.index == 1

    def matched_wave(self):
        return self.measure("matched", 3)

    def full_benchmark(self):
        if self.index == 4:
            self.row["injection"] = "second serial decode in candidate workload"
        return self.measure("full", 5, 2 if self.index == 4 else 1)

    def external_acceptance(self, cand, evidence):
        if self.index == 8:
            end = time.monotonic() + 300
            while True:
                jobs = self.client.prepare_status()
                require(all(j["state"] in ("RUNNING", "READY") for j in jobs), "successor failed")
                if all(j["state"] == "READY" for j in jobs):
                    break
                require(time.monotonic() < end, "successor timeout")
                time.sleep(1)
            require(all(j["bundles"] and j["fx_digest"] for j in jobs), "runtime-only successor")
            self.row["ready"] = jobs
            self.client.cancel_prepare()
            require(
                all(j["state"] == "CANCELLED" and not j["bundles"] for j in self.client.prepare_status()),
                "successor leaked",
            )
        if self.index in (5, 8):
            self.row["decision"] = "controlled external rejection"
            return None
        atomic(self.path, self.row)
        return self.path

    def commit_sources(self, engine):
        result = self.git("commit", "-qm", f"R{self.index}", check=False)
        self.row["git"] = dict(
            rc=result.returncode, stderr=result.stderr, head=self.git("rev-parse", "HEAD").stdout.strip()
        )
        if self.index == 6:
            require(result.returncode and "HW19_R6_REFUSAL" in result.stderr, "pre-commit failure absent")
        return (
            result.returncode == 0
            and self.row["git"]["head"] != self.parent
            and file_sha(self.source) == self.row["source_after"]
            and not self.git("status", "--porcelain").stdout
        )

    def restore_sources(self):
        self.git("restore", "--source=HEAD", "--staged", "--worktree", ".")

    def confirm_parent(self, parent):
        return (
            self.git("rev-parse", "HEAD").stdout.strip() == self.parent
            and file_sha(self.source) == self.row["source_before"]
            and self.c.control("tx_status") == dict(head=parent, pending=False)
            and self.golden_accuracy()
        )

    def independent_cold_verify(self):
        saved = self.row["intent"]["modules"][0]
        require(self.source.read_text() == saved["new_source"], "cold source not committed")
        atomic("HW-19/accepted.json", saved)
        return self.verify(self.index)

    def accept_metrics(self, cand, ref):
        self.row.update(accepted_ms=cand, accepted_ref=ref)


def run(current, golden, ids, verify):
    root = Path("redrsi_copy")
    floor = policy(root)
    bad = probes.source(False)[2]
    good = same_kernel(bad)
    dead = replace(
        bad,
        new_source=bad.original_source.replace(
            "torch_npu.npu_swiglu(x)", "(torch_npu.npu_swiglu(x) if True else x)"
        ),
    )
    for index in (2, 3, 4, 5, 6, 8, 7, 1):
        consumer = Consumer(root, index, current(), golden, ids, verify, floor)
        row = consumer.row
        module = {2: bad, 3: dead}.get(index, good)
        intent = patch(
            "Base",
            modules=(module,),
            launch_updates={"max_num_batched_tokens": 512} if index == 5 else {},
        )
        require(consumer.golden_accuracy(), "Base accuracy")
        # Controlled workload for fault branches only. R1 always competes against
        # the unmodified single-decode Base under the original gain policy.
        repeat = 2 if index in (5, 6, 7, 8) else 1
        if repeat > 1:
            row["baseline_injection"] = "two serial Base requests to reach downstream fault"
        consumer.current_best_ms = consumer.measure("baseline", 5, repeat)
        consumer.best_wave_ms = consumer.measure("baseline_wave", 3)
        atomic(
            root / "baseline_measurements.json",
            {f"full_{i}": dict(latency_ms=t) for i, t in enumerate(row["baseline"])},
        )
        row["minimum_gain_pct"] = max(consumer.requested_min_gain_pct, floor(root))
        row["full_limit_ms"] = consumer.current_best_ms / (1 + row["minimum_gain_pct"] / 100)
        row["matched_limit_ms"] = consumer.best_wave_ms * 1.012
        try:
            row["decision"] = evaluate(
                consumer.client, consumer, intent, probes=golden, restore_probes=golden, ttl_s=900
            )
            require(index in (1, 7) and row["calls"].count("tx_commit") == 1, "unexpected commit")
            if index == 7:
                require(row["tx_status"]["record"]["decision"] == "commit", "lost ACK unresolved")
        except (HTTPError, ConsistencyError, Rejected) as exc:
            row["decision"] = str(exc)
            row["rejection"] = row.get("tx_stage", {}).get("error", str(exc))
            if index in (2, 3):
                require(expected_rejection(index, row.get("tx_stage", {})), "wrong negative rejection")
            else:
                require(
                    str(exc)
                    == {
                        4: "Full Benchmark",
                        5: "External Acceptance",
                        6: "git commit",
                        8: "External Acceptance",
                    }.get(index)
                    and row["tx_abort"]["state"] == "RESTORED",
                    f"R{index} failed: {exc}",
                )
        finally:
            if index == 8 and "tx_prepare_next" in row and "tx_cancel_prepare" not in row:
                consumer.client.cancel_prepare()
            atomic(consumer.path, row)
    return True
