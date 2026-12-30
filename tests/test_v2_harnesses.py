"""Exercise real host CLIs without Docker, torch, vLLM, network or NPUs."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import asyncio
import fcntl
from types import SimpleNamespace as NS
from unittest.mock import Mock, AsyncMock
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.dual4_ds41_rsi import ring_manager, worker
from tools.v2_950dt_verify import probes, live
from tools.dual4_ds41_rsi.event_monitor import emit, evaluate, STOP, SLOTS, REJECTS
from tools.v2_950dt_verify import common, metrics, run_stage_a

ROOT = Path(__file__).resolve().parents[1]
STAGE = "tools/v2_950dt_verify/run_stage_a.py"
RINGS = "tools/dual4_ds41_rsi/ring_manager.py"
MONITOR = "tools/dual4_ds41_rsi/event_monitor.py"


def cli(*args, rc=0):
    run = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    if run.returncode != rc:
        raise AssertionError(run.stderr + run.stdout)
    return json.loads(run.stdout) if run.stdout else None


class Temporary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Launchers(Temporary):
    def isolated(self, p, cards):
        cmd = p["docker"]
        visible = ",".join(map(str, cards))
        self.assertEqual(p["cards"], cards)
        self.assertEqual(
            [int(m[1]) for x in cmd if (m := re.fullmatch(r"--device=/dev/davinci(\d+)", x))], cards
        )
        for k in ("VAHS_ALLOWED_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
            self.assertIn(f"{k}={visible}", cmd)
        self.assertIn("--ipc=private", cmd)
        self.assertIn("--privileged", cmd)
        for flag in (
            "--cap-add=SYS_NICE",
            "--cap-add=IPC_LOCK",
            "--security-opt",
            "seccomp=unconfined",
            "memlock=-1",
            "nofile=65536:65536",
            "/usr/local/sbin:/usr/local/sbin:ro",
            "/etc/hixlep:/etc/hixlep:ro",
        ):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd.count("--ulimit"), 2)
        self.assertIn("MALLOC_ARENA_MAX=4", cmd)
        self.assertIn(f"{ROOT}:/suite/vllm-ascend-hotswap:ro", cmd)

    def test_tracks(self):
        assignments = [[0], [1], [2], [3], [4, 5], [6, 7], [0]]
        self.assertEqual(len(run_stage_a.TRACKS), 7)
        names = set()
        for track, cards in zip(run_stage_a.TRACKS, assignments):
            with self.subTest(track=track):
                p = cli(STAGE, "--track", track, "--out", self.root, "--dry-run")
                self.isolated(p, cards)
                self.assertIn(f"{ROOT.parent}/hotswap-bench:/suite/hotswap-bench:ro", p["docker"])
                self.assertEqual(p["status"], "PLANNED")
                self.assertNotIn(p["name"], names)
                names.add(p["name"])
                path = self.root / f"v2_{track}_results.json"
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest()[:12], p["sha12"])
                self.assertEqual(json.loads(path.read_text())["docker"], p["docker"])
        self.assertEqual(len(list(self.root.iterdir())), 7)

    def test_bad_cards(self):
        for cards in ("1,1", "-1,0", "3,4", "7,8", "2"):
            cli(
                STAGE,
                "--track",
                "t6_tp2_27b_rss15",
                "--cards",
                cards,
                "--out",
                self.root,
                "--dry-run",
                rc=2,
            )
        self.assertFalse(list(self.root.iterdir()))

    def test_card_override(self):
        p = cli(
            STAGE, "--track", "t6_tp2_27b_rss15", "--cards", "2", "3", "--out", self.root, "--dry-run"
        )
        self.isolated(p, [2, 3])

    def test_lease(self):
        with patch.dict(os.environ, RSI_JOB="lease"), patch("subprocess.check_output") as status:
            for line in [
                "Queue : lease (id=s00886374,",
                "Active Lease : notlease (id=s00886374,",
                "Active Lease : lease (id=other,",
            ]:
                status.return_value = line
                with self.assertRaises(RuntimeError):
                    common.lease()
            status.return_value = "Active Lease : lease (id=s00886374, expires_in=500)"
            self.assertEqual(common.lease(), status.return_value)
            for ttl in ("00:01:30", "90s", "1m29s"):
                status.return_value = f"Active Lease : lease (id=s00886374, expires_in={ttl})"
                with self.assertRaises(RuntimeError):
                    common.lease()
            status.return_value = "Active Lease : lease (id=s00886374, expires_in=01:05:00)"
            self.assertEqual(common.lease(), status.return_value)
            status.return_value = "No process in device."
            common.idle(common.smi([2, 3]))
            self.assertEqual(
                [c.args[0][-2:] for c in status.call_args_list[-2:]], [["-i", "2"], ["-i", "3"]]
            )

    def test_failed_live_run_cleans_owned_container(self):
        p = run_stage_a.plan("t1_lazy_plan_ab", self.root)
        with (
            patch.object(run_stage_a, "lease", return_value="active"),
            patch.object(run_stage_a, "smi", return_value={"0": "No process in device."}),
            patch("subprocess.check_output", side_effect=["cid", "sha256:" + "a" * 64]),
            patch("subprocess.Popen") as child,
            patch("subprocess.run") as run,
        ):
            child.return_value.communicate.return_value = ("1", None)
            result = run_stage_a.run(p, self.root, False)
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(run.call_args.args[0], ["docker", "rm", "-f", "cid"])

    def test_rings(self):
        plans = cli(RINGS, "--dry-run", "--out", self.root)["rings"]
        self.assertEqual(len(plans), 2)
        a, b = plans
        for i, p in enumerate(plans):
            self.isolated(p, list(range(4 * i, 4 * i + 4)))
            self.assertIn("--shm-size=256g", p["docker"])
            self.assertEqual(p["topology"], dict(dp=4, tp=1, ep=4))
            self.assertIn("VAHS_ENABLE_CANN_ALLGATHER_GUARD=1", p["docker"])
            self.assertIn("--cpunodebind=" + p["numa"], p["docker"])
            self.assertTrue(
                json.loads(p["flags"][p["flags"].index("--engram-config") + 1])["cpu_offload"]
            )
            self.assertIn(p["cache"] + ":/cache", p["docker"])
            self.assertTrue(p["model"].endswith("DeepSeek-V4.1-Flash-1214"))
        self.assertFalse(set(a["ports"].values()) & set(b["ports"].values()))
        self.assertEqual((a["numa"], b["numa"]), ("0,1", "2,3"))
        self.assertNotEqual(a["cache"], b["cache"])
        self.assertEqual([x["ports"]["http"] for x in plans], [31971, 31981])
        self.assertEqual([x["profile"] for x in plans], ["LAT-INT", "TPUT-BATCH"])
        self.assertFalse(list(self.root.iterdir()))

    def test_ring_commands(self):
        for cmd in ("health", "benchmark", "apply_patch", "rollback", "stop", "start"):
            self.assertEqual(cli(RINGS, cmd, "--dry-run")["command"], cmd)

    def test_demo_cpu(self):
        result = cli("examples/v2_demos/demo_01_zero_tax_2pc_cpu.py", "--json")
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["escaped_l4"]), 3)
        self.assertEqual(len(result["elf64_rejected"]), 5)
        for i, p in enumerate(result["plans"].values(), 1):
            self.assertEqual(p["captures"], i)
            self.assertTrue(p["lazy_attach"] and p["commit_clean"] and p["rollback_clean"])

    def test_demo_device(self):
        result = cli("examples/v2_demos/demo_02_vllm_ascend_950dt.py", "--dry-run", "--json")
        self.assertTrue(result["dry_run"])
        self.assertEqual([p["track"] for p in result["tracks"]], ["t1_lazy_plan_ab", "t3_ascendc_so"])


class Transactions(Temporary):
    def setUp(self):
        super().setUp()
        self.work = self.root / SLOTS[0]
        self.work.mkdir()
        self.patch = dict(
            intent=dict(slots={"attention@1": common.MARKER}),
            probes=[{"expected_digest": "candidate"}],
            restore_probes=[{"expected_digest": "boot"}],
        )
        self.version = "Base"
        self.sent = []
        self.n = 4
        self.reject = False

    def rows(self):
        return [
            dict(
                rank=i,
                version=self.version,
                incarnation=dict(incarnation_epoch=0, pid=100 + i),
                logical_state=dict(weight_content_digest="weights"),
                compiler_witness=None,
                dynamo_graph_breaks_delta=0,
            )
            for i in range(4)
        ]

    def control(self, op, **args):
        if op == "tx_inspect":
            return self.rows()
        if op == "tx_status":
            return dict(pending=False, head=self.version)
        if op == "check_cleanliness":
            return dict(ok=True, results=[dict(clean=True) for _ in range(4)])
        self.assertIn(op, ("tx_apply", "tx_rollback"))
        self.sent.append(args)
        if self.reject:
            return dict(verdict="REJECTED", reasons=["parity"])
        self.version = "Base" if op == "tx_rollback" else "Candidate"
        for i in range(4):
            common.atomic(
                self.work / f"worker_{i}.json",
                dict(
                    rank=i,
                    pid=100 + i,
                    device=str(i),
                    device_mb=12,
                    tx_id=op,
                    version=self.version,
                    pid_preserved=True,
                    all_restored=True,
                    infer_hits=None if op == "tx_rollback" else 3,
                    replays_delta=3,
                    decode_py_calls=0,
                ),
            )
        return dict(
            verdict="HOT_VERIFIED",
            version=self.version,
            tx_id=op,
            effective_tier=2,
            phase_timings={},
            witness=dict(ok=True, ranks=self.rows()[: self.n]),
        )

    def test_apply_and_reverse_probes(self):
        ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        self.assertTrue((self.work / "active.json").exists())
        ring_manager.transaction(self, self.work, "rollback", None)
        self.assertFalse((self.work / "active.json").exists())
        self.assertEqual(
            self.sent[1], dict(probes=self.patch["restore_probes"], restore_probes=self.patch["probes"])
        )
        events = list(map(json.loads, (self.work / "hotswap_events.jsonl").read_text().splitlines()))
        self.assertEqual([e["witness"]["min_rank_infer_hits"] for e in events], [3, None])
        self.assertEqual([e["issue_classification"]["severity"] for e in events], ["NONE", "NONE"])
        self.assertFalse(evaluate(self.root)["breaker_tripped"])

    def test_partial_commit(self):
        self.n = 3
        res = ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        self.assertEqual(res["verdict"], "UNVERIFIED")
        self.assertEqual(evaluate(self.root)["p0_sfs_count"], 1)

    def test_reject_before_rpc(self):
        self.patch["intent"]["slots"]["attention@1"] = "def broken("
        res = ring_manager.transaction(None, self.work, "apply_patch", self.patch)
        self.assertTrue(res["server_untouched"])
        issue = json.loads((self.work / "hotswap_events.jsonl").read_text())["issue_classification"]
        self.assertEqual(issue["code"], "AGENT_SYNTAX_ERROR")
        self.assertEqual(issue["root_error_sig"], "SyntaxError")
        self.assertEqual(evaluate(self.root)["p1_counts"], {})

    def test_clean_abort(self):
        self.reject = True
        ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        event = json.loads((self.work / "hotswap_events.jsonl").read_text())
        self.assertTrue(event["clean_rollback"])
        self.assertFalse(event["server_untouched"])
        self.assertEqual(event["issue_classification"]["severity"], "NON_ISSUE")

    def test_watchdog_lock_and_timeout_classification(self):
        from urllib.error import URLError

        ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        client = Mock()

        def during_benchmark(*args):
            data = ring_manager.sample(client, self.work)
            self.assertEqual(data["resources"]["rank_sample"], "last_transaction")
            client.open.assert_not_called()

        with patch.object(ring_manager, "_benchmark", side_effect=during_benchmark):
            ring_manager.benchmark(client, {}, self.work)

        def timeout(*args, **kwargs):
            self.assertEqual(kwargs["timeout"], 30)
            with (self.work / ".bench.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise URLError(TimeoutError("timed out"))

        for error in (timeout, TimeoutError("timed out")):
            client.open.side_effect = error
            data = ring_manager.sample(client, self.work)
            self.assertEqual(data["resources"]["rank_sample"], "last_transaction")
        events = list(map(json.loads, (self.work / "hotswap_events.jsonl").read_text().splitlines()))
        self.assertEqual(len(events), 3)
        for event in events[1:]:
            issue = event["issue_classification"]
            self.assertEqual(issue["severity"], "P2_ENV")
            self.assertEqual(issue["code"], "ENV_WATCHDOG_RSS_TIMEOUT")
        self.assertFalse(evaluate(self.root)["p1_counts"])
        client.open.side_effect = ConnectionResetError("reset")
        ring_manager.sample(client, self.work)
        self.assertEqual(sum(evaluate(self.root)["p1_counts"].values()), 1)

    def test_control_http_failure_preserves_trial_and_diagnoses_pending(self):
        from urllib.error import HTTPError

        self.patch["intent"]["requested_tier"] = "L2_HOT_GRAPH"
        for pending, code in ((False, "HSW_UNEXPECTED_CONTROL_500"), (True, "HSW_RECOVERY_FENCE_TRIP")):
            client = Mock()
            client.control.side_effect = [
                self.rows(),
                HTTPError("http://localhost", 500, "control", {}, None),
                {"pending": pending},
            ]
            result = ring_manager.transaction(client, self.work, "apply_patch", self.patch)
            client.control.assert_called_with("tx_status")
            self.assertEqual(result["verdict"], "RECOVERY_REQUIRED" if pending else "UNVERIFIED")
            event = json.loads((self.work / "hotswap_events.jsonl").read_text().splitlines()[-1])
            issue = event["issue_classification"]
            self.assertEqual((issue["severity"], issue["code"]), ("P1_INFRA", code))
            self.assertEqual(issue["root_error_sig"], "HTTPError")
            self.assertEqual(event["tier"], "L2")
            path = self.work / event["artifact_refs"]["candidate_diff"]
            self.assertEqual(path.stem, event["trial_id"])
            self.assertEqual(json.loads(path.read_text()), self.patch)
        self.assertIn(SLOTS[0], evaluate(self.root)["fences"])
        self.assertFalse((self.work / "active.json").exists())

    def test_untouched_rejections_keep_distinct_causes_and_tiers(self):
        def reject(reason, tier, **extra):
            def control(op, **kwargs):
                if op == "tx_apply":
                    return dict(
                        verdict="REJECTED",
                        error=reason,
                        effective_tier=tier,
                        server_untouched=True,
                        **extra,
                    )
                return self.control(op, **kwargs)

            client = NS(control=control)
            ring_manager.transaction(client, self.work, "apply_patch", self.patch)
            return json.loads((self.work / "hotswap_events.jsonl").read_text().splitlines()[-1])

        fingerprints = []
        for reason, tier in (
            ("missing live operator", 2),
            ("runtime exceeds boot envelope", "l2"),
            ("missing live operator", "L3_RUNTIME_RECONFIG"),
        ):
            event = reject(reason, tier)
            issue = event["issue_classification"]
            self.assertIn(event["tier"], ("L2", "L3"))
            self.assertEqual(issue["severity"], "P1_INFRA")
            self.assertEqual(issue["root_error_sig"], reason)
            self.assertNotEqual(issue["code"], "AGENT_SYNTAX_ERROR")
            fingerprints.append(issue["fingerprint"])
        self.assertEqual(len(set(fingerprints)), 3)
        for reason, code in (
            ("invalid schema", "AGENT_SCHEMA_REJECT"),
            ("max_num_seqs out of range", "AGENT_RANGE_REJECT"),
            ("initialization change", "AGENT_L4_ESCALATED"),
        ):
            issue = reject(reason, 4, needs_cold_restart="initialization" in reason)[
                "issue_classification"
            ]
            self.assertEqual((issue["code"], issue["severity"]), (code, "NON_ISSUE"))
        self.assertEqual(evaluate(self.root)["distinct_p1_fingerprints"], 3)

    def test_fenced_heartbeat_is_one_incident(self):
        from io import BytesIO
        from urllib.error import HTTPError
        from unittest.mock import Mock

        ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        c = Mock()

        def fenced(*args, **kwargs):
            raise HTTPError("http://localhost", 503, "fenced", {}, BytesIO(b"RECOVERY_REQUIRED"))

        c.open.side_effect = fenced
        for _ in range(6):
            self.assertEqual(
                ring_manager.sample(c, self.work)["resources"]["rank_sample"], "last_transaction"
            )
        state = evaluate(self.root)
        self.assertFalse(state["breaker_tripped"])
        self.assertEqual(sum(state["p1_counts"].values()), 1)
        self.assertIn(SLOTS[0], state["fences"])

    def test_heartbeat_rank_identity(self):
        ring_manager.transaction(self, self.work, "apply_patch", self.patch)
        rows = [
            dict(telemetry=dict(rank=i, pid=100 + i, device=str(i), device_mb=99))
            for i in reversed(range(4))
        ]
        data = ring_manager.telemetry(self.work, fresh=rows)
        self.assertEqual(data["resources"]["per_card_hbm_mb"]["2"], 99)
        rows[0]["telemetry"]["pid"] = 500
        with self.assertRaises(RuntimeError):
            ring_manager.telemetry(self.work, fresh=rows)


class Breaker(Temporary):
    def add(self, i=0, **fields):
        return emit(self.root / SLOTS[i], "apply", **fields)

    def test_rollback_memory_thresholds_and_strict_resources(self):
        for key, value, leak in (
            ("max_rank_alloc_delta_mb", 4.0, False),
            ("max_rank_alloc_delta_mb", 4.001, True),
            ("max_rank_reserved_delta_mb", 64.0, False),
            ("max_rank_reserved_delta_mb", 64.001, True),
            ("max_resident_banks", 3, True),
            ("fd_delta_from_boot", 1, True),
            ("memory_leak", True, True),
        ):
            with self.subTest(key=key, value=value):
                row = emit(self.root / SLOTS[0], "rollback", resources={key: value})
                issue = row["issue_classification"]
                self.assertEqual(issue["code"], "HSW_MEMORY_LEAK" if leak else None)
                self.assertEqual(issue["counts_toward_breaker"], leak)

    def test_warmup_offsets_and_rolling_leak_across_monitor_restarts(self):
        def rollback(slot, allocation):
            emit(
                self.root / SLOTS[slot],
                "rollback",
                resources=dict(max_rank_alloc_delta_mb=allocation, max_rank_reserved_delta_mb=2.0),
            )

        for _ in range(7):
            rollback(0, 0.033)
            rollback(1, 1.09)
        self.assertEqual(evaluate(self.root)["p1_counts"], {})
        for allocation in (0.25, 0.75, 1.5, 2.25):
            rollback(0, allocation)
            rollback(1, 1.09)
            self.add(resources=dict(max_rank_alloc_delta_mb=99))
            self.assertFalse(evaluate(self.root)["p1_counts"])
        rollback(0, 3.0)
        state = evaluate(self.root)
        self.assertEqual(sum(state["p1_counts"].values()), 1)
        self.assertEqual(state["last_rollback_growth"][SLOTS[0]]["code"], "HSW_MEMORY_LEAK")
        self.assertEqual(state["rollback_alloc_history"][SLOTS[0]], [0.75, 1.5, 2.25, 3.0])
        self.assertEqual(state["rollback_alloc_history"][SLOTS[1]], [1.09] * 4)
        self.assertEqual(evaluate(self.root)["p1_counts"], state["p1_counts"])
        rollback(0, 3.0)
        rollback(0, 3.75)
        self.assertEqual(evaluate(self.root)["p1_counts"], state["p1_counts"])

    def test_immediate_p0_and_exit(self):
        self.add(code="HSW_SILENT_BYPASS")
        self.assertTrue(cli(MONITOR, "--out", self.root, "--once", rc=42)["breaker_tripped"])
        self.assertTrue((self.root / STOP).is_file())
        self.assertEqual(evaluate(self.root)["p0_sfs_count"], 1)

    def test_distinct_across_slots(self):
        for i in range(4):
            self.add(i % 2, code="HSW_MEMORY_LEAK", root_error_sig=str(i))
            state = evaluate(self.root)
            self.assertEqual(state["distinct_p1_fingerprints"], i + 1)
            self.assertEqual((self.root / STOP).exists(), i == 3)

    def test_repeat_boundary(self):
        for n in range(1, 6):
            self.add(code="HSW_COLLECTIVE_RPC_TIMEOUT")
            emit(self.root / SLOTS[0], "heartbeat")
            self.assertEqual(evaluate(self.root)["breaker_tripped"], n == 5)

    def test_nonconsecutive(self):
        for i in range(8):
            self.add(root_error_sig=str(i % 2), code="HSW_MEMORY_LEAK")
        self.assertFalse(evaluate(self.root)["breaker_tripped"])

    def test_fence_boundary(self):
        ts = self.add(verdict="RECOVERY_REQUIRED")["mono_ns"]
        self.assertFalse(evaluate(self.root, ts + 300_000_000_000)["breaker_tripped"])
        self.assertTrue(evaluate(self.root, ts + 300_000_000_001)["breaker_tripped"])

    def test_confirmed_recovery(self):
        ts = self.add(verdict="RECOVERY_REQUIRED")["mono_ns"]
        emit(self.root / SLOTS[0], "confirm_restart", verdict="RECOVERED")
        self.assertFalse(evaluate(self.root, ts + 400_000_000_000)["breaker_tripped"])

    def test_rejections(self):
        for code in REJECTS:
            for proof in (dict(server_untouched=True), dict(clean_rollback=True)):
                event = self.add(code=code, **proof)
                self.assertFalse(event["issue_classification"]["counts_toward_breaker"])
        self.assertEqual(evaluate(self.root)["p1_counts"], {})
        self.add(code="AGENT_SYNTAX_ERROR", cleanliness={"all_restored": False})
        self.assertEqual(evaluate(self.root)["distinct_p1_fingerprints"], 1)

    def test_independent_check(self):
        self.add(verdict="HOT_VERIFIED", witness={"min_rank_infer_hits": 0})
        path = self.root / SLOTS[0] / "hotswap_events.jsonl"
        row = json.loads(path.read_text())
        row["issue_classification"] = {"severity": "NONE"}
        path.write_text(json.dumps(row) + "\n")
        self.assertTrue(evaluate(self.root)["breaker_tripped"])

    def test_truncated_stream(self):
        self.add(code="HSW_MEMORY_LEAK")
        evaluate(self.root)
        (self.root / SLOTS[0] / "hotswap_events.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "truncated"):
            evaluate(self.root)

    def test_concurrent_append(self):
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: self.add(detail=str(i) * 5000), range(16)))
        path = self.root / SLOTS[0] / "hotswap_events.jsonl"
        events = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["seq"] for r in events], list(range(1, 17)))
        self.assertEqual(len({e["event_id"] for e in events}), 16)
        self.assertTrue(all(e["schema_version"] == "v2.hotswap_event/2" for e in events))
        self.assertEqual(evaluate(self.root)["events"], 16)


class Metrics(unittest.TestCase):
    def test_engine_core_from_worker_parents(self):
        pids = [(101, 55), (102, 55)]
        self.assertEqual(metrics.engine_pid(pids, {"ok": True}, 30), 55)
        for rows, ack in [
            (pids, dict(ok=True, pid=98)),
            ([(101, 30), (102, 30)], dict(ok=True)),
            ([(101, 55), (102, 56)], dict(ok=True)),
            (pids, dict(ok=False)),
        ]:
            with self.assertRaises(RuntimeError):
                metrics.engine_pid(rows, ack, 30)

    def test_replay_kernels(self):
        base = dict(aa_noise=0,tpot_ms=[2] * 5, kernels=700, tokens=[1] * 256)
        delta = dict(base, kernels=701)
        self.assertEqual(metrics.compare(base, delta, True)["dk"], 1)
        with self.assertRaises(RuntimeError):
            metrics.compare(base, delta)
        with self.assertRaises(RuntimeError):
            metrics.compare(base, dict(base, tokens=[1] * 255))

    def test_qt01(self):
        base = [[{str(i): -float(i) for i in range(20)} for _ in range(16)] for _ in range(16)]
        self.assertEqual(metrics.qt01(base, base)["kl_max"], 0)
        changed = deepcopy(base)
        changed[-1][-1]["19"] -= 0.0001
        with self.assertRaises(RuntimeError):
            metrics.qt01(base, changed)

    def test_tail_slope(self):
        rows = [
            dict(
                processes={
                    name: dict(pid=j, VmRSS=10000, fd=9, maps=5)
                    for j, name in enumerate(("driver", "engine_core", "worker0", "worker1"))
                },
                devices=[
                    dict(pid=j, device=j, allocated_mb=4, reserved_mb=6, device_mb=7) for j in range(2)
                ],
                tpot_ms=1,aa_noise=0,
            )
            for _ in range(15)
        ]
        self.assertEqual(metrics.convergence(rows)["slope_kib"], 0)
        for key in ("driver", "engine_core"):
            rows[-1]["processes"][key]["maps"] += 2
        rows[-1]["processes"]["worker0"]["maps"] -= 1
        metrics.convergence(rows)
        for key in ("worker1", "driver", "engine_core"):
            bad = deepcopy(rows)
            bad[-1]["processes"][key]["maps"] += 1
            with self.assertRaises(RuntimeError):
                metrics.convergence(bad)
        for row in rows[10:]:
            row["tpot_ms"] = 0.96
        with self.assertRaises(RuntimeError):
            metrics.convergence(rows)
        for row in rows[10:]:
            row["tpot_ms"] = 1.02
        with self.assertRaises(RuntimeError):
            metrics.convergence(rows)
        for row in rows:
            row["aa_noise"]=.025
        self.assertGreater(metrics.convergence(rows)["aa_noise"], 0.02)
        for i, row in enumerate(rows):
            row["processes"]["worker1"]["VmRSS"] += 513 * i
        with self.assertRaises(RuntimeError):
            metrics.convergence(rows)


class LiveFixes(Temporary):
    def test_cann_order(self):
        boot = common.BOOT.replace("/usr/local/Ascend", str(self.root))
        cmd = ["bash", "-c", boot, "test", "printenv", "FOUND"]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
        for name in ("ascend-toolkit", "ascend-toolkit/latest", "cann-9.3", "cann"):
            path = self.root / name / "set_env.sh"
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(f"export FOUND={name}")
            self.assertEqual(subprocess.check_output(cmd, text=True).strip(), name)

    def test_detach_trace_fallback(self):
        raw = NS(profiler=object())
        self.assertTrue(probes.probe(raw, "profile_detach"))
        self.assertIsNone(raw.profiler)
        f = self.root / "trace_view.json"
        f.write_text(
            json.dumps(
                dict(
                    traceEvents=[
                        dict(ph="X", name="CPU", dur=100, cat="cpu_op"),
                        dict(ph="X", name="Add", dur=2, cat="kernel"),
                    ]
                )
            )
        )
        self.assertEqual(probes.kernels([f])["duration_us"], {"Add": 2})
        csv = self.root / "kernel_details.csv"
        csv.write_text("Name,Duration(us)\nMul,7\n")
        self.assertEqual(probes.kernels([csv, f])["duration_us"], {"Mul": 7})

    def test_detach_order(self):
        for arm in ("lazy", "vanilla"):
            events = []

            def record(*args, **kwargs):
                events.append("detach")
                return [True]

            s = NS(
                arm=arm,
                tp=1,
                trace=self.root,
                rpc=record,
                tokens=Mock(),
                llm=NS(
                    start_profile=lambda: events.append("start"),
                    stop_profile=lambda: events.append("stop"),
                    collective_rpc=record,
                ),
            )
            with patch.object(
                probes,
                "kernels",
                side_effect=[
                    {"count": 1, "sequences": [["p"]]},
                    {"count": 17, "sequences": [["p"] + ["k"] * 16]},
                ],
            ):
                self.assertEqual(live.Session.profile(s)["kernels"], 1)
            self.assertEqual(events, ["start", "stop", "detach"] * 2)

    def test_hook_and_text_attention(self):
        model = NS(
            named_modules=lambda: [
                (f"model.{x}.self_attn", x) for x in ("vision", "visual", "vision_model", "text")
            ]
        )
        self.assertEqual(probes.attention(model), "text")
        runner = NS(vllm_config=NS(compilation_config=NS(cache_dir=str(self.root))))
        raw = NS(model_runner=runner, _hybridrsi=NS(hook=None))
        self.assertEqual(probes.compiler_hook(raw).ops, ("AscendRMSNorm",))
        raw._hybridrsi.hook = object()
        self.assertIs(probes.compiler_hook(raw), raw._hybridrsi.hook)

    def test_lazy_hbm_boundary(self):
        for delta in (0, 1):
            s = NS(
                topology=dict(mode=0),
                reference=lambda name:dict(process=name,topology={},tpot_ms=[1]*5,hbm_mb=100),
                steady=lambda: dict(hbm_mb=100 + delta), switch=AsyncMock(side_effect=StopIterationProbe)
            )
            with (
                patch.object(live, "read", return_value={"N0": {"hbm_mb": 100}}),
                patch.object(metrics, "compare", return_value={}),
            ):
                with self.assertRaises(StopIterationProbe if delta == 0 else RuntimeError):
                    asyncio.run(live.Session.lazy(s))

    def test_x1a_before_switch(self):
        s = NS(
            arm="norm",noise=0,reference=lambda name:dict(canaries=[]),
            rpc=Mock(),
            cold_qt=Mock(),
            steady=Mock(return_value={}),
            negative=AsyncMock(),
            switch=AsyncMock(side_effect=StopIterationProbe),
        )
        with (
            patch.object(live, "read", return_value={"canaries": []}),
            patch.object(live, "atomic"),
            patch.object(probes, "source", return_value=(None, None, object())),
        ):
            with self.assertRaises(StopIterationProbe):
                asyncio.run(live.Session.compiled(s))
        self.assertIs(s.negative.await_args.args[0].requested_recapture, False)
        self.assertIsNone(s.switch.await_args.args[0].requested_recapture)

    def test_w8_fusion_boundary(self):
        from vllm_ascend_hotswap import ConsistencyError

        counts = dict(
            fusible_add_rmsnorm_quant_edges=127,
            add_rmsnorm_quant_norms=127,
            add_rmsnorm_quant_boundaries=1,
            fusible_qknorm_rope_edges=128,
            qknorm_rope_norms=128,
            qknorm_rope_pairs=64,
        )
        metrics.w8_fusions(counts)
        for extra in (
            dict(unclassified_norms=1),
            dict(add_rmsnorm_quant_boundaries=2),
            dict(add_rmsnorm_quant_norms=126, fusible_add_rmsnorm_quant_edges=126),
            dict(qknorm_rope_norms=127, fusible_qknorm_rope_edges=127),
        ):
            with self.assertRaises((ConsistencyError, RuntimeError)):
                metrics.w8_fusions(counts | extra)

    def test_native_tolerance(self):
        self.assertTrue(metrics.native_parity(0.001, 0.001, 0, [1], [1]))
        self.assertFalse(metrics.native_parity(0.00101, 0.00101, 0, [1], [1]))
        self.assertFalse(metrics.native_parity(0.01, 0.01, 0, [2], [1]))
        self.assertFalse(metrics.native_parity(0, 0, 0.0001, [1], [1]))
        self.assertTrue(metrics.native_parity(0.3, 0, 0, [2], [1], 0.25))
        self.assertFalse(metrics.native_parity(0.25, 0, 0, [2], [1], 0.25))
        self.assertFalse(metrics.native_parity(0.3, 0.001, 0, [2], [1], 0.25))

    def test_task_latencies(self):
        times = dict(T_verified=[7, 8], T_op_ack=[3, 4])
        self.assertEqual(
            metrics.task_timings(dict(tasks={"GB11": dict(times, verdict="PASS")})), {"GB11": times}
        )

    def test_numa_and_preflight(self):
        mem = "Node 0 MemFree: 100 kB\nNode 0 FilePages: 200 kB\nNode 0 Active(file): 200 kB"
        self.assertEqual(ring_manager.numa_kib(mem), 300)
        with patch.dict(
            os.environ,
            STAGE_B_NUMA_A="4,5",
            STAGE_B_NUMA_B="6,7",
            STAGE_B_MODEL="/data/alt",
            STAGE_B_IMAGE="custom",
        ):
            plans = cli(RINGS, "start", "--dry-run", "--language-model-only")["rings"]
        self.assertEqual([p["numa"] for p in plans], ["4,5", "6,7"])
        for p in plans:
            self.assertIn("custom", p["docker"])
            self.assertIn("--language-model-only", p["flags"])
            self.assertIn("/data/alt:/data/alt:ro", p["docker"])
        with (
            patch.object(
                Path,
                "read_text",
                return_value="MemAvailable: 999999999 kB\n" + mem.replace("200", "200000000"),
            ),
            patch("subprocess.run") as run,
            patch.object(ring_manager, "smi", return_value={"1": "No process in device."}),
        ):
            ring_manager.preflight(plans)
        cmd = run.call_args.args[0]
        for item in (
            common.BOOT,
            "custom",
            "/usr/local/Ascend/driver",
            "/usr/local/Ascend/firmware",
            "/usr/local/dcmi",
            "/usr/local/sbin",
            "/etc/ascend_install.info",
        ):
            self.assertIn(item if not item.startswith("/") else f"{item}:{item}:ro", cmd)

    def test_workloads(self):
        for i, n, out in [(0, 4096, 256), (1, 16384, 512)]:
            p = ring_manager.plan(i, self.root)
            a, b = ring_manager.prompts(p, 2)
            self.assertEqual((len(a), len(b), p["output_tokens"]), (n, n, out))
            k = n * 95 // 100 if i else 0
            self.assertEqual(a[:k], b[:k])
            self.assertNotEqual(a[k], b[k])
        p = cli(
            RINGS,
            "benchmark",
            "--dry-run",
            "--image",
            "image1",
            "--model",
            "/data/test",
            "--input-tokens",
            "64",
            "--output-tokens",
            "8",
            "--concurrency",
            "1,2",
        )["rings"][1]
        self.assertEqual((p["image"], p["model"], p["concurrency"]), ("image1", "/data/test", [1, 2]))
        c = Mock()
        c.completion.return_value = dict(itl_ms=[1, 1], tokens=8, tpot_ms=1)
        ring_manager.benchmark(c, p, self.root / SLOTS[1])
        self.assertEqual(c.completion.call_count, 3)
        for call in c.completion.call_args_list:
            self.assertEqual((len(call.args[0]), call.args[1]), (64, 8))

    def test_rebaseline_rpc_and_reclaim_before_every_rollback_sample(self):
        from vllm_ascend_hotswap.cli import attach_control

        obj = worker.RingWorker()
        w = obj._hybridrsi = NS(
            identity=NS(rank=0, dp_rank=0),
            logical=NS(version="Base"),
            _active_tx_id=None,
            shadow=None,
            plan=NS(rollback=False),
            banks=NS(committed_banks={}),
            assert_post_tx_clean=Mock(),
        )
        obj.vahs_delta = {}
        events = []
        npu = NS(empty_cache=lambda: events.append("empty_cache"))

        def memory():
            events.append("sample")
            return dict(
                allocated_mb=10 if len(events) == 1 else 11.09,
                reserved_mb=12,
                rss_kib=10,
                maps_count=1,
                fd_count=2,
            )

        async def call(method, *args):
            if method == "orsi_drain_status":
                return [dict(ok=True, running=0, waiting=0, unfinished=0, batch_queue=0)]
            self.assertEqual(method, "collective_rpc")
            name, _, params, kwargs = args
            return [[getattr(obj, name)(*params, **kwargs)]]

        async def payload():
            return {"action": "rebaseline_memory"}

        app = NS(
            state=NS(engine_client=NS(engine_core=NS(call_utility_all_async=call))),
            add_api_route=Mock(),
            add_middleware=Mock(),
        )
        with (
            patch.dict(sys.modules, torch=NS(npu=npu)),
            patch.dict(
                os.environ,
                VAHS_CONTROL_TOKEN="test",
                VAHS_CMD_DIR=str(self.root),
                VAHS_ENGINE_GENERATION="g",
            ),
            patch.object(worker, "atomic") as write,
            patch.object(worker, "hsb_memory", side_effect=memory),
            patch.object(
                worker.HybridRsiVllmExtension, "hybridrsi_control", return_value={"tx_id": "tx"}
            ),
        ):
            obj.hybridrsi_control("install")
            self.assertEqual(obj.vahs_boot["allocated_mb"], 10)
            attach_control(app)
            endpoint = app.add_api_route.call_args.args[1]
            result = asyncio.run(
                endpoint(NS(app=app, headers={"authorization": "Bearer test"}, json=payload))
            )
            self.assertTrue(result["ok"])
            self.assertEqual(obj.vahs_boot["allocated_mb"], 11.09)
            self.assertFalse(obj.hybridrsi_control("rebaseline_memory")["ok"])
            self.assertEqual(events, ["sample", "empty_cache", "sample"])
            for tier, version, rollback in ((1, "Base", False), (2, "parent", True), (3, "Base", True)):
                events.clear()
                w.plan = NS(effective_tier=tier, rollback=rollback)
                w.logical.version = version
                obj.hybridrsi_control("commit")
                self.assertEqual(events, ["empty_cache", "sample"])
                self.assertEqual(write.call_args.args[1]["alloc_delta_mb"], 0)
            events.clear()
            w.logical.version, w.plan.rollback = "candidate", False
            obj.hybridrsi_control("commit")
            self.assertEqual(events, ["sample"])

    def test_runtime_only(self):
        obj = worker.RingWorker()
        obj._hybridrsi = NS(
            identity=NS(rank=0),
            plan=NS(
                effective_tier=3,
                rollback=False,
                recapture_decode_graph=False,
                recapture_clean_graph=False,
            ),
            intent=NS(slots={}, modules=(), base_version="Base"),
        )
        row = dict(
            version="V",
            markerless=True,
            device_markers={},
            infer_call_counts={},
            runtime_readback={"cuda_graph_bs": [1]},
            graph_replays=0,
            decode_python_calls=0,
            graph_map={},
            incarnation={},
        )
        obj.vahs_post = row
        with patch.object(worker.HybridRsiVllmExtension, "hybridrsi_control", return_value=row):
            obj.hybridrsi_control("active")
        self.assertIsNone(obj.vahs_delta["infer_hits"])
        self.assertTrue(obj.vahs_delta["runtime_readback_ok"])
        for tier, expected in [("L3", "NONE"), ("L2", "P0_SFS")]:
            e = emit(
                self.root / SLOTS[0],
                "apply",
                tier=tier,
                verdict="HOT_VERIFIED",
                ranks=[dict(rank=i, **obj.vahs_delta) for i in range(4)],
                witness=dict(min_rank_graph_replays=0),
            )
            self.assertEqual(e["issue_classification"]["severity"], expected)

    def test_env_zero_weight(self):
        for i in range(8):
            e = emit(
                self.root / SLOTS[0],
                "heartbeat",
                **(dict(code="ENV_THERMAL") if i % 2 else dict(severity="P2_ENV", code="THERMAL")),
            )
            self.assertEqual(e["issue_classification"]["severity"], "P2_ENV")
        self.assertEqual(evaluate(self.root)["p1_counts"], {})

    def test_rollback_drift(self):
        for k, v in (
            ("candidate_hits", 1),
            ("qt01_kl", 0.000101),
            ("max_abs_logit_diff_vs_base", 1e-9),
            ("qt01_kl", 0.0001),
        ):
            e = emit(
                self.root / SLOTS[0],
                "rollback",
                verdict="HOT_VERIFIED",
                ranks=[dict(rank=i) for i in range(4)],
                witness={k: v},
            )
            self.assertEqual(
                e["issue_classification"]["code"], None if v == 0.0001 else "HSW_SILENT_BYPASS"
            )
        self.assertEqual(evaluate(self.root)["p0_sfs_count"], 3)


class StopIterationProbe(Exception):
    """Stop the simulated transaction at its first positive switch."""


class WaveA1(Temporary):
    def test_tpot_bounds(self):
        base = dict(aa_noise=.00026,tpot_ms=[1.00026, 1, 1.00026, 1, 1], kernels=20, tokens=[1] * 256)
        for ratio in (0.99, 1.0, 1.01):
            metrics.compare(base, dict(base, tpot_ms=[ratio] * 5))
        for ratio in (0.9499, 0.95, 0.9893, 1.0101):
            with self.assertRaises(RuntimeError):
                metrics.compare(base, dict(base, tpot_ms=[ratio] * 5))
        self.assertTrue(metrics.tpot_ok(1.02, 0.02))
        self.assertFalse(metrics.tpot_ok(0.94, 0.08))

    def test_w8_profiler_jitter(self):
        for delta in (0, 1):
            metrics.check_w8_tax(delta, 0.99, 0.00026)
        for delta in (-0.5, -0.0625, 1.25, 1.5):
            with self.assertRaises(RuntimeError):
                metrics.check_w8_tax(delta, 1, 0.00026)
        for delta, ratio in ((-0.51, 1), (1.51, 1), (76, 1), (0, 0.94), (1, 1.02)):
            with self.assertRaises(RuntimeError):
                metrics.check_w8_tax(delta, ratio, 0.00026)

    def test_launch_budgets(self):
        llm = Mock()
        with patch.dict(sys.modules, vllm=NS(LLM=llm)):
            for track, arm, budget, util in (
                ("t3_ascendc_so", "native", 1024, 0.85),
                ("t2_w8a8_rmsnorm", "norm", 2048, 0.90),
                ("t6_tp2_27b_rss15", "soak", 1024, 0.90),
            ):
                live.Session(track, arm)
                kw = llm.call_args.kwargs
                self.assertEqual(kw["max_num_batched_tokens"], budget)
                self.assertEqual(kw["gpu_memory_utilization"], util)
                self.assertNotIn("skip_tokenizer_init", kw)

    def test_structured_prompts_and_collectives(self):
        cmd = run_stage_a.plan("t6_tp2_27b_rss15", self.root)["docker"]
        for flag in ("HCCL_DETERMINISTIC=true", "LCCL_DETERMINISTIC=1"):
            self.assertIn(flag, cmd)
        llm = Mock()
        llm.generate.return_value = [
            NS(outputs=[NS(token_ids=[1] * 4, finish_reason="length")]) for _ in range(16)
        ]
        with patch.dict(sys.modules, vllm=NS(SamplingParams=NS)):
            for _ in range(2):
                live.Session.outputs(NS(llm=llm), batch=16)
        prompts, params = llm.generate.call_args.args
        self.assertEqual(prompts, llm.generate.call_args_list[0].args[0])
        self.assertEqual(len(set(prompts)), 16)
        for i, prompt in enumerate(prompts):
            self.assertTrue(64 <= len(prompt) <= 128)
            self.assertEqual(list(map(int, re.findall(r"\d+", prompt))), list(range(100 + i, 110 + i)))
        self.assertEqual((params.temperature, params.ignore_eos, params.detokenize), (0, True, False))
        self.assertIs(llm.generate.call_args.kwargs["use_tqdm"], False)

    def test_runtime_descriptor_precedence(self):
        m = NS(
            _decode_descs={
                (1, 0, 0): [NS(num_reqs=2), NS(num_reqs=None), NS()],
                (1, 1, 0): [NS(num_reqs=1), NS(num_reqs=2)],
            },
            _candidates={},
            capture_sizes=[4, 8],
        )
        raw = NS(rank=0, model_runner=NS(cudagraph_manager=m, get_model=Mock()))

        def read():
            with patch.dict(sys.modules, torch=NS()):
                return probes.probe(raw, "runtime")["cuda_graph_bs"]

        self.assertEqual(read(), [1, 2])
        m._candidates = {1: [NS(num_tokens=3)]}
        self.assertEqual(read(), [1, 2])
        m._decode_descs = {}
        self.assertEqual(read(), [3])
        m._candidates = {}
        self.assertEqual(read(), [4, 8])
        del m.capture_sizes
        self.assertEqual(read(), [])

    def test_runtime_error_reports_actual(self):
        s = NS(
            rpc=Mock(return_value=[{"cuda_graph_bs": [4]}]),
            switch=AsyncMock(),
            base=[{"request": {"batch": b}} for b in (1, 2, 4, 16)],
            tx=NS(inspect=AsyncMock(return_value=[NS(capabilities=NS(descriptors={"4": [4, 4]}))])),
        )
        with self.assertRaisesRegex(RuntimeError, r"reconfig not visible: .*cuda_graph_bs.*4"):
            asyncio.run(live.Session.runtime(s))

    def test_source_unchanged_by_registry(self):
        import inspect

        class Norm:
            def forward_oot(self):
                return self.variance_epsilon

        Norm.name = "registered"
        with patch.dict(sys.modules, {"vllm_ascend.ops.layernorm": NS(AscendRMSNorm=Norm)}):
            _, _, edit = probes.source(True)
        self.assertEqual(edit.original_source, inspect.getsource(Norm))
        self.assertNotIn("registered", edit.new_source)
        self.assertIn("1e-2", edit.new_source)

    def test_hsb_full_then_four_repeats(self):
        from vllm_ascend_hotswap.adapters import hsb_bridge

        selections = []
        score = self.root / "scorecard.json"

        def run(cmd, **kwargs):
            if "--only" in cmd:
                tasks = cmd[-1].split(",")
                selections.append(tasks)
                common.atomic(
                    score,
                    dict(
                        execution_complete=True,
                        integrity_verified=True,
                        pack_passed=True,
                        Zero_SFS_veto=False,
                        executed_trials=len(tasks),
                        tasks={k: dict(T_verified=[1], T_op_ack=[1]) for k in tasks},
                    ),
                )
            return NS(returncode=0)

        def memory(_):
            return [
                dict(
                    device=i,
                    pid=100 + i,
                    allocated_mb=1,
                    reserved_mb=2,
                    fd_count=3,
                    device_mb=100 if len(selections) == 1 else 120,
                )
                for i in range(2)
            ]

        with (
            patch.dict(os.environ),
            patch.object(metrics, "catalog", return_value="frozen"),
            patch.object(Path, "is_socket", return_value=True),
            patch.object(Path, "rglob", return_value=[score]),
            patch.object(subprocess, "Popen"),
            patch.object(subprocess, "run", side_effect=run),
            patch.object(hsb_bridge, "submit", side_effect=memory),
        ):
            result = metrics.bench("model")
        self.assertEqual(len(result["runs"]), 5)
        self.assertEqual(selections, [metrics.TASKS.split(",")] + [["GB11"]] * 4)
        self.assertEqual(sum("GB11" in selection for selection in selections) * 3, 15)
