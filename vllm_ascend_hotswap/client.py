"""Synchronous stdlib client. A transport consumes a JSON object and returns decoded JSON."""

import json
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4
from .core.types import to_wire, ConsistencyError, RecoveryRequired, PatchIntent

EXTENSION = "vllm_ascend_hotswap.adapters.compat.RSIWorkerExtension"


def http_transport(url, token, timeout=300):
    def send(command):
        req = Request(
            url.rstrip("/") + "/vahs/v2/control",
            json.dumps(command, allow_nan=False).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + token},
        )
        with urlopen(req, timeout=timeout) as reply:
            return json.load(reply)

    return send


class HotSwapClient:
    def __init__(self, transport, *, ranks, mode=None, generation=None):
        self.transport = transport
        self.ranks = frozenset(ranks)
        if not self.ranks or mode not in (None, "native", "compat"):
            raise ValueError("invalid client configuration")
        self.mode = mode
        self.generation = generation or uuid4().hex
        self.identities = None
        self.trials = {}

    def _mode(self):
        if self.mode is None:
            from .plugins.endpoint import detect_mode

            self.mode = detect_mode()
        return self.mode

    def launch_command(self, python_bin, base_flags):
        flags = list(base_flags)
        if "--worker-extension-cls" in flags:
            i = flags.index("--worker-extension-cls")
            del flags[i : i + 2]
        flags = [x for x in flags if not x.startswith("--worker-extension-cls=")]
        command = (
            [python_bin, "-m", "vllm.entrypoints.cli.main", "serve"]
            if self._mode() == "native"
            else [python_bin, "-m", "vllm_ascend_hotswap.cli"]
        )
        return command + flags + ["--worker-extension-cls", EXTENSION]

    def launch_env(self, base_env, run_dir, token):
        if not token or not token.strip():
            raise ValueError("generation token required")
        root = Path(run_dir).resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        env = dict(
            base_env,
            VAHS_ENABLED="1",
            VAHS_PLUGIN_MODE=self._mode(),
            VAHS_CONTROL_TOKEN=token,
            VAHS_ENGINE_GENERATION=self.generation,
            VAHS_CMD_DIR=str(root),
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            VLLM_USE_V2_MODEL_RUNNER="1",
        )
        env.setdefault("ACLNN_CACHE_LIMIT", "1024")
        if "VLLM_PLUGINS" not in env:
            if self._mode() == "compat":
                return env
            # Endpoint plugins require opt-in. Preserve every non-endpoint plugin
            # previously enabled by the default (unset) cross-group allowlist.
            from importlib.metadata import entry_points

            groups = entry_points().groups
            names = sorted(
                {
                    e.name
                    for g in groups
                    if g.startswith("vllm.") and g != "vllm.endpoint_plugins"
                    for e in entry_points(group=g)
                }
            )
            if self._mode() == "native" and not any(
                "ascend" in e.value.lower() for e in entry_points(group="vllm.platform_plugins")
            ):
                raise RuntimeError("inspect Ascend platform entry points in the target interpreter")
        else:
            names = [x.strip() for x in env["VLLM_PLUGINS"].split(",") if x.strip()]
            if not names:
                raise ValueError("empty platform plugin allowlist")
        env["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*names, "ascend", "vahs_engine_hooks", "vahs_control"]))
        return env

    def _call(self, action, **data):
        reply = self.transport(to_wire(dict(action=action, **data)))
        if isinstance(reply, dict) and (reply.get("ok") is False or reply.get("error")):
            raise ConsistencyError(str(reply.get("error", action)))
        if not isinstance(reply, (dict, list)):
            raise RecoveryRequired("malformed control receipt")
        return reply

    def _ranks(self, rows, *, identity=False):
        if (
            not isinstance(rows, list)
            or len(rows) != len(self.ranks)
            or {r["rank"] for r in rows} != self.ranks
        ):
            raise RecoveryRequired("incomplete worker set")
        if identity:
            ids = {r["rank"]: r["incarnation"] for r in rows}
            if any(
                i["rank"] != k
                or not all(
                    i.get(f)
                    for f in (
                        "worker_uuid",
                        "device_uuid",
                        "pid",
                        "proc_start_time",
                        "container_ns",
                        "node_uuid",
                        "param_pointers_digest",
                    )
                )
                for k, i in ids.items()
            ) or len({i["worker_uuid"] for i in ids.values()}) != len(ids):
                raise RecoveryRequired("invalid worker identity")
            if self.identities is not None and self.identities != ids:
                raise RecoveryRequired("worker identity changed")
            self.identities = ids
        return rows

    def inspect(self):
        rows = self._ranks(self._call("tx_inspect"), identity=True)
        if len({r["version"] for r in rows}) != 1 or any(
            r["op"] != "inspect" or r.get("error") or r["logical_state"]["version"] != r["version"]
            for r in rows
        ):
            raise RecoveryRequired("invalid inspection")
        return rows

    def prepare_next(self, intent):
        return self._ranks(self._call("tx_prepare_next", intent=intent))

    def prepare_status(self):
        return self._ranks(self._call("tx_prepare_status"))

    def cancel_prepare(self):
        return self._ranks(self._call("tx_cancel_prepare"))

    def stage_trial(self, intent: PatchIntent, *, probes, restore_probes, ttl_s=600, tx_id=None):
        tx = tx_id or uuid4().hex
        row = self._call(
            "tx_stage", tx_id=tx, intent=intent, probes=probes, restore_probes=restore_probes, ttl_s=ttl_s
        )
        if (
            row.get("state") != "VERIFIED_TRIAL"
            or row["tx_id"] != tx
            or row["committed_version"] != intent.base_version
            or row["serving_version"] == intent.base_version
            or row["witness"]["ok"] is not True
        ):
            raise ConsistencyError("unverified trial")
        rows = self._ranks(row["witness"]["ranks"], identity=True)
        if any(r["version"] != row["serving_version"] or r["pending_tx"] != tx for r in rows):
            raise RecoveryRequired("wrong trial identity")
        self.trials[tx] = (intent.base_version, row["serving_version"])
        return row

    def observe_start(self, tx_id):
        row = self._call("tx_observe_start", tx_id=tx_id)
        if row["tx_id"] != tx_id or row["observing"] is not True:
            raise RecoveryRequired("observation start")
        return row

    def observe_stop(self, tx_id):
        row = self._call("tx_observe_stop", tx_id=tx_id)
        serving = self.trials[tx_id][1] if tx_id in self.trials else self.status(tx_id)["serving_version"]
        if (
            row["tx_id"] != tx_id
            or row["observing"] is not False
            or any(r["version"] != serving for r in self._ranks(row["ranks"]))
        ):
            raise RecoveryRequired("observation stop")
        return row

    def _decision(self, tx, commit, **payload):
        row = self._call("tx_commit" if commit else "tx_abort", tx_id=tx, **payload)
        return self.validate_decision(row, tx, commit, payload.get("evidence_ref"))

    def validate_decision(self, row, tx, commit, evidence_ref):
        if row.get("reason") == "TTL_EXPIRED":
            commit, evidence_ref = False, None
        if (
            row["tx_id"] != tx
            or row["state"] != ("COMMITTED" if commit else "RESTORED")
            or row["committed_version"] != row["serving_version"]
            or (tx in self.trials and row["committed_version"] != self.trials[tx][int(commit)])
            or row["evidence_ref"] != evidence_ref
        ):
            raise RecoveryRequired("uncertain decision")
        if not commit:
            if row["restored"]["restore_accuracy_passed"] is not True:
                raise RecoveryRequired("missing restoration proof")
            self._ranks(row["restored"]["ranks"], identity=True)
        return row

    def commit_trial(self, tx_id, *, evidence_ref):
        return self._decision(tx_id, True, evidence_ref=evidence_ref)

    def abort_trial(self, tx_id):
        return self._decision(tx_id, False)

    def status(self, tx_id=None):
        row = self._call("tx_status", tx_id=tx_id, detail=True)
        if tx_id and row["tx_id"] != tx_id:
            raise RecoveryRequired("wrong transaction")
        return row

    def confirm_restart(self, *, probes, reset_to_base=True):
        result = self._call("tx_confirm_restart", probes=probes, reset_to_base=reset_to_base)
        self.identities = None
        self._ranks(result["ranks"], identity=True)
        return result

    def diagnostic(self, action, **kw):
        if action not in (
            "ping",
            "operator_probe",
            "profile_start",
            "profile_stop",
            "profile_detach",
            "probe_ipc",
            "verify_weight_content_digest",
            "inspect_targets",
            "get_sched",
        ):
            raise NotImplementedError(action)
        result = self._call(action, **kw)
        if any(row.get("unsupported") for row in result.get("results", ())):
            raise NotImplementedError(action)
        if action == "ping":
            rows = result["results"]
            if (
                len(rows) != len(self.ranks)
                or any(r["generation"] != self.generation or not r["ok"] for r in rows)
                or len({(r["dp_rank"], r["rank"]) for r in rows}) != len(rows)
            ):
                raise RecoveryRequired("worker generation mismatch")
        return result
