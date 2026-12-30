"""Preserve the native launcher and add one authenticated local control route.

Integrates vllm-ascend-hotswap upgrades while retaining full RedRSI-Serve compatibility:
- Fixes upstream P0-2 bug by removing `from __future__ import annotations` and hoisting
  FastAPI `Request` / `HTTPException` so FastAPI resolves `request: Request` cleanly.
- Adds Tier-1A `hot_sched` / `get_sched` via EngineCore utility RPC (`orsi_hot_sched` / `orsi_get_sched`).
- Adds Tier-2 `inspect_targets`, `probe_ipc`, and configurable 180s RPC timeout for ACLGraph recapture.
- Adds Tier-3B `sleep` / `wake_up` / `is_sleeping` diagnostics.
- Preserves `operator_probe`, `profile_start`, `profile_stop`, `flush_cache`, and `--headless`.
"""

from vllm_ascend_hotswap.adapters.control import Admission, AdmissionMiddleware, transaction, collective
from vllm_ascend_hotswap.core import RecoveryRequired, ConsistencyError, strict_rpc_ok
import asyncio
import hmac
import json
from vllm_ascend_hotswap.adapters.attach import setting
from vllm_ascend_hotswap.adapters.runtime import allow_nz2
import os
import sys
from typing import Any

try:
    from fastapi import HTTPException, Request
except Exception:  # pragma: no cover - 0-dep unit test fallback when FastAPI is absent

    class HTTPException(RuntimeError):  # type: ignore[no-redef]
        def __init__(self, status_code: int = 500, detail: Any = "") -> None:
            super().__init__(f"HTTP {status_code}: {detail}")
            self.status_code = status_code
            self.detail = detail

    Request = Any  # type: ignore[misc,assignment]


_COLLECTIVE_RPC_ACTIONS = frozenset(
    {
        "ping",
        "operator_probe",
        "profile_detach",
        "inspect_targets",
        "hot_code",
        "revert",
        "reset_stats",
        "freeze_stats",
        "get_stats",
        "commit",
        "probe_ipc",
        "verify_weight_content_digest",
    }
)


def attach_control(app: Any, *, native=False) -> Any:
    """Register the token-authenticated `/orsi/control` RPC route on a vLLM FastAPI app."""
    token = setting("CONTROL_TOKEN", "")
    if not token:
        raise RuntimeError("Resident control requires a generation-specific token")

    gate = Admission()
    # A process restart cannot silently reopen a durable pending transaction.
    import sqlite3

    root = setting("CMD_DIR")
    ledger = root and os.path.join(root, "vahs.sqlite")
    if ledger and os.path.isfile(ledger) and os.path.getsize(ledger) > 0:
        with sqlite3.connect(ledger) as db:
            gate.failed = bool(db.execute("SELECT 1 FROM pending").fetchone())
        db.close()
    if hasattr(app, "add_middleware"):
        built = getattr(app, "middleware_stack", None) is not None
        if built and native:
            raise RuntimeError("late native plugin attachment")
        if built:
            app.middleware_stack = None
        app.add_middleware(AdmissionMiddleware, gate=gate)
        if built:
            app.middleware_stack = app.build_middleware_stack()

    async def control(request: Request):
        auth_header = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth_header, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Invalid experiment control token")

        command = await request.json()
        if "generation" in command and command["generation"] != setting("ENGINE_GENERATION", ""):
            raise HTTPException(403, "Wrong experiment generation")
        action = command.get("action")
        if not isinstance(action, str):
            raise HTTPException(400, "missing action")
        client = request.app.state.engine_client
        core = client.engine_core

        async with gate.serial:
            if gate.failed and action not in ("tx_confirm_restart", "tx_status", "ping"):
                raise HTTPException(503, "RECOVERY_REQUIRED")
            if gate.sleeping and action not in ("wake_up", "is_sleeping"):
                raise HTTPException(409, "sleeping")
            controller = getattr(app.state, "vahs", None)
            if (
                controller
                and controller.trial
                and action
                not in (
                    "tx_status",
                    "tx_commit",
                    "tx_abort",
                    "tx_observe_start",
                    "tx_observe_stop",
                    "tx_stage",
                    "tx_prepare_next",
                    "tx_cancel_prepare",
                    "tx_prepare_status",
                    "ping",
                    "get_sched",
                    "get_stats",
                    "check_cleanliness",
                    "rss_anatomy",
                    "profile_start",
                    "profile_stop",
                    "profile_detach",
                    "verify_weight_content_digest",
                )
            ):
                raise HTTPException(409, "trial already pending")
            try:
                if action in ("hotswap_control", "hybridrsi_control"):
                    action = command.get("op")
                    if action not in ("check_cleanliness", "rss_anatomy", "tx_inspect", "tx_status"):
                        raise HTTPException(400, "use a transactional action for mutations")
                    command["action"] = action
                if action in ("check_cleanliness", "rss_anatomy"):
                    results = await collective(core, "hotswap_control", action)
                    return {"ok": all(map(strict_rpc_ok, results)), "results": results}
                if action in ("hot_code", "revert") and (
                    action == "hot_code"
                    and command.get("recapture_decode_graph", True)
                    or action == "revert"
                    and hasattr(app.state, "vahs")
                ):
                    if action == "hot_code":
                        command["intent"] = dict(
                            base_version=getattr(getattr(app.state, "vahs", None), "head", "Base"),
                            state_compatibility="identical",
                            modules=[
                                {"rel_path": m["module_name"].replace(".", "/") + ".py", **m}
                                for m in command.get("modules", ())
                            ],
                            native_artifacts=command.get("native_artifacts", []),
                        )
                    command["action"] = action = "tx_apply" if action == "hot_code" else "tx_rollback"
                if action.startswith("tx_"):
                    path = os.path.join(setting("CMD_DIR"), "vahs.sqlite")
                    result = await transaction(app, gate, client, command, path)
                    if app.state.vahs.recovery_required:
                        gate.failed = True
                    if action in ("tx_apply", "tx_rollback", "tx_prewarm", "tx_confirm_restart"):
                        result["drain_receipt"] = gate.receipt
                    return result
                mutate = action not in (
                    "ping",
                    "get_sched",
                    "is_sleeping",
                    "inspect_targets",
                    "get_stats",
                )
                if mutate:
                    await gate.drain(core)
                try:
                    result = await dispatch(command, action, client, core)
                except HTTPException:
                    raise
                except BaseException:
                    if mutate:
                        gate.failed = True
                    raise
                if mutate:
                    result["drain_receipt"] = gate.receipt
                    if action in (
                        "hot_sched",
                        "commit_sched",
                        "revert_sched",
                        "hot_code",
                        "commit",
                        "revert",
                    ):
                        statuses = [strict_rpc_ok(row) for row in result["results"]]
                        if not statuses or any(statuses) != all(statuses):
                            raise RecoveryRequired("partial mutation")
                return result
            except ConsistencyError as e:
                return dict(
                    ok=False,
                    error=str(e),
                    server_untouched=e.server_untouched,
                    needs_cold_restart=e.needs_cold_restart,
                )
            except (RecoveryRequired, TimeoutError, ConnectionError, asyncio.CancelledError):
                gate.failed = True
                raise
            finally:
                if hasattr(app.state, "vahs") and app.state.vahs.recovery_required:
                    gate.failed = True
                if not gate.sleeping or gate.failed:
                    gate.open.set()

    async def verify_sleep_state(core, results, sleeping):
        # Upstream void utilities return None per DP. Require a separate state readback.
        if (
            not isinstance(results, (list, tuple))
            or not results
            or len(results) != len(gate.receipt)
            or any(r is not None and not strict_rpc_ok(r) for r in results)
        ):
            raise RecoveryRequired("partial sleep/wake acknowledgement")
        states = await asyncio.wait_for(core.call_utility_all_async("is_sleeping"), timeout=20)
        if not states or len(states) != len(results) or any(state is not sleeping for state in states):
            raise RecoveryRequired("sleep state mismatch")

    async def dispatch(command, action, client, core):
        if action == "rebaseline_memory":
            # This changes telemetry baselines. Use the authenticated, drained path.
            results = await collective(core, "hybridrsi_control", action)
            statuses = list(map(strict_rpc_ok, results))
            if not statuses or any(statuses) != all(statuses):
                raise RecoveryRequired("partial memory rebaseline")
            return {"ok": all(statuses), "results": results}
        if action in _COLLECTIVE_RPC_ACTIONS or (isinstance(action, str) and action.startswith("mk_")):
            command["run_dir"] = setting("CMD_DIR")
            command["generation"] = setting("ENGINE_GENERATION")
            rpc_timeout = float(command.pop("rpc_timeout", 180.0))
            result = await asyncio.wait_for(
                core.call_utility_all_async(
                    "collective_rpc", "orsi_control", rpc_timeout, (json.dumps(command),), {}
                ),
                timeout=rpc_timeout + 15.0,
            )
            return {"results": [worker for group in result for worker in group]}

        if action == "hot_sched":
            updates = dict(command.get("updates") or {})
            results = await asyncio.wait_for(
                core.call_utility_all_async("orsi_hot_sched", updates),
                timeout=20.0,
            )
            ok = bool(results) and all(map(strict_rpc_ok, results))
            return {"ok": ok, "results": results}

        if action == "get_sched":
            results = await asyncio.wait_for(
                core.call_utility_all_async("orsi_get_sched"),
                timeout=20.0,
            )
            ok = bool(results) and all(map(strict_rpc_ok, results))
            return {"ok": ok, "results": results}

        if action == "revert_sched":
            results = await asyncio.wait_for(
                core.call_utility_all_async("orsi_revert_sched"),
                timeout=20.0,
            )
            ok = bool(results) and all(map(strict_rpc_ok, results))
            return {"ok": ok, "results": results}

        if action == "commit_sched":
            results = await asyncio.wait_for(
                core.call_utility_all_async("orsi_commit_sched"),
                timeout=20.0,
            )
            ok = bool(results) and all(map(strict_rpc_ok, results))
            return {"ok": ok, "results": results}

        if action == "flush_cache":
            results = await asyncio.wait_for(
                core.call_utility_all_async(
                    "orsi_flush_cache" if setting("ENABLE_SCHED_HOOK") == "1" else "reset_prefix_cache"
                ),
                timeout=30.0,
            )
            ok = bool(results) and all(map(strict_rpc_ok, results))
            return {"ok": ok, "results": results}

        if action == "profile_start":
            await client.start_profile(profile_prefix=command.get("profile_prefix"))
            return {"ok": True}

        if action == "profile_stop":
            await client.stop_profile()
            detach = {
                "action": "profile_detach",
                "run_dir": setting("CMD_DIR"),
                "generation": setting("ENGINE_GENERATION"),
            }
            groups = await core.call_utility_all_async(
                "collective_rpc", "orsi_control", 20, (json.dumps(detach),), {}
            )
            return {"ok": all(worker.get("ok") for group in groups for worker in group)}

        if action == "sleep":
            level = int(command.get("level", 1))
            mode = str(command.get("mode", "abort"))
            checks = await collective(core, "vahs_sleep_preflight", level)
            if not all(map(strict_rpc_ok, checks)):
                return dict(ok=False, server_untouched=True, results=checks)
            gate.failed = True
            if not all(map(strict_rpc_ok, await collective(core, "vahs_suspend"))):
                raise RecoveryRequired("suspend failed")
            results = await asyncio.wait_for(
                core.call_utility_all_async("sleep", level, mode),
                timeout=180.0,
            )
            await verify_sleep_state(core, results, True)
            ok = True
            gate.failed = False
            gate.sleeping = True
            return {"ok": ok, "results": results, "level": level, "mode": mode}

        if action == "wake_up":
            tags = command.get("tags", None)
            if tags is not None or not gate.sleeping:
                raise HTTPException(409, "full wake required after sleep")
            gate.failed = True
            bypass = allow_nz2()
            try:
                if bypass and not all(map(strict_rpc_ok, await collective(core, "vahs_wake_begin"))):
                    raise RecoveryRequired("NZ2 scope not installed")
                results = await asyncio.wait_for(
                    core.call_utility_all_async("wake_up", tags),
                    timeout=240.0,
                )
            finally:
                if bypass and not all(map(strict_rpc_ok, await collective(core, "vahs_wake_end"))):
                    raise RecoveryRequired("NZ2 scope not restored")
            await verify_sleep_state(core, results, False)
            ok = all(map(strict_rpc_ok, await collective(core, "vahs_wake_verify")))
            if not ok:
                raise RecoveryRequired("wake verification failed")
            gate.sleeping = gate.failed = False
            return {"ok": ok, "results": results}

        if action == "is_sleeping":
            results = await asyncio.wait_for(
                core.call_utility_all_async("is_sleeping"),
                timeout=20.0,
            )
            return {"ok": True, "results": results}

        raise HTTPException(status_code=400, detail=f"Unsupported control action: {action}")

    app.add_api_route("/vahs/v2/control", control, methods=["POST"])
    app.add_api_route("/orsi/control", control, methods=["POST"])
    return app


def _run_headless_worker() -> None:
    from vllm.entrypoints.cli.serve import run_headless
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm.logger import configure_logging_from_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser(description="vLLM Headless DP/TP Worker"))
    args = parser.parse_args()
    if getattr(args, "api_server_count", None) is None:
        args.api_server_count = 0
    configure_logging_from_args(args)
    validate_parsed_serve_args(args)
    run_headless(args)


def main() -> None:
    import logging

    if os.getenv("VAHS_ENABLED") == "1":
        from .plugins.endpoint import detect_mode

        if os.getenv("VAHS_DISABLE_ENDPOINT_PLUGIN") != "1" and detect_mode() != "compat":
            raise RuntimeError("native endpoint available, use vllm serve")
        os.environ["VAHS_PLUGIN_MODE"] = "compat"
        from .plugins.general import register

        register()
    else:
        logging.getLogger(__name__).warning("plugin_mode=compat explicit legacy launcher")
    if "--headless" in sys.argv[1:]:
        _run_headless_worker()
        return

    from .plugins.endpoint import server_entry

    entry = server_entry()
    if entry is None:
        raise RuntimeError("no supported vLLM API server entry")
    original_build_app = entry.build_app

    def build_with_control(*args: Any, **kwargs: Any) -> Any:
        return attach_control(original_build_app(*args, **kwargs))

    entry.build_app = build_with_control
    try:
        if callable(getattr(entry, "main", None)):
            entry.main()
        else:
            from vllm.entrypoints.cli.main import main as serve

            sys.argv.insert(1, "serve")
            try:
                serve()
            finally:
                sys.argv.pop(1)
    finally:
        entry.build_app = original_build_app


if __name__ == "__main__":
    main()
