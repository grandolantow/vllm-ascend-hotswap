"""Minimal fixed vLLM API entrypoint with authenticated `/orsi/control` route.

Fixes upstream RedRSI-Serve P0-2 bug:
- Removed `from __future__ import annotations` and hoisted FastAPI `Request` / `HTTPException`
  so FastAPI resolves `request: Request` cleanly without `NameError`.

Adds:
- Tier-1A `hot_sched` & `get_sched` via EngineCore utility RPC (`orsi_hot_sched` / `orsi_get_sched`).
- Tier-2 `hot_code` / `revert` / `reset_stats` / `freeze_stats` / `get_stats` / `commit` /
  `inspect_targets` with 180s RPC timeout for ACLGraph recapture.
- Tier-3B `sleep` / `wake_up` / `is_sleeping` / `probe_ipc` diagnostics.
"""

import asyncio
import hmac
import json
import os
import sys
from typing import Any, Dict

from fastapi import HTTPException, Request


_COLLECTIVE_RPC_ACTIONS = frozenset(
    {
        "ping",
        "inspect_targets",
        "hot_code",
        "revert",
        "reset_stats",
        "freeze_stats",
        "get_stats",
        "commit",
        "probe_ipc",
    }
)


def attach_control(app: Any) -> Any:
    """Register the token-authenticated `/orsi/control` RPC route on a vLLM FastAPI app."""
    token = os.environ.get("OPEN_RSI_CONTROL_TOKEN", "")
    if not token:
        raise RuntimeError("Resident control requires OPEN_RSI_CONTROL_TOKEN")

    async def control(request: Request) -> Dict[str, Any]:
        auth_header = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth_header, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Invalid experiment control token")

        command = await request.json()
        action = command.get("action")
        client = request.app.state.engine_client
        core = client.engine_core

        if action in _COLLECTIVE_RPC_ACTIONS:
            command["run_dir"] = os.environ["OPEN_RSI_V12_CMD_DIR"]
            command["generation"] = os.environ["OPEN_RSI_ENGINE_GENERATION"]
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
            return {"ok": all(r.get("ok") for r in results if isinstance(r, dict)), "results": results}

        if action == "get_sched":
            results = await asyncio.wait_for(
                core.call_utility_all_async("orsi_get_sched"),
                timeout=20.0,
            )
            return {"ok": all(r.get("ok") for r in results if isinstance(r, dict)), "results": results}

        if action == "flush_cache":
            results = await asyncio.wait_for(
                core.call_utility_all_async("reset_prefix_cache"),
                timeout=30.0,
            )
            return {"ok": True, "results": results}

        if action == "sleep":
            level = int(command.get("level", 1))
            mode = str(command.get("mode", "abort"))
            await asyncio.wait_for(
                core.call_utility_all_async("sleep", level, mode),
                timeout=180.0,
            )
            return {"ok": True, "level": level, "mode": mode}

        if action == "wake_up":
            tags = command.get("tags", None)
            results = await asyncio.wait_for(
                core.call_utility_all_async("wake_up", tags),
                timeout=240.0,
            )
            return {"ok": True, "results": results}

        if action == "is_sleeping":
            results = await asyncio.wait_for(
                core.call_utility_all_async("is_sleeping"),
                timeout=20.0,
            )
            return {"ok": True, "results": results}

        raise HTTPException(status_code=400, detail=f"Unsupported control action: {action}")

    app.add_api_route("/orsi/control", control, methods=["POST"])
    return app


def main() -> None:
    from vllm.entrypoints.launchers.api_server import entry

    original_build_app = entry.build_app

    def build_with_control(*args: Any, **kwargs: Any) -> Any:
        return attach_control(original_build_app(*args, **kwargs))

    entry.build_app = build_with_control
    entry.main()


if __name__ == "__main__":
    main()
