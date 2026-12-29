"""Hold ingress through the last streaming frame. EngineCore supplies the drain vote."""

import asyncio
from time import monotonic_ns, time_ns
from uuid import uuid4
from ..core.types import (
    RecoveryRequired,
    ConsistencyError,
    PauseReceipt,
    RankReceipt,
    RankWitness,
    WitnessReport,
    ProbeOutcome,
    strict_rpc_ok,
    digest,
)
from ..core.witness import parity
from .vllm_ascend import to_wire, from_wire, assigned_devices


class Admission:
    def __init__(self):
        self.serial = asyncio.Lock()
        self.open = asyncio.Event()
        self.open.set()
        self.empty = asyncio.Event()
        self.empty.set()
        self.active = 0
        self.failed = self.sleeping = False
        self.receipt = None

    async def drain(self, core, timeout=30):
        self.open.clear()
        count = self.active
        async with asyncio.timeout(timeout):
            await self.empty.wait()
            while True:
                rows = await core.call_utility_all_async("orsi_drain_status")
                if not rows or not all(
                    isinstance(r, dict)
                    and strict_rpc_ok(r)
                    and all(
                        type(r.get(k)) is int and r[k] >= 0
                        for k in ("running", "waiting", "unfinished", "batch_queue")
                    )
                    for r in rows
                ):
                    raise RecoveryRequired("missing scheduler drain receipt")
                if all(
                    not any(r[k] for k in ("running", "waiting", "unfinished", "batch_queue"))
                    for r in rows
                ):
                    self.receipt = rows
                    return count
                await asyncio.sleep(0.05)


class AdmissionMiddleware:
    def __init__(self, app, gate):
        self.app, self.gate = app, gate

    async def __call__(self, scope, receive, send):
        g = self.gate
        if (
            scope["type"] not in ("http", "websocket")
            or scope["path"] == "/orsi/control"
            and scope["type"] == "http"
        ):
            return await self.app(scope, receive, send)
        while not g.open.is_set():
            await g.open.wait()
        if g.failed:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1013})
            await send({"type": "http.response.start", "status": 503, "headers": []})
            return await send({"type": "http.response.body", "body": b"RECOVERY_REQUIRED"})
        g.active += 1
        g.empty.clear()
        try:
            return await self.app(scope, receive, send)
        finally:
            g.active -= 1
            if not g.active:
                g.empty.set()


async def collective(core, method, *args, **kwargs):
    groups = await core.call_utility_all_async("collective_rpc", method, 180, args, kwargs)
    if not groups or not all(groups):
        raise RecoveryRequired("missing group")
    return [row for group in groups for row in group]


class AsyncVllmAscendHotSwapAdapter:
    fuse_witness = True

    def __init__(self, client, gate):
        self.client, self.core, self.gate = client, client.engine_core, gate
        self.ranks = frozenset(range(len(assigned_devices())))
        self.dp = 1
        self.prefix_cache = True  # require receipts until inspection proves otherwise

    async def rpc(self, op, *args, **kwargs):
        try:
            rows = await collective(self.core, "hybridrsi_control", op, *to_wire(args), **kwargs)
            if len(rows) != len(self.ranks):
                raise RecoveryRequired("partial collective")
            if op in ("pause", "resume", "install", "discard_shadow"):
                if not all(map(strict_rpc_ok, rows)):
                    raise RecoveryRequired("negative worker acknowledgement")
                return rows
            cls = (
                RankWitness
                if op in ("arm", "active", "restored", "post_apply", "restart")
                else RankReceipt
            )
            return [from_wire(r, cls) for r in rows]
        except Exception as e:
            raise RecoveryRequired("uncertain collective") from e

    async def flush_cache(self):
        rows = await self.core.call_utility_all_async("orsi_flush_cache")
        if (
            not isinstance(rows, (tuple, list))
            or len(rows) != self.dp
            or not all(isinstance(r, dict) for r in rows)
            or not all(map(strict_rpc_ok, rows))
            or {r.get("dp_rank") for r in rows} != set(range(self.dp))
        ):
            raise RecoveryRequired("cache flush failed")

    async def pause(self, env, *, drain_timeout_s=30):
        start = monotonic_ns()
        drained = await self.gate.drain(self.core, drain_timeout_s)
        if len(self.gate.receipt) != self.dp or {r.get("dp_rank") for r in self.gate.receipt} != set(
            range(self.dp)
        ):
            raise RecoveryRequired("missing DP drain")
        await self.rpc("pause", env)
        return PauseReceipt(env.tx_id, uuid4().hex, drained, 0, 0, start, (monotonic_ns() - start) / 1e6)

    async def resume(self, env):
        await self.rpc("resume", env)
        rows = await self.core.call_utility_all_async("orsi_reclaim_host_memory")
        if not rows or len(rows) != self.dp or not all(map(strict_rpc_ok, rows)):
            raise RecoveryRequired("incomplete host reclaim")

    async def transition(self, env, op, base, target=None, *, replace=False, preserve_prewarm=False):
        rows = await self.rpc(op, env, base, replace_workers=replace, preserve_prewarm=preserve_prewarm)
        if op == "inspect":
            self.dp = rows[0].logical_state.dp_size
            self.prefix_cache = any(row.capabilities.prefix_cache for row in rows)
        if self.prefix_cache and op in ("activate", "clean", "abort"):
            await self.flush_cache()
        return rows

    async def prepare(self, env, *args):
        return await self.rpc("prepare", env, *args)

    async def materialize(self, env, *args):
        return await self.rpc("materialize", env, *args)

    async def witness(self, env, stage, version, plan, *, probes=()):
        outcomes = []
        if stage in ("active", "restored", "restart"):
            from vllm import SamplingParams

            for p in probes:
                start = monotonic_ns()

                async def generate(prompt):
                    output = None
                    async for result in self.client.generate(
                        prompt,
                        SamplingParams(temperature=0, max_tokens=p["max_tokens"], ignore_eos=True),
                        uuid4().hex,
                    ):
                        output = result
                    tokens = tuple(output.outputs[0].token_ids) if output and output.outputs else ()
                    if len(tokens) != p["max_tokens"] or not tokens:
                        raise ConsistencyError("incomplete canary")
                    return tokens

                tokens = tuple(await asyncio.gather(*(generate(q) for q in p["prompts"])))
                expected = p["expected_digest"]
                outcomes.append(
                    ProbeOutcome(
                        p["id"],
                        len(tokens),
                        tokens,
                        digest(tokens),
                        expected,
                        bool(tokens) and digest(tokens) == expected,
                        (monotonic_ns() - start) / 1e6,
                    )
                )
            if self.prefix_cache:
                await self.flush_cache()
        ranks = await self.rpc(stage, env)
        return WitnessReport(
            env.tx_id,
            stage,
            version,
            plan.effective_tier,
            time_ns(),
            tuple(ranks),
            tuple(outcomes),
            restore_accuracy_passed=stage == "restored" and parity(outcomes),
        )


async def transaction(app, gate, client, command, path):
    from ..core import HotSwapTransactionController, plan_patch
    from ..core.types import parse_intent

    if not hasattr(app.state, "vahs"):
        await gate.drain(client.engine_core)
        adapter = AsyncVllmAscendHotSwapAdapter(client, gate)
        controller = HotSwapTransactionController(adapter, path, timeout=240)
        try:
            saved = controller._identities()
            epoch = max((r.incarnation_epoch for r in saved.values()), default=-1) + 1
            await adapter.rpc("install", engine_flush=True, incarnation_epoch=epoch)
        except BaseException:
            controller.close()
            raise
        app.state.vahs = controller
    c = app.state.vahs
    action = command["action"]
    probes = command.get("probes", ())
    if action == "tx_status":
        return dict(head=c.head, pending=bool(c.pending))
    if action == "tx_inspect":
        return to_wire(await c.inspect())
    if action == "tx_plan":
        return to_wire(plan_patch(parse_intent(command["intent"]), (await c.inspect())[0].capabilities))
    if action == "tx_prewarm":
        return to_wire(await c.prewarm(parse_intent(command["intent"])))
    if not probes:
        raise ConsistencyError("independent probe digests required")
    if action == "tx_confirm_restart":
        result = await c.confirm_restart(probes=probes)
        gate.failed = False
        return to_wire(result)
    restore = command.get("restore_probes", ())
    if not restore:
        raise ConsistencyError("restoration probes required")
    if action == "tx_rollback":
        return to_wire(await c.rollback(probes=probes, restore_probes=restore))
    if action != "tx_apply":
        raise ValueError("unsupported transaction")
    return to_wire(await c.apply(parse_intent(command["intent"]), probes=probes, restore_probes=restore))
