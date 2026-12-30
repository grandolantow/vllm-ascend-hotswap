"""Hold ingress through the last streaming frame. EngineCore supplies the drain vote."""

import asyncio
import os
import logging
from time import monotonic_ns, time_ns
from uuid import uuid4
from ..core.types import (
    RecoveryRequired,
    FencedError,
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
from .numeric import numeric, with_steps, speculation, spec_totals, with_spec
from inspect import isawaitable
from .runtime import SCHEDULER_KEYS
from ..core.protocol import TARGETED_TRANSITIONS, WITNESS_OPS
from ..core.wire import to_wire, _unpack_row
from .attach import assigned_devices
from .numeric import excluded_window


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
        self.admission_guard = None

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
            or scope["path"] in ("/orsi/control", "/vahs/v2/control")
            and scope["type"] == "http"
        ):
            return await self.app(scope, receive, send)
        while not g.open.is_set():
            await g.open.wait()
        if not g.failed and g.admission_guard is not None:
            try:
                g.admission_guard()
            except (FencedError, RecoveryRequired):
                g.failed = True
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
        pc = getattr(getattr(client, "vllm_config", None), "parallel_config", None) or getattr(
            client, "parallel_config", None
        )
        self.dp = getattr(pc, "data_parallel_size", 1)
        count = self.dp * getattr(pc, "tensor_parallel_size", 1)
        if os.getenv("ASCEND_RT_VISIBLE_DEVICES") or os.getenv("RSI_ALLOWED_CARDS"):
            devices = assigned_devices()
            if pc is None:
                count = len(devices)
        self.ranks = frozenset(range(count))
        self.scheduler_tx = None
        self.prefix_cache = True  # require receipts until inspection proves otherwise

    def set_admission_guard(self, guard):
        self.gate.admission_guard = guard

    def fence_admission(self):
        # The HTTP gate may wake waiters, but only verified restart clears failure.
        self.gate.failed = True

    async def hotswap_control(self, op, *args, **kwargs):
        return await collective(self.core, "hybridrsi_control", op, *to_wire(args), **to_wire(kwargs))

    hybridrsi_control = hotswap_control

    async def check_cleanliness(self):
        return await self.hotswap_control("check_cleanliness")

    async def rss_anatomy(self):
        return await self.hotswap_control("rss_anatomy")

    async def rpc(self, op, *args, **kwargs):
        try:
            rows = await self.hotswap_control(op, *args, **kwargs)
            if len(rows) != len(self.ranks):
                raise RecoveryRequired("partial collective")
            if op in ("pause", "resume", "install", "discard_shadow", "strip_trial", "excluded_probe"):
                if not all(map(strict_rpc_ok, rows)):
                    raise RecoveryRequired("negative worker acknowledgement")
                return rows
            cls = RankWitness if op in WITNESS_OPS else RankReceipt
            return [_unpack_row(r, cls) for r in rows]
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
        try:
            rows = await self.core.call_utility_all_async("orsi_reclaim_host_memory")
            if not rows or len(rows) != self.dp or not all(map(strict_rpc_ok, rows)):
                logging.getLogger(__name__).warning("incomplete optional host reclaim")
        except Exception as exc:
            logging.getLogger(__name__).warning("optional host reclaim unavailable: %s", exc)

    async def _scheduler_transition(self, env, op, rows):
        # The worker's config is a process-local copy. Mirror only unanimous
        # readbacks on the scheduler that actually admits requests.
        if op == "activate" and rows and all(r.post_apply_witness and not r.error for r in rows):
            values = [
                {
                    k: v
                    for k, v in (r.post_apply_witness.runtime_readback or {}).items()
                    if k in SCHEDULER_KEYS
                }
                for r in rows
            ]
            if any(v != values[0] for v in values):
                raise ConsistencyError("scheduler readback disagreement")
            if not values[0]:
                return
            updates = values[0]
            method, args = "orsi_hot_sched", (updates, any(v is None for v in updates.values()))
        elif op in ("abort", "commit") and self.scheduler_tx == env.tx_id:
            method, args = ("orsi_revert_sched", ()) if op == "abort" else ("orsi_commit_sched", (True,))
        else:
            return
        try:
            replies = await self.core.call_utility_all_async(method, *args)
            if len(replies) != self.dp or {r["dp_rank"] for r in replies} != set(range(self.dp)):
                raise RecoveryRequired("incomplete scheduler result")
        except Exception as exc:
            raise RecoveryRequired("uncertain scheduler delivery") from exc
        if not all(map(strict_rpc_ok, replies)):
            if op == "activate" and all(r.get("ok") is False for r in replies):
                raise ConsistencyError("scheduler rejected updates")
            raise RecoveryRequired("partial scheduler update")
        if op == "activate":
            self.scheduler_tx = env.tx_id
            for reply in replies:
                after = reply.get("after", {})
                if any(
                    after.get(k) != (v if v is not None else after.get("max_num_batched_tokens"))
                    for k, v in updates.items()
                ):
                    raise ConsistencyError("scheduler did not apply requested limits")
        else:
            self.scheduler_tx = None

    async def transition(self, env, op, base, target=None, *, replace=False, preserve_prewarm=False):
        if op in TARGETED_TRANSITIONS and target != env.manifest_digest:
            raise FencedError("wrong target")
        rows = await self.rpc(op, env, base, replace_workers=replace, preserve_prewarm=preserve_prewarm)
        await self._scheduler_transition(env, op, rows)
        if op == "inspect":
            self.dp = rows[0].logical_state.dp_size
            self.prefix_cache = any(row.capabilities.prefix_cache for row in rows)
        if self.prefix_cache and op in ("activate", "clean", "abort"):
            await self.flush_cache()
        return rows

    async def prepare(self, env, *args):
        return await self.rpc("prepare", env, *args)

    async def shadow_prepare(self, env, *args):
        return await self.rpc("shadow_prepare", env, *args)

    async def seal_shadow(self, env, base):
        return await self.rpc("seal_shadow", env, base)

    async def scheduler_evidence(self):
        rows = await self.core.call_utility_all_async("orsi_get_sched")
        if (
            len(rows) != self.dp
            or {r["dp_rank"] for r in rows} != set(range(self.dp))
            or not all(map(strict_rpc_ok, rows))
        ):
            raise RecoveryRequired("incomplete scheduler sample")
        return {r["dp_rank"]: r for r in rows}

    async def background(self, action, request):
        return await self.hotswap_control("background", action, request)

    async def trial_control(self, envelope, op, expected_version, plan):
        return await self.witness(envelope, op, expected_version, plan, probes=())

    default_probes = ()

    async def run_serialized_expiry(self, abort_fn):
        async with self.gate.serial:
            try:
                if await abort_fn() is False:
                    return
            except BaseException:
                self.gate.failed = True
            self.gate.open.set()

    async def strip_trial(self, tx):
        await self.rpc("strip_trial", tx)

    async def discard_shadow(self, tx_id):
        await self.rpc("discard_shadow", tx_id)

    async def materialize(self, env, *args):
        return await self.rpc("materialize", env, *args)

    async def witness(self, env, stage, version, plan, *, probes=()):
        outcomes = []
        if stage in ("active", "restored", "restart") and probes:
            from vllm import SamplingParams

            async def counters():
                readings = speculation(self.client, probes)
                if isawaitable(readings):
                    readings = await readings
                    if readings is None:
                        raise ConsistencyError("missing speculation telemetry")
                return spec_totals(readings)

            before = await counters()
            for p in probes:
                start = monotonic_ns()

                async def generate(prompt):
                    output = None
                    async for result in self.client.generate(
                        prompt,
                        SamplingParams(
                            temperature=0,
                            max_tokens=p["max_tokens"],
                            ignore_eos=True,
                            logprobs=20 if "expected_top20" in p else None,
                        ),
                        uuid4().hex,
                    ):
                        output = result
                    tokens = tuple(output.outputs[0].token_ids) if output and output.outputs else ()
                    if len(tokens) != p["max_tokens"] or not tokens:
                        raise ConsistencyError("incomplete canary")
                    return output.outputs[0]

                excluded = stage == "active" and (p.get("excluded_descriptor") or p.get("excluded_probe"))
                if excluded:
                    await self.rpc("excluded_probe", env.tx_id, excluded_window(p))
                try:
                    outputs = await asyncio.gather(*(generate(q) for q in p["prompts"]))
                finally:
                    if excluded:
                        await self.rpc("excluded_probe", env.tx_id, None)
                tokens = tuple(tuple(o.token_ids) for o in outputs)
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
                        excluded_descriptor=p.get("excluded_descriptor", ""),
                    )
                )
                outcomes[-1] = numeric(outcomes[-1], p, outputs, stage == "restored" or plan.rollback or getattr(plan,"recapture_clean_graph",False) or p.get("strict", False))
            outcomes = with_spec(outcomes, before, await counters())
            if self.prefix_cache:
                await self.flush_cache()
        ranks = await self.rpc(stage, env)
        outcomes = with_steps(outcomes, ranks)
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

    # CLI holds gate.serial and reopens admission in finally. Fence the first
    # inspection too, before the controller can yield to an incoming request.
    if command["action"] in (
        "tx_apply", "tx_rollback", "tx_stage", "tx_abort", "tx_commit", "tx_prewarm", "tx_confirm_restart",
    ):
        gate.open.clear()
    if not hasattr(app.state, "vahs"):
        await gate.drain(client.engine_core)
        adapter = AsyncVllmAscendHotSwapAdapter(client, gate)
        controller = HotSwapTransactionController(adapter, path, timeout=240)
        try:
            epoch = controller.ledger.next_incarnation_epoch()
            await adapter.rpc("install", engine_flush=True, incarnation_epoch=epoch)
        except BaseException:
            controller.close()
            raise
        app.state.vahs = controller
    c = app.state.vahs
    action = command["action"]
    probes = command.get("probes", ())
    if action == "tx_status":
        return c.status(command.get("tx_id"), detail=command.get("detail", False))
    if action == "tx_prepare_next":
        return await c.prepare_next(parse_intent(command["intent"]))
    if action in ("tx_cancel_prepare", "tx_prepare_status"):
        return await getattr(c, action[3:])()
    if action == "tx_commit":
        return await c.commit(command["tx_id"], evidence_ref=command["evidence_ref"])
    if action in ("tx_abort", "tx_observe_start", "tx_observe_stop"):
        return await getattr(c, action[3:])(command["tx_id"])
    if action == "tx_inspect":
        return to_wire(await c.inspect())
    if action == "tx_plan":
        return to_wire(plan_patch(parse_intent(command["intent"]), (await c.inspect())[0].capabilities))
    if action == "tx_prewarm":
        return to_wire(await c.prewarm(parse_intent(command["intent"])))
    if not probes:
        raise ConsistencyError("independent probe digests required")
    if action == "tx_confirm_restart":
        result = await c.confirm_restart(probes=probes, reset_to_base=command.get("reset_to_base", True))
        gate.failed = False
        return to_wire(result)
    restore = command.get("restore_probes", ())
    if not restore:
        raise ConsistencyError("restoration probes required")
    if action == "tx_stage":
        return to_wire(
            await c.stage(
                parse_intent(command["intent"]),
                probes=probes,
                restore_probes=restore,
                ttl_s=command.get("ttl_s", 600),
                tx_id=command.get("tx_id"),
            )
        )
    if action == "tx_rollback":
        return to_wire(await c.rollback(probes=probes, restore_probes=restore))
    if action != "tx_apply":
        raise ValueError("unsupported transaction")
    return to_wire(await c.apply(parse_intent(command["intent"]), probes=probes, restore_probes=restore))
