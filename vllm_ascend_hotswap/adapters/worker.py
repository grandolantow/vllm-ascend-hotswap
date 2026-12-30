"""Shared rank-side state machine for local and RPC transports. No engine imports."""

import os
from .runtime import SleepExtension
from dataclasses import replace
from time import monotonic_ns, time_ns
from uuid import uuid4

from ..core.binding import CallCounters, HotBinder, compile_slot
from ..core.graph_bank import GraphBankPool
from ..core.protocol import CommandFence, TARGETED_TRANSITIONS, TRIAL_OPS, WITNESS_STAGES
from ..core.tiering import plan_patch
from ..core.types import (
    ConsistencyError,
    CompiledOpBypassError,
    FencedError,
    MemorySnapshot,
    PauseReceipt,
    RankReceipt,
    RankWitness,
    WitnessReport,
    RecoveryRequired,
    digest,
    parse_intent,
    strict_rpc_ok,
)
from ..core.witness import parity
from .numeric import with_steps


# Failures of pure staging are negative votes. Transport, device and fencing
# failures still take the recovery path.
_PREPARE_ERRORS = (
    ConsistencyError,
    ValueError,
    SyntaxError,
    NameError,
    ImportError,
    TypeError,
    KeyError,
    AttributeError,
)


class Worker:
    """Engine hooks operate only inside the admission fence. A vote cannot install code."""

    def __init__(self, caps, incarnation, logical, ranks, device=None, epoch=0):
        self.caps, self.identity, self.logical = caps, incarnation, logical
        self.fence = CommandFence(ranks, epoch)
        self.banks = GraphBankPool(logical.version, caps.max_banks, device)
        self.bank = self.compiler = self.strategy = self.target = self._active_tx_id = None
        self.buckets = ()
        self.binder, self.stats = HotBinder(), CallCounters()
        self.replays = self.python_calls = self.materializations = 0
        self.evicted = None
        self.sync_compilations = 0
        self.sealed = ()
        self.trial_hooks = None
        self.shadow = None
        self.plan = None
        self.runtime_history = {}
        self.fault = None
        self.history = []
        self.dispatch = []

    def memory(self):
        return MemorySnapshot()

    def markers(self):
        return {}

    def snapshot(self, *, include_memory=False):
        stats = self.stats
        return RankWitness(
            self.identity.rank,
            self.identity.dp_rank,
            self.logical.version,
            self._active_tx_id,
            self.identity,
            self.logical,
            dict(stats.capture_call_counts),
            dict(stats.infer_call_counts),
            dict(stats.eager_call_counts),
            stats.stream_state_unknown,
            self.markers(),
            self.replays,
            self.python_calls,
            self.compiler.dynamo_graph_breaks_delta if self.compiler else 0,
            int(self.bank is not None),
            self.banks.inventory(),
            self.bank.graph_map if self.bank else {},
            self.compiler,
            self.memory() if include_memory else MemorySnapshot(),
            dynamo_unique_graphs_delta=self.compiler.dynamo_unique_graphs_delta if self.compiler else 0,
        )

    def receipt(self, env, op, *, cpu_only=False, **kw):
        stage = self.banks.staged_banks.get(env.tx_id)
        if op == "materialize" and stage:
            kw["capture_profile_ms"] = getattr(self, "capture_profile_ms", {})
        if (
            op == "materialize"
            and self.plan
            and self.plan.requires_compiler_invalidation
            and self.strategy != "reuse"
        ):
            hook = getattr(self, "hook", None)
            kw.update(
                invalidate_ms=getattr(hook, "invalidate_ms", 0.0),
                recompile_ms=getattr(hook, "recompile_ms", 0.0),
            )
        return RankReceipt(
            self.identity.rank,
            self.identity.dp_rank,
            op,
            env.tx_id,
            env.controller_term,
            self.logical.version,
            self._active_tx_id,
            self.target,
            self.identity,
            self.logical,
            self.strategy,
            self.buckets,
            self.banks.inventory(),
            stage.state.value if stage else None,
            self.evicted,
            self.bank.graph_map if self.bank else {},
            self.compiler,
            self.memory() if op == "memory" and not cpu_only else MemorySnapshot(),
            self.caps,
            **kw,
        )

    def prepare(self, env, base, manifest, plan, *, shadow=False):
        if self._active_tx_id:
            raise ConsistencyError("transaction_already_pending", server_untouched=True)
        intent = parse_intent(manifest["intent"])
        rollback_of = manifest.get("rollback_of") if manifest["kind"] == "rollback" else None
        if (
            intent.base_version != base
            or base != self.logical.version
            or manifest["version"] != env.manifest_digest
            or (
                manifest["kind"] != "rollback"
                and digest({"intent": manifest["intent"], "slots": manifest["slots"]})
                != env.manifest_digest
            )
            or plan != plan_patch(intent, self.caps, rollback_of=rollback_of)
        ):
            raise ConsistencyError("worker tier floor or manifest mismatch", server_untouched=True)
        if manifest["kind"] == "rollback":
            restore = manifest.get("restore")
            if (
                not rollback_of
                or rollback_of["intent"]["base_version"] != env.manifest_digest
                or restore is None
                or (digest(restore) if restore else self.banks.baseline) != env.manifest_digest
            ):
                raise ConsistencyError("rollback manifest mismatch", server_untouched=True)
        if manifest["kind"] == "prewarm":
            if plan.requires_compiler_invalidation and not getattr(
                self, "supports_compiled_snapshots", False
            ):
                raise ConsistencyError("unpaired compiler prewarm", server_untouched=True)
            self.banks.eviction_candidate(env.manifest_digest, prewarm=True)
        self.native_meta = ()
        if intent.native_artifacts:
            if not getattr(self, "native_verifier", None) or any(
                ref.target_symbol.partition(":")[0] == module.module_name
                for module in intent.modules
                for ref in intent.native_artifacts
            ):
                raise ConsistencyError(
                    "requires isolated native targets", server_untouched=True, needs_cold_restart=True
                )
            self.native_meta = tuple(
                self.native_verifier.verify_static(r) for r in intent.native_artifacts
            )
        if not shadow and plan.recapture_decode_graph and hasattr(self, "attach_baseline_if_needed"):
            if getattr(self, "baseline_mode", None) == "marked_on_first_attach":
                if not self.attached:
                    raise FencedError("marked Base requires pre-arm bootstrap")
            else:
                self.attach_baseline_if_needed()
        self.old = self.logical, self.identity, self.bank, self.compiler
        self.plan, self.intent, self.manifest = plan, intent, manifest
        self.target, self._active_tx_id = env.manifest_digest, env.tx_id
        self.strategy = {1: "hot_fast", 2: "recapture", 3: "runtime_reconfig", 4: "generation_swap"}[
            plan.effective_tier
        ]
        resident = self.banks.committed_banks.get(self.target)
        self.replace_prewarm = bool(plan.recapture_clean_graph and resident and resident.state.value == "prewarmed")
        if plan.requires_compiler_invalidation and (not resident or self.replace_prewarm):
            self.strategy = "recompile_and_recapture"
        elif plan.recapture_decode_graph and resident and not self.replace_prewarm:
            self.strategy = "reuse"
        self.buckets = () if self.strategy == "reuse" else plan.affected_buckets or ()
        self.evicted = None
        self.activated = self.built = False
        # Rollback rebuilds the parent's slots even for a module-only inverse.
        has_slots = bool(
            intent.slots
            or (manifest["kind"] == "rollback" and (manifest.get("restore") or {}).get("slots"))
        )
        if shadow:
            # Compile only. Never exec module initializers, builders or touch device telemetry.
            for source in intent.slots.values():
                compile_slot(source)
            for module in intent.modules:
                compile(module.new_source, module.rel_path, "exec", dont_inherit=True)
        else:
            try:
                self.stage()
            except BaseException as exc:
                # A pre-exec rejection on a later module cannot vouch for a
                # preceding initializer or slot builder in the same vote.
                if len(intent.modules) > 1 or has_slots:
                    exc.server_untouched = False
                if self.binder.active_tx_id == env.tx_id:
                    self.binder.finish(env.tx_id, False)
                self.old = self.target = self._active_tx_id = None
                raise
        # A successful rank can have run initializers before another rank rejects.
        return self.receipt(
            env,
            "prepare",
            cpu_only=shadow,
            server_untouched=shadow or not (intent.modules or has_slots),
        )

    def _prepare_error(self, env, op, exc, *, cpu_only=False):
        return self.receipt(
            env,
            op,
            cpu_only=cpu_only,
            error=str(exc) or type(exc).__name__,
            server_untouched=bool(getattr(exc, "server_untouched", False)),
            needs_cold_restart=bool(getattr(exc, "needs_cold_restart", False)),
        )

    def command(
        self,
        env,
        op,
        base=None,
        manifest=None,
        plan=None,
        *,
        replace_workers=False,
        preserve_prewarm=False,
        flush_after=False,
    ):
        was_paused = self.fence.paused == env.tx_id
        if op == "resume" and self._active_tx_id:
            raise FencedError("uncommitted transaction")
        self.fence.check(env, op, replace=replace_workers)
        self.history = (self.history + [op])[-64:]
        if op == "shadow_prepare":
            import copy

            if self.shadow or self._active_tx_id or plan.effective_tier > 3:
                raise ConsistencyError("transaction_already_pending")
            try:
                if manifest.get("prepared") or manifest["kind"] == "stage":
                    from .shadow_compiler import preflight

                    preflight(self, parse_intent(manifest["intent"]))
                vote = copy.copy(self).prepare(env, base, manifest, plan, shadow=True)
            except _PREPARE_ERRORS as exc:
                return self._prepare_error(env, "prepare", exc, cpu_only=True)
            self.shadow = env, base, manifest, plan, vote
            return vote
        if op == "pause":
            self.drain()
            if getattr(self, "baseline_mode", None) == "marked_on_first_attach" and not self.attached:
                try:
                    self.attach_baseline_if_needed()
                except Exception as exc:
                    raise RecoveryRequired("marked Base bootstrap failed") from exc
            return True
        if op == "resume":
            if self.shadow and self.shadow[0].tx_id == env.tx_id:
                self.shadow = None
            if was_paused:
                self.release()
            return True
        if op in WITNESS_STAGES:
            snapshot = self.snapshot()
            if op == "active" and flush_after:
                self.flush()
            return snapshot
        if op == "inspect":
            return self.receipt(env, op)
        if self.shadow and op == "materialize":
            raise FencedError("collective capture before seal")
        if self.shadow and op in ("seal_shadow", "abort"):
            shadow_env, head, body, planned, vote = self.shadow
            if env.tx_id != shadow_env.tx_id:
                raise FencedError("shadow owner changed")
            self.shadow = None
            if op != "abort":
                if (
                    self.logical.version != head
                    or self.banks.inventory() != vote.resident_banks
                    or self.caps != vote.capabilities
                    or self.identity != vote.incarnation
                    or self.logical != vote.logical_state
                    or env.base_epoch != shadow_env.base_epoch
                    or env.controller_term != shadow_env.controller_term
                ):
                    return self.receipt(env, "materialize", error="shadow CAS failed")
                try:
                    if body.get("prepared"):
                        from .shadow_compiler import specification

                        spec = specification(
                            self, parse_intent(body["intent"]), env.controller_term, env.base_epoch
                        )
                        self.sealed = self.jobs.seal(spec)
                        self.jobs.cancel()
                    sealed = self.prepare(env, head, body, planned)
                    if any(m["fx"].get("binding_digest") != self.binding_digest for m, _ in self.sealed):
                        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
                except (*_PREPARE_ERRORS, OSError) as exc:
                    self.sealed = ()
                    if body.get("prepared"):
                        self.jobs.cancel()
                    return self._prepare_error(env, "materialize", exc)
                if op == "seal_shadow":
                    return self.receipt(env, "materialize", server_untouched=sealed.server_untouched)
        if op == self.fault:
            self.fault = None
            return self.receipt(env, op, error="injected " + op)
        if op == "prepare":
            try:
                return self.prepare(env, base, manifest, plan)
            except _PREPARE_ERRORS as exc:
                return self._prepare_error(env, op, exc)
        if op in ("abort", "commit"):
            self.sealed = ()
            if op == "commit" and getattr(self, "jobs", None):
                self.jobs.cancel()
        if op == "abort" and not self._active_tx_id:
            return self.receipt(env, op)
        if (
            self._active_tx_id != env.tx_id
            or self.target != env.manifest_digest
            or (op not in TRIAL_OPS and base != self.old[0].version)
        ):
            raise FencedError("wrong transaction")
        if op in TRIAL_OPS:
            if not self.activated or self.manifest["kind"] != "stage":
                raise FencedError("trial not active")
            from .hooks import trial_observation

            return trial_observation(self, op)
        if op == "clean":
            if not self.activated or not self.plan.recapture_clean_graph or self.clean:
                raise FencedError("unexpected clean stage")
            try:
                self.recapture_clean()
            except ConsistencyError as exc:
                return self.receipt(env, op, error=str(exc), server_untouched=False)
            except Exception as exc:
                raise RecoveryRequired("clean recapture interrupted") from exc
        elif op == "materialize":
            if self.built or manifest != self.manifest or self.plan != plan:
                raise FencedError("materialize without matching vote")
            self.materializations += 1
            try:
                if self.strategy == "recompile_and_recapture" and not self.sealed:
                    self.sync_compilations += 1
                self.build()
                self.built = True
            except Exception as exc:
                import logging
                from ..core.types import BankState

                logging.getLogger(__name__).exception("worker materialize failed")
                cause = getattr(exc, "inner_exception", None)
                if not isinstance(cause, ConsistencyError):
                    cause = exc
                if isinstance(cause, ConsistencyError) and (
                    cause.server_untouched
                    or env.tx_id not in self.banks.staged_banks
                    or (
                        isinstance(cause, CompiledOpBypassError)
                        and self.banks.staged_banks[env.tx_id].state == BankState.VALIDATED
                    )
                ):
                    return self.receipt(
                        env,
                        op,
                        error=str(cause),
                        server_untouched=False,
                        needs_cold_restart=cause.needs_cold_restart,
                    )
                if env.tx_id in self.banks.staged_banks:
                    self.banks.staged_banks[env.tx_id].state = BankState.POISONED
                return self.receipt(env, op, error=f"{type(exc).__name__}: {exc}", fatal=True, server_untouched=False)
        elif op == "activate":
            if self.activated or not self.built:
                raise FencedError("unprepared activation")
            self.activated = True
            try:
                if self.plan.recapture_decode_graph:
                    self.bank = self.banks.select(env.tx_id, self.target)
                self.install()
                self.logical = replace(self.logical, version=self.target, manifest_digest=self.target)
                self.flush()
                if getattr(self, "fuse_witness", False):
                    return self.receipt(
                        env, op, server_untouched=False, post_apply_witness=self.snapshot()
                    )
            except ConsistencyError as exc:
                return self.receipt(env, op, error=str(exc), server_untouched=False)
        elif op in ("abort", "commit"):
            commit = op == "commit"
            if commit and not self.activated:
                raise RecoveryRequired("commit before activation")
            if preserve_prewarm and (self.manifest["kind"] != "prewarm" or not self.built):
                raise RecoveryRequired("invalid prewarm promotion")
            if hasattr(self, "strip"):
                self.strip()
            if self.binder.active_tx_id:
                self.binder.finish(env.tx_id, commit, self.target)
            if not commit:
                self.logical, self.identity, self.bank, self.compiler = self.old
                self.restore()
                self.flush()
                self.evicted = self.banks.abort(env.tx_id, preserve_prewarm=preserve_prewarm)
            elif self.plan.recapture_decode_graph:
                evict = (
                    self.intent.base_version
                    if self.plan.rollback and self.caps.evict_on_rollback
                    else None
                )
                self.evicted = self.banks.commit(env.tx_id, self.target, evict_version=evict)
            self.trial_hooks = None
            self.finish(commit)
            self.old = self.target = self._active_tx_id = None
            if hasattr(self, "assert_post_tx_clean"):
                self.assert_post_tx_clean()
        else:
            raise ValueError(op)
        return self.receipt(env, op, server_untouched=op == "materialize")

    def drain(self):
        pass

    def release(self):
        pass

    def flush(self):
        pass

    def finish(self, commit):
        pass


class SerialAdapter:
    """One exclusive synchronous owner. RPC utilities require positive acks from every worker."""

    @property
    def ranks(self):
        return self._ranks

    def _acks(self, results):
        if len(results) != len(self.ranks) or not all(map(strict_rpc_ok, results)):
            raise RecoveryRequired("negative or missing worker acknowledgement")

    async def pause(self, envelope, *, drain_timeout_s=30.0):
        start = monotonic_ns()
        self._acks(self.rpc(envelope, "pause"))
        return PauseReceipt(envelope.tx_id, uuid4().hex, 0, 0, 0, start, (monotonic_ns() - start) / 1e6)

    async def resume(self, envelope):
        self._acks(self.rpc(envelope, "resume"))

    async def shadow_prepare(self, envelope, base_version, target_manifest, plan):
        return self.rpc(envelope, "shadow_prepare", base_version, target_manifest, plan)

    async def prepare(self, envelope, base_version, target_manifest, plan):
        return self.rpc(envelope, "prepare", base_version, target_manifest, plan)

    async def background(self, action, request):
        from .shadow_compiler import background

        if hasattr(self, "workers"):
            return [background(w, action, request) for w in self.workers]
        return self._collect(self.route, "background", action, request)

    async def trial_control(self, envelope, op, expected_version, plan):
        return await self.witness(envelope, op, expected_version, plan, probes=())

    @property
    def default_probes(self):
        return getattr(self, "probes", ())

    async def scheduler_evidence(self):
        return {}

    async def run_serialized_expiry(self, abort_fn):
        await abort_fn()

    async def strip_trial(self, tx):
        if hasattr(self, "workers"):
            for w in self.workers:
                if w._active_tx_id == tx:
                    w.strip()
        else:
            self.utility(self.route, "strip_trial", tx)

    async def discard_shadow(self, tx_id):
        for worker in self.workers:
            if worker.shadow and worker.shadow[0].tx_id == tx_id:
                worker.shadow = None

    async def seal_shadow(self, envelope, base_version):
        # Unanimous paused staging before any rank enters collective capture.
        return self.rpc(envelope, "seal_shadow", base_version)

    async def materialize(self, envelope, base_version, target_manifest, plan):
        return self.rpc(envelope, "materialize", base_version, target_manifest, plan)

    async def transition(
        self, envelope, op, base_version, target_version=None, *, replace=False, preserve_prewarm=False
    ):
        if op in TARGETED_TRANSITIONS and target_version != envelope.manifest_digest:
            raise FencedError("wrong target")
        return self.rpc(
            envelope, op, base_version, replace_workers=replace, preserve_prewarm=preserve_prewarm
        )

    async def witness(self, envelope, stage, expected_version, plan, *, probes=()):
        outcomes = ()
        # None requests a structural-only restored witness. Empty tuples still
        # run the adapter's default canary after materialization.
        if stage in ("active", "restored", "restart") and probes is not None:
            self.strict_probe = plan.rollback or plan.recapture_clean_graph
            try:
                outcomes = tuple(self.probe(stage, probes))
            finally:
                self.strict_probe = False
        ranks = self.rpc(envelope, stage)
        outcomes = with_steps(outcomes, ranks)
        return WitnessReport(
            envelope.tx_id,
            stage,
            expected_version,
            plan.effective_tier,
            time_ns(),
            tuple(ranks),
            outcomes,
            restore_accuracy_passed=stage == "restored" and parity(outcomes),
        )


class HybridRsiVllmExtension(SleepExtension):
    """vLLM worker_extension_cls mixin. No CUDA/NPU initialization on import."""

    def check_cleanliness(self):
        from .hooks import check_cleanliness

        return check_cleanliness(self)

    def rss_anatomy(self):
        from .runtime import rss_anatomy

        return dict(rss_anatomy(), rank=getattr(self, "rank", None))

    def hybridrsi_control(self, op, *args, **kwargs):
        if op in ("check_cleanliness", "rss_anatomy"):
            return getattr(self, op)()
        from .attach import assigned_devices
        from .hooks import observe
        from ..core.types import TxEnvelope
        from ..core.wire import from_wire, to_wire, _unpack_plan

        assigned_devices()
        import torch

        with torch.inference_mode():
            if op == "install":
                if hasattr(self, "_hybridrsi"):
                    raise ConsistencyError("already installed")
                # Resolve the registered public factory only on the install RPC.
                from . import VllmWorker

                self._hybridrsi = VllmWorker(
                    self, compiler=getattr(self, "hybridrsi_compiler", None), **kwargs
                )
                return True
            worker = self._hybridrsi
            if op == "excluded_probe":
                return worker.set_excluded_probe(*args)
            if op == "reclaim":
                return worker.reclaim()
            if op == "observe_open":
                worker.drain()
                worker.attach_baseline_if_needed()
                if worker.verify_stack:
                    raise ConsistencyError("overlapping observation")
                worker.verify_stack = observe(worker)
                return True
            if op == "observe_close":
                worker.strip()
                return True
            if op == "background":
                from .shadow_compiler import background

                return background(worker, *args)
            if op == "strip_trial":
                if worker._active_tx_id == args[0]:
                    worker.strip()
                return True
            if op == "discard_shadow":
                if worker.shadow and worker.shadow[0].tx_id == args[0]:
                    worker.shadow = None
                return True
            if op == "snapshot":
                row, dispatch, artifacts = worker.evidence_snapshot(**kwargs)
                return to_wire((row, dispatch, artifacts))
            if op == "inject_once":
                if os.getenv(
                    "VAHS_ALLOW_FAULT_INJECT", os.getenv("HYBRIDRSI_ALLOW_FAULT_INJECT")
                ) != "1" or args[0] not in (
                    "prepare",
                    "activate",
                ):
                    raise ValueError("fault injection disabled")
                if args[1] == worker.identity.rank:
                    worker.fault = args[0]
                return True
            if op == "freeze_stats":
                worker.stats.freeze_stats()
                return True
            env, *params = args
            if isinstance(env, dict):
                env = from_wire(env, TxEnvelope)
            if op in ("prepare", "materialize", "shadow_prepare"):
                params[-1] = _unpack_plan(params[-1])
            result = worker.command(env, op, *params, **kwargs)
            return to_wire(result)

    hotswap_control = orsi_control = rsi_graph = hybridrsi_control

    def hsb_memory(self):
        from .collector import hsb_memory

        return hsb_memory()
