"""vLLM V2 exclusive LLM.generate adapter. Only workers import device libraries."""

import copy
import hashlib
import json
import os
from collections import Counter
from functools import partial
from pathlib import Path
from uuid import uuid4

from ..core.binding import build_slot, stage_modules as stage_modules
from ..core.graph_bank import (
    descriptor_key,
    graph_identity_map,
    reclaim_memory,
    reset_graph as reset_graph,
)
from ..core.protocol import WITNESS_OPS as WITNESS_OPS
from ..core.types import (
    AdapterCapabilities,
    CompiledOpBypassError as CompiledOpBypassError,
    ConsistencyError,
    LogicalState,
    MemorySnapshot as MemorySnapshot,
    PhysicalIncarnation,
    ProbeOutcome as ProbeOutcome,
    RankReceipt as RankReceipt,
    RankWitness as RankWitness,
    RecoveryRequired,
    TxEnvelope as TxEnvelope,
    digest,
    strict_rpc_ok,
    to_wire as to_wire,
)
from ..core.wire import _unpack_plan as _unpack_plan, _unpack_row as _unpack_row, from_wire as from_wire
from . import capture, hooks
from .attach import (
    adopt_base as adopt_base,
    assigned_devices,
    check_owners as check_owners,
    managers,
    rank_identity,
)
from .capture import (
    GraphCaptureController,
    _capture_model as _capture_model,
    _capture_pool as _capture_pool,
    _coalesced_capture_gc as _coalesced_capture_gc,
    _freeze_boot_heap_once as _freeze_boot_heap_once,
    _pool_attributes as _pool_attributes,
    preserve_boot_freeze_gc as preserve_boot_freeze_gc,
)
from .collector import WitnessCollector, _sample_weights as _sample_weights, hsb_memory as hsb_memory
from .compiler import (
    _MISSING as _MISSING,
    CompilerInvalidationError as CompilerInvalidationError,
    NativeCompilerCacheHook,
    ScopedVllmBackendObserver,
    _compilation_mode,
    _patch_vllm_envs as _patch_vllm_envs,
    _restore_attributes as _restore_attributes,
    validate_w8a8_fusions as validate_w8a8_fusions,
    verify_slots as verify_slots,
)
from .compiler_bank import (
    CompilerSnapshotBank as CompilerSnapshotBank,
    configuration as configuration,
    executable as executable,
    state as state,
)
from .compiler_lifecycle import CompilerLifecycle
from .fingerprint import (
    Semantic as Semantic,
    binding_digest as binding_digest,
    callable_code as callable_code,
    comparable as comparable,
)
from .hooks import (
    HookStack,
    _Policy,
    _Sampler,
    _SilentMarker as _SilentMarker,
    assert_post_tx_clean as assert_post_tx_clean,
    compiler_cleanliness as compiler_cleanliness,
    observe,
    trial_cleanliness as trial_cleanliness,
)
from .markers import (
    ROUTES as ROUTES,
    CaptureDescriptors as CaptureDescriptors,
    KernelLaunch as KernelLaunch,
    compiled_touch as compiled_touch,
    validate_storage as validate_storage,
)
from .native import (
    NativeArtifactVerifier,
    native_binding as native_binding,
    native_locations as native_locations,
)
from .numeric import (
    excluded_window as excluded_window,
    numeric as numeric,
    spec_totals as spec_totals,
    speculation as speculation,
    with_spec as with_spec,
)
from .patching import (
    MarkerInjector as MarkerInjector,
    activate_bindings,
    binding_code,
    marker_injector as marker_injector,
    slot_digest,
    stage_bindings,
)
from .quirks import (
    VLLM_ENV_KEYS as VLLM_ENV_KEYS,
    edited_fused_norm as edited_fused_norm,
    find_text_attention,
    first_input_norm as first_input_norm,
    is_decode_only as _decode_only,  # noqa: F401
    sample_tensor_bytes as _sample_tensor_bytes,  # noqa: F401
)
from .runtime import (
    SleepExtension as SleepExtension,
    TurboCaMemGenerationHook as TurboCaMemGenerationHook,
    VllmRuntimeController,
    allow_nz2 as allow_nz2,
    rss_anatomy as rss_anatomy,
)
from .serial import (
    VllmAscendAdapter as VllmAscendAdapter,
    VllmAscendHotSwapAdapter as VllmAscendHotSwapAdapter,
)
from .targets import TargetResolver, resolve_symbol
from .worker import (
    HybridRsiVllmExtension as HybridRsiVllmExtension,
    SerialAdapter as SerialAdapter,
    Worker,
)


def __getattr__(name):
    if name == "_BOOT_HEAP_FROZEN_PID":
        return capture._BOOT_HEAP_FROZEN_PID
    raise AttributeError(name)


class VllmWorker(Worker):
    """One process per rank. Selective capture shares only untouched descriptors and metadata."""

    fuse_witness = True

    def __init__(
        self,
        worker,
        *,
        compiler=None,
        incarnation_epoch=0,
        max_banks=2,
        evict_on_rollback: bool = True,
        baseline_mode="adopt_stock",
        native_verifier=None,
        engine_flush=False,
        preserve_boot_freeze: bool = True,
        coalesce_capture_gc: bool = False,
        suppress_post_capture_empty_cache: bool = False,
    ):
        self.preserve_boot_freeze = preserve_boot_freeze
        self.coalesce_capture_gc = coalesce_capture_gc
        self.suppress_post_capture_empty_cache = suppress_post_capture_empty_cache
        devices = assigned_devices()
        import torch
        from vllm_ascend.compilation import acl_graph

        self.runner, self.cfg = worker.model_runner, worker.vllm_config
        self.model, self.backend = self.runner.get_model(), acl_graph
        pc = self.cfg.parallel_config
        manager = getattr(self.runner, "cudagraph_manager", None)
        dp, tp, rank = rank_identity(pc, worker.rank, devices)
        graph_mode = getattr(
            manager, "cudagraph_mode", getattr(self.cfg.compilation_config, "cudagraph_mode", None)
        )
        mode_name = getattr(graph_mode, "name", str(graph_mode).split(".")[-1])
        eager = bool(getattr(self.cfg.model_config, "enforce_eager", False)) or mode_name == "NONE"
        sizes = () if eager else tuple(sorted({d.num_tokens for d in getattr(manager, "graphs", {})}))
        if not eager and (mode_name != "FULL_DECODE_ONLY" or not sizes):
            raise ValueError("FULL_DECODE_ONLY graphs required")
        if baseline_mode not in ("adopt_stock", "marked_on_first_attach"):
            raise ValueError("invalid baseline mode")
        self.baseline_mode = baseline_mode
        self.raw_worker = worker
        self.engine_flush = engine_flush
        self.prefix_cache = self.cfg.cache_config.enable_prefix_caching
        self.native_verifier = native_verifier or NativeArtifactVerifier()
        mc = self.cfg.model_config
        mode = _compilation_mode(self.cfg.compilation_config.mode)
        if not eager and compiler is None and mode != "0":
            compiler = NativeCompilerCacheHook(
                self.runner,
                ScopedVllmBackendObserver(self.runner),
                ("AscendRMSNorm", "AscendGemmaRMSNorm", "AscendSiluAndMul"),
            )
        ops = tuple(compiler.ops) if compiler else ()
        caps = AdapterCapabilities(
            "vllm_ascend",
            "NONE" if eager else "FULL_DECODE_ONLY",
            mode,
            eager,
            sizes,
            not eager,
            supports_online_shadow_prepare=not eager
            and (
                (mode == "0" and os.getenv("VAHS_ENABLE_SHADOW") == "1")
                or (
                    mode == "3"
                    and bool(os.getenv("VAHS_SHADOW_FACTORY"))
                    and bool(os.getenv("VAHS_CANN_VERSION"))
                    and isinstance(compiler, NativeCompilerCacheHook)
                    and isinstance(compiler.observe, ScopedVllmBackendObserver)
                    and callable(
                        getattr(getattr(torch, "compiler", None), "load_compiled_function", None)
                    )
                )
            ),
            supports_fused_post_apply_witness=self.fuse_witness,
            supports_compiler_invalidation=compiler is not None,
            compiled_lowered_ops=ops,
            max_banks=max_banks,
            evict_on_rollback=evict_on_rollback,
            draft_classes=tuple(
                sorted(
                    {
                        type(m).__module__ + "." + type(m).__qualname__
                        for m in getattr(
                            getattr(getattr(self.runner, "speculator", None), "model", None),
                            "modules",
                            lambda: (),
                        )()
                    }
                )
            ),
            prefix_cache=self.prefix_cache,
            descriptors={
                descriptor_key(d): [d.num_tokens, getattr(d, "num_reqs", None) or d.num_tokens]
                for d in manager.graphs
            }
            if not eager
            else {},
            opaque_ops=tuple(getattr(compiler, "opaque_ops", ())),
        )
        weights, ptrs = _sample_weights(self.model, torch)
        proc = Path("/proc/self")
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        physical = devices[torch.npu.current_device()]
        ident = PhysicalIncarnation(
            rank,
            rank,
            tp,
            dp,
            0,
            rank if pc.enable_expert_parallel else 0,
            node,
            os.readlink(proc / "ns/pid"),
            os.getpid(),
            (proc / "stat").read_text().rsplit(")", 1)[1].split()[19],
            uuid4().hex,
            f"{node}:{physical}",
            digest(ptrs),
            incarnation_epoch,
        )
        logical = LogicalState(
            "Base",
            "Base",
            str(mc.model),
            hashlib.sha256(
                json.dumps(mc.hf_config.to_dict(), sort_keys=True, default=str).encode()
            ).hexdigest(),
            str(mc.dtype),
            pc.tensor_parallel_size,
            pc.data_parallel_size,
            1,
            pc.enable_expert_parallel,
            len(ptrs),
            weights,
        )
        super().__init__(
            caps, ident, logical, range(pc.data_parallel_size * pc.tensor_parallel_size), torch.npu
        )
        self._retired_external_events = []
        self.banks.on_retire_graph = partial(
            capture.retire_external_events,
            events=self._retired_external_events,
            event_type=getattr(torch.npu, "ExternalEvent", None),
        )
        self.hook = compiler
        self.supports_compiled_snapshots = isinstance(compiler, NativeCompilerCacheHook) and isinstance(
            compiler.observe, ScopedVllmBackendObserver
        )
        self.runtime = getattr(worker, "hybridrsi_runtime", None)
        self.stats.capturing = torch.npu.is_current_stream_capturing
        self.slots = {}
        self.capture_window = False
        self.native_sampler = self.runner.sampler
        self.attached = self.clean = False
        self.verify_stack = None
        self.bucket_replays = Counter()
        self.excluded_probe_calls = Counter()
        self.capture_hits = {}
        self.native_meta = ()
        self.native_tag = None
        self._deferred = None
        self.boot_map = {} if eager else graph_identity_map(manager.graphs.items())

    def attention(self):
        return find_text_attention(self.model)

    def reclaim(self):
        import torch

        reclaim_memory(torch.npu)
        return True

    def drain(self):
        self.banks.device.synchronize()
        for _, _, manager in managers(self.runner):
            stream = getattr(manager, "update_stream", None)
            if stream is not None:
                stream.synchronize()

    def _uses_runtime_controller(self):
        return isinstance(self.runtime, VllmRuntimeController)

    def attach_baseline_if_needed(self):
        return GraphCaptureController(self).attach_baseline_if_needed()

    _hook_state = hooks.hook_state
    strip = hooks.strip
    set_excluded_probe = hooks.set_excluded_probe
    wrap = hooks.wrap

    def assert_post_tx_clean(self):
        hooks.assert_post_tx_clean(worker=self)

    def _check_serving_graphs(self):
        WitnessCollector(self)._check_serving_graphs()

    def receipt(self, env, op, **kw):
        return WitnessCollector(self).receipt(super().receipt, env, op, **kw)

    def snapshot(self, *, include_memory=False):
        return WitnessCollector(self).snapshot(super().snapshot, include_memory=include_memory)

    def memory(self):
        return WitnessCollector(self).memory()

    def markers(self):
        return WitnessCollector(self).markers()

    def evidence_snapshot(self, *, include_memory=False):
        return WitnessCollector(self).evidence_snapshot(include_memory=include_memory)

    def _select(self):
        GraphCaptureController(self)._select()

    def _capture(self, tx, version, sizes, slots, old, old_params):
        return GraphCaptureController(self)._capture(tx, version, sizes, slots, old, old_params)

    def _draft_model(self):
        return getattr(getattr(self.runner, "speculator", None), "model", None)

    def _targets(self):
        return TargetResolver(self.model, self._draft_model(), resolve_symbol, first_input_norm)

    def _markers(self):
        return marker_injector(
            self.model,
            self._draft_model(),
            self.binder,
            getattr(getattr(self, "intent", None), "modules", ()),
            compiled=self.plan.requires_compiler_invalidation,
            clean=self.clean,
            stats=getattr(self, "stats", None),
        )

    def patch_target(self, stack, sizes):
        targets = getattr(self.plan, "executable_targets", self.plan.affected_symbols)
        native = {m.ref.target_symbol for m in self.native_meta}
        self._markers().patch_target(stack, targets, native)

    def _operator_groups(self, owner):
        return self._targets().operator_groups(owner)

    def _draft_slots(self, targets):
        return self._targets().draft_slots(targets, {m.ref.target_symbol for m in self.native_meta})

    def _patch_one(self, stack, symbol, slot):
        self._markers().patch_one(stack, symbol, slot)

    def _binding_code(self, symbols, slots):
        return binding_code(symbols, slots, resolve_symbol)

    def fingerprint(self):
        return digest(
            [
                self._binding_code(self.plan.affected_symbols, self.slots),
                [m.ref.sha256 for m in self.native_meta],
            ]
        )

    def _bank_code(self, bank, slots):
        return digest([bank.candidate_key, self._binding_code(bank.binding_symbols, slots)])

    def _runtime_values(self, snapshot):
        keys = self.runtime_expected
        if isinstance(snapshot, dict):
            return {k: snapshot[k] for k in keys if k in snapshot}
        if len(keys) == 1 and snapshot is not None:
            return {next(iter(keys)): snapshot}
        return {}

    def binding_instances(self):
        spec = getattr(self.runner, "speculator", None)
        draft = getattr(spec, "model", None)
        return (
            *self.model.modules(),
            *getattr(draft, "modules", lambda: ())(),
            self.raw_worker,
            self.runner,
            getattr(self.runner, "cudagraph_manager", None),
            spec,
        )

    def _paired_graph(self):
        return self.plan.recapture_decode_graph and (
            self.supports_compiled_snapshots
            or (
                self.plan.requires_compiler_invalidation
                and isinstance(self.hook, NativeCompilerCacheHook)
            )
        )

    def stage(self):
        self._hook_baseline = self._hook_state()
        self._saved_epoch = getattr(self.hook, "epoch", 0)
        self.base_times = (0.0, 0.0)
        self.clean = False
        self._deferred = None
        self.binding_digest = ""
        self.saved_sampler = self.runner.sampler
        self.saved_slots = self.slots
        self.recompiled = False
        self.runtime_before = None
        self.snapshot_restore = False
        CompilerLifecycle(self).reserve()
        if self.intent.launch_updates or self.intent.env_updates:
            if self.runtime is None:
                self.runtime = VllmRuntimeController(self.raw_worker, defer_dispatch=True)
            runtime = self.runtime
            if not runtime or self.intent.env_updates or self.plan.effective_tier not in (1, 2, 3):
                raise ConsistencyError("unsupported live runtime change")
            self.runtime_before = copy.deepcopy(runtime.snapshot())
            self.runtime_expected = (
                self.runtime_history.get(self.logical.version)
                if self.plan.rollback
                else self.intent.launch_updates
            )
            if self.runtime_expected is None:
                raise ConsistencyError("missing committed runtime snapshot")
            if isinstance(runtime, VllmRuntimeController) and not self.plan.rollback:
                self.runtime_expected = runtime.effective_updates(self.runtime_expected)
            prior = self._runtime_values(self.runtime_before)
            if (
                prior.keys() != self.runtime_expected.keys()
                or not self.intent.launch_updates.keys() <= prior.keys()
            ):
                raise ConsistencyError("incomplete runtime snapshot")
            if not strict_rpc_ok(runtime.validate(self.runtime_expected, self.manifest["kind"])):
                raise ConsistencyError("runtime exceeds boot envelope")
        if any(
            k not in {"policy", *(f"attention@{n}" for n in self.caps.captured_buckets)}
            for k in self.intent.slots
        ):
            raise ConsistencyError("unregistered slot")
        if self.prefix_cache and not (
            self.engine_flush
            or callable(getattr(self.raw_worker, "flush_cache", None))
            or (
                not isinstance(self.runtime, VllmRuntimeController)
                and callable(getattr(self.runtime, "flush_cache", None))
            )
        ):
            raise ConsistencyError(
                "prefix cache requires confirmed EngineCore flush", server_untouched=True
            )
        if self.plan.recapture_clean_graph and self.baseline_mode != "adopt_stock":
            raise ConsistencyError("clean graphs cannot be externally marked", server_untouched=True)
        stage_bindings(self)

    def _parent_slots(self):
        return {k: build_slot(v) for k, v in self.manifest["restore"].get("slots", {}).items()}

    def _activate_bindings(self):
        activate_bindings(self)

    def _compiler_identity(self):
        return CompilerLifecycle(self).identity()

    def _compiler_base(self):
        CompilerLifecycle(self).ensure_base_calibrated()

    def build(self):
        restored = CompilerLifecycle(self).try_restore_snapshot()
        if not restored and getattr(self, "_deferred", None) is None:
            VllmWorker._activate_bindings(self)
        if self.runtime_before is not None:
            if not strict_rpc_ok(self.runtime.reconfigure(self.runtime_expected, self.manifest["kind"])):
                raise ConsistencyError("runtime update failed")
        if not restored:
            VllmWorker.materialize_graph(self)

    def materialize_graph(self):
        CompilerLifecycle(self).materialize()

    def recapture_clean(self):
        GraphCaptureController(self).recapture_clean()

    def observe_policy(self):
        self.verify_stack.patch(self.runner, "sampler", _Sampler(self, self.runner.sampler))

    def install(self):
        self.slots = self.next_slots
        if "policy" in self.plan.affected_slots:
            self.runner.sampler = (
                _Policy(self.slots["policy"], self.native_sampler)
                if "policy" in self.slots
                else self.native_sampler
            )
        if self.plan.recapture_decode_graph:
            self._select()
            self.verify_stack = observe(self)
        if "policy" in self.plan.affected_slots:
            if self.verify_stack is None:
                self.verify_stack = HookStack()
            self.observe_policy()
        if self.plan.recapture_decode_graph and self.bank.captured_digest != slot_digest(self.slots):
            raise ConsistencyError("graph/code digest mismatch")

    def restore(self):
        if self.runtime_before is not None and not strict_rpc_ok(
            self.runtime.restore(self.runtime_before)
        ):
            raise RecoveryRequired("runtime restoration failed")
        self.slots = self.saved_slots
        CompilerLifecycle(self).restore()
        self.runner.sampler = self.saved_sampler
        if self.plan.recapture_decode_graph:
            self._select()

    def flush(self):
        # EngineCore owns cache invalidation for the HTTP transport.
        self.banks.device.synchronize()
        if (
            getattr(self, "runtime", None) is not None
            and not (self.engine_flush and isinstance(self.runtime, VllmRuntimeController))
            and not strict_rpc_ok(self.runtime.flush_cache())
        ):
            raise ConsistencyError("prefix/recurrent/draft cache flush failed")

    def finish(self, commit):
        if getattr(self, "_deferred", None) is not None:
            self.binder.clear_rollback_marker()
        self._deferred = None
        self.saved_slots = self.next_slots = None
        if commit:
            CompilerLifecycle(self).commit()
        if commit and self.runtime_before is not None:
            if self.plan.rollback:
                self.runtime_history.pop(self.intent.base_version)
            else:
                self.runtime_history[self.target] = self._runtime_values(self.runtime_before)
        self.saved_sampler = None
        self.snapshot_restore = False
        CompilerLifecycle(self).release_observations()


VllmAscendWorkerExtension = V2HotSwapWorkerExtension = HybridRsiVllmExtension
