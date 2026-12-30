"""Compiler policy, executable seals and graph-bank pairing for one worker."""

from dataclasses import replace

from ..core.types import CompiledOpBypassError, ConsistencyError, digest
from .compiler import (
    CompilerInvalidationError,
    NativeCompilerCacheHook,
    ScopedVllmBackendObserver,
    validate_w8a8_fusions,
    is_w8a8,
    verify_slots,
)
from .compiler_bank import configuration, executable, state
from .fingerprint import Semantic, comparable
from .hooks import HookStack
from .patching import slot_digest
from .targets import python_slots


class CompilerLifecycle:
    """Worker state stays on its owner. This view never pins retired graphs."""

    def __init__(self, worker):
        self.worker = worker

    def paired(self):
        check = getattr(self.worker, "_paired_graph", None)
        return check is not None and check()

    def reserve(self):
        w = self.worker
        if w._paired_graph():
            w.snapshots.reserve(w.target)
            if w.plan.rollback and w.target == w.banks.baseline and w.strategy != "reuse":
                raise CompilerInvalidationError("resident Base missing")
            if w.strategy == "reuse" and not w.banks.committed_banks[w.target].compiler_snapshot:
                raise CompilerInvalidationError("missing committed compiler snapshot")

    def identity(self):
        w = self.worker
        modules = [
            Semantic()(compile(m.new_source, "<candidate>", "exec", dont_inherit=True))
            for m in w.intent.modules
        ]
        slots = {
            k: Semantic()(compile(v, "<slot>", "exec", dont_inherit=True))
            for k, v in w.manifest["slots"].items()
        }
        return digest(
            [
                modules,
                w.binding_digest,
                slots,
                [m.ref.sha256 for m in w.native_meta],
                w.plan.executable_targets,
            ]
        )

    def ensure_base_calibrated(self):
        w = self.worker
        hook = w.hook
        hook.capacity = w.banks.max_banks
        hook.cache_context = [configuration(w), w.plan.executable_targets]
        hook.rank_key = (w.identity.rank, w.identity.tp_rank, w.identity.dp_rank)
        current = w.bank.compiler_snapshot
        if current is not None:
            _, modules = w.snapshots.validate(w, w.bank, w._bank_code(w.bank, w.slots))
            if executable(state(modules)) != current.artifact_sha256:
                raise ConsistencyError("serving compiler state drift")
        if current is None or (
            w.plan.requires_compiler_invalidation and not comparable(current.regions, current.regions)
        ):
            before = hook.fingerprint_regions()
            if (
                w.plan.requires_compiler_invalidation
                and isinstance(hook.observe, ScopedVllmBackendObserver)
                and not comparable(before, before)
            ):
                if w.sealed:
                    raise ConsistencyError("shadow requires prior Base FX calibration")
                # Sample only under the transaction fence, with the original bindings.
                hook.invalidate_regions([digest(before)], (), clean=True)
                try:
                    before = hook.fingerprint_regions()
                    matches = hook.observe.matches.copy()
                    w.base_times = (hook.invalidate_ms, hook.recompile_ms)
                    if not comparable(before, before):
                        raise CompiledOpBypassError("missing Base FX reference")
                finally:
                    hook.restore()
                hook.observe.restore(before.copy(), matches)
            if current is None:
                w.bank.binding_symbols = w.plan.affected_symbols
            w.snapshots.save(
                w,
                w.bank,
                w._bank_code(w.bank, w.slots),
                current.parent_version if current else "",
                before,
            )

    def try_restore_snapshot(self):
        w = self.worker
        if not self.paired():
            return False
        w._compiler_base()
        if w.strategy != "reuse":
            return False
        bank = w.banks.committed_banks[w.target]
        if not w.plan.rollback and bank.candidate_key != w._compiler_identity():
            raise ConsistencyError("compiler binding mismatch")
        if w.plan.requires_compiler_invalidation:
            w._activate_bindings()
        code = w._bank_code(bank, w.next_slots)
        snap, _ = w.snapshots.validate(w, bank, code)
        if not w.plan.requires_compiler_invalidation:
            # Opaque/L3 edits share the already active executable.
            if snap.artifact_sha256 != w.bank.compiler_snapshot.artifact_sha256:
                raise ConsistencyError("graph-only reuse changed compiler state")
        else:
            w.snapshot_restore = True
            w.compiler = w.snapshots.restore(w, bank, code)
            return True
        return False

    def materialize(self):
        w = self.worker
        with HookStack() as stack:
            if self.paired() and not w.clean:
                w._capture_code = None
            if w.plan.requires_compiler_invalidation:
                self.invalidate_and_recompile(stack)
            if w.buckets:
                w.capture_profile_ms = {}
                w.banks.begin(
                    w._active_tx_id, w.target, replace_prewarm=getattr(w, "replace_prewarm", False)
                )
                w._capture(
                    w._active_tx_id,
                    w.target,
                    w.buckets,
                    w.next_slots,
                    w.bank.manager,
                    w.bank.params,
                )

            if w.plan.requires_compiler_invalidation:
                self.verify_recompiled()
            if w.buckets:
                bank = w.banks.staged_banks[w._active_tx_id]
                bank.captured_digest = slot_digest(w.next_slots)
                if w.plan.requires_compiler_invalidation and isinstance(w.hook, NativeCompilerCacheHook):
                    w.hook.attach_resources(bank)
                if self.paired():
                    self.save_snapshot(bank)

    def invalidate_and_recompile(self, stack):
        w = self.worker
        native = isinstance(w.hook, NativeCompilerCacheHook)
        supports_targets = callable(getattr(w, "patch_target", None))

        def after_reset():
            if getattr(w, "_deferred", None) is not None:
                w._activate_bindings()
            if supports_targets and w.buckets and w.plan.affected_symbols and not w.clean:
                # Bind first and fingerprint before adding capture-only markers.
                if self.paired():
                    w._capture_code = w._binding_code(w.plan.affected_symbols, w.next_slots)
                w.patch_target(stack, w.buckets)

        clean = getattr(w, "clean", False)
        if not clean:
            w.before_regions = w.hook.fingerprint_regions()
            observer = getattr(w.hook, "observe", None)
            w.before_fusions = observer.matches.copy() if isinstance(observer, ScopedVllmBackendObserver) else {}
        w.recompiled = True
        options = {}
        if native or supports_targets:
            options["after_reset"] = after_reset
        if native:
            options.update(clean=clean, sealed=w.sealed[int(clean)] if getattr(w, "sealed", ()) else None)
        identity = (
            [w._compiler_identity()]
            if native and supports_targets
            else [w.target, *[m.new_source for m in w.intent.modules]]
        )
        w.hook.invalidate_regions(identity, w.plan.affected_symbols, **options)
        if native and supports_targets and not clean:
            w.hook.invalidate_ms += w.base_times[0]
            w.hook.recompile_ms += w.base_times[1]
        if getattr(w, "_deferred", None) is not None:
            raise ConsistencyError("compiler skipped post-reset reference checks")

    def verify_recompiled(self):
        w = self.worker
        if hasattr(w.hook, "assert_no_aot_bypass"):
            w.hook.assert_no_aot_bypass()
        ok, w.compiler = w.hook.verify_recompiled(w.before_regions)
        from ..core.witness import valid_aot

        if (
            not valid_aot(w.compiler)
            if hasattr(w.compiler, "compiler_source")
            else w.compiler.aot_artifacts_loaded_delta != 0
        ):
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
        if not ok:
            raise CompiledOpBypassError("invalid recompile")
        if (
            any("AscendRMSNorm" in name for name in w.plan.affected_symbols)
            and is_w8a8(w.cfg, w.logical.model_ref)
        ):
            validate_w8a8_fusions(w.compiler.fx_fusion_pass_matches, w.before_fusions)

    def save_snapshot(self, bank):
        w = self.worker
        bank.binding_symbols = w.plan.affected_symbols
        bank.candidate_key = w._compiler_identity()
        code = (
            digest([bank.candidate_key, w._capture_code])
            if w._capture_code
            else w._bank_code(bank, w.next_slots)
        )
        if not w.plan.requires_compiler_invalidation:
            w.snapshots.save(w, bank, code, w.intent.base_version)
            if bank.compiler_snapshot.artifact_sha256 != w.bank.compiler_snapshot.artifact_sha256:
                raise ConsistencyError("graph-only capture changed compiler state")
            w.snapshots.share_resources(w.bank, bank)
            return
        if isinstance(w.hook.observe, ScopedVllmBackendObserver):
            required = (
                set()
                if w.clean
                else set(
                    python_slots(w.plan.executable_targets, {m.ref.target_symbol for m in w.native_meta})
                )
            )
            if not w.clean:
                required.update(w._draft_slots(w.plan.executable_targets))
            verify_slots(w.compiler.marker_slots, required)
        w.snapshots.save(w, bank, code, w.intent.base_version)
        w.compiler = replace(w.compiler, executable_sha256=bank.compiler_snapshot.artifact_sha256)

    def validate_post_probe(self):
        w = self.worker
        if w.trial_hooks is None:
            if w.recompiled:
                w.hook.assert_no_aot_bypass()
            if w.snapshot_restore and w.hook._counts() != w.restore_counts:
                raise CompiledOpBypassError("Dynamo activity during snapshot restore")
            if w.snapshot_restore and w.hook._loaded() != w.restore_loads:
                raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")
        elif w.recompiled or w.snapshot_restore:
            # Open trials have no resident loader hooks. Still check real counters
            # where available, and always validate the pinned callable below.
            w.hook.check_trial_loads(w.restore_loads if w.snapshot_restore else w.hook.aot_loaded_before)
        snap, modules = w.snapshots.validate(w, w.bank, w._bank_code(w.bank, w.slots))
        if executable(state(modules)) != snap.artifact_sha256:
            raise ConsistencyError("post-probe compiler drift")

    def undo_recompile(self):
        if self.worker.recompiled:
            self.worker.hook.restore()

    def restore(self):
        w = self.worker
        if w.snapshot_restore:
            w.snapshots.restore(w, w.bank, w._bank_code(w.bank, w.slots))
        self.undo_recompile()
        if isinstance(w.hook, NativeCompilerCacheHook):
            w.hook.epoch = w._saved_epoch

    def commit(self):
        w = self.worker
        if not isinstance(w.hook, NativeCompilerCacheHook):
            return
        if w.recompiled:
            w.hook.commit(w.target, w.intent.base_version if w.plan.rollback else None)
        restored = getattr(w, "snapshot_restore", False)
        versions = None
        if w.target != "Base" and hasattr(w, "_paired_graph") and (w.recompiled or restored):
            versions = [
                k
                for k, b in w.banks.committed_banks.items()
                if k != w.banks.baseline and b.compiler_snapshot and b.state.value != "prewarmed"
            ]
        w.hook.complete_policy(w.target, resident_versions=versions, restored=restored)

    def release_observations(self):
        w = self.worker
        if isinstance(w.hook, NativeCompilerCacheHook) and isinstance(
            w.hook.observe, ScopedVllmBackendObserver
        ):
            w.hook.observe.nodes = {}
        if getattr(w, "compiler", None) and getattr(w.compiler, "region_nodes", None):
            w.compiler = replace(w.compiler, region_nodes={})
