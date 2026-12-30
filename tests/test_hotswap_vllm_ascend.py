"""Offline vLLM 0.34 wrapper and on-disk AOT cache regressions."""

from contextlib import ExitStack, nullcontext
import gc
import json
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from vllm_ascend_hotswap import RecoveryRequired
from vllm_ascend_hotswap.adapters.vllm_ascend import (
    HybridRsiVllmExtension,
    CompilerInvalidationError,
    CompiledOpBypassError,
    NativeCompilerCacheHook,
    VllmWorker,
    to_wire,
    _capture_model,
    _coalesced_capture_gc,
    preserve_boot_freeze_gc,
)


class Wrapper:
    def __init__(self):
        self._allow_aot_compile = True
        self.aot_compiled_fn = "old"
        self.was_aot_compile_fn_loaded_from_disk = True


class NativeInvalidation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, VLLM_CACHE_ROOT="/prior"))
        os.environ.pop("VLLM_DISABLE_COMPILE_CACHE", None)
        self.config = SimpleNamespace(mode=3, cache_dir="/prior")
        self.runner = Mock()
        self.runner.vllm_config.compilation_config = self.config
        self.torch = Mock()
        self.torch._dynamo.utils.counters = {}
        self.reset = Mock(side_effect=self.reset_wrapper)
        modules = {
            "torch": self.torch,
            "vllm.config": SimpleNamespace(set_current_vllm_config=lambda _: nullcontext()),
            "vllm.envs": SimpleNamespace(),
            "vllm.compilation.counter": SimpleNamespace(
                compilation_counter=SimpleNamespace(num_aot_artifacts_loaded=0)
            ),
            "vllm.compilation.wrapper": SimpleNamespace(
                TorchCompileWithNoGuardsWrapper=Wrapper, reset_compile_wrapper=self.reset
            ),
        }
        stack.enter_context(patch.dict(sys.modules, modules))
        self.envs = modules["vllm.envs"]
        self.counter = modules["vllm.compilation.counter"].compilation_counter
        self.hook = NativeCompilerCacheHook(self.runner, lambda: {}, ())

    def reset_wrapper(self, sub):
        self.assertIs(sub._allow_aot_compile, False)
        self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "1")
        # Simulate wrapper reinitialization enabling the stale disk path again.
        sub._allow_aot_compile = True
        self.config.cache_dir = self.config.local_cache_dir = ""
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        self.counter.num_aot_artifacts_loaded = 0

    def invalidate(self, model):
        self.runner.get_model.return_value = model
        return self.hook.invalidate_regions(["language_model"], ["forward"])

    def test_rechecks_after_both_resets_before_dummy(self):
        root = Wrapper()
        self.runner.get_model.return_value = root
        order = []
        self.reset.side_effect = lambda sub: order.append("wrapper")
        self.torch._dynamo.reset.side_effect = lambda: order.append("dynamo")
        self.runner._dummy_run.side_effect = lambda _: order.append("dummy")
        self.hook.invalidate_regions(["same"], ["forward"], after_reset=lambda: order.append("scan"))
        self.assertEqual(order, ["wrapper", "dynamo", "scan", "dummy"])
        self.hook.restore()

    def test_verify_and_clean_cache_namespaces(self):
        root = Wrapper()
        self.runner.get_model.return_value = root
        paths = []
        for clean in (False, True, False):
            self.hook.invalidate_regions(["same"], ["forward"], clean=clean)
            paths.append((self.config.cache_dir, os.environ["ASCEND_CACHE_PATH"]))
            self.hook.restore()
        self.assertEqual(paths[0], paths[2])
        self.assertEqual(len(set(paths)), 2)
        self.assertEqual(len({p[1] for p in paths}), 2)

    def test_qwen_nested_wrappers_cannot_reload_unchanged_disk_source(self):
        outer = SimpleNamespace(language_model=SimpleNamespace(model=Wrapper()), visual=Wrapper())
        decoder = outer.language_model.model
        outer.modules = lambda: iter((outer, outer.language_model, decoder, outer.visual, decoder))

        def warmup(_):
            self.assertEqual(os.environ["VLLM_CACHE_ROOT"], self.config.cache_dir)
            self.assertTrue(self.config.cache_dir.startswith("/prior/"))
            for sub in (decoder, outer.visual):
                self.assertIs(sub._allow_aot_compile, False)
                self.assertFalse(sub.was_aot_compile_fn_loaded_from_disk)
                self.assertIsNone(sub.aot_compiled_fn)
                sub._compiled_callable = "stale" if sub._allow_aot_compile else "patched"

        self.runner._dummy_run.side_effect = warmup
        proof = self.invalidate(outer)
        self.assertEqual(self.reset.call_args_list, [call(decoder), call(outer.visual)])
        self.assertEqual(proof["wrappers_reset_count"], 2)
        self.assertEqual(proof["aot_compile_disabled_count"], 2)
        self.assertEqual(self.hook.last_invalidation, proof)
        self.assertEqual(decoder._compiled_callable, "patched")
        worker = SimpleNamespace(
            hook=self.hook,
            slots={},
            dispatch=[],
            snapshot=Mock(return_value={}),
            bank=SimpleNamespace(captured_digest="hash", version="active"),
        )
        evidence = json.loads(json.dumps(to_wire(VllmWorker.evidence_snapshot(worker))))
        self.assertEqual(evidence[2]["compiler_invalidation"], proof)
        self.assertFalse(hasattr(outer, "_allow_aot_compile"))
        self.hook.restore()
        for sub in (decoder, outer.visual):
            self.assertTrue(sub._allow_aot_compile)
            self.assertTrue(sub.was_aot_compile_fn_loaded_from_disk)
            self.assertEqual(sub.aot_compiled_fn, "old")
            self.assertFalse(hasattr(sub, "_compiled_callable"))
        self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", os.environ)
        self.assertEqual(os.environ["VLLM_CACHE_ROOT"], "/prior")

    def test_root_wrapper_included_even_if_walker_omits_it(self):
        root, child = Wrapper(), Wrapper()
        root.modules = lambda: iter((child, child))
        del child._allow_aot_compile
        proof = self.invalidate(root)
        self.assertEqual(self.reset.call_args_list, [call(root), call(child)])
        self.assertEqual(proof["wrappers_reset_count"], 2)
        self.assertIs(root._allow_aot_compile, False)
        self.assertIs(child._allow_aot_compile, False)
        self.hook.restore()
        self.assertFalse(hasattr(child, "_allow_aot_compile"))

    def test_nonwrapper_root_with_aot_flag_is_also_disabled(self):
        child = Wrapper()
        root = SimpleNamespace(_allow_aot_compile=True, modules=lambda: [child])
        proof = self.invalidate(root)
        self.reset.assert_called_once_with(child)
        self.assertEqual(proof["wrappers_reset_count"], 1)
        self.assertEqual(proof["aot_compile_disabled_count"], 2)
        self.assertIs(root._allow_aot_compile, False)
        self.hook.restore()
        self.assertTrue(root._allow_aot_compile)

    def test_disk_reload_fails_closed_and_restores_prior_cache_policy(self):
        root = Wrapper()
        os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "0"
        self.runner._dummy_run.side_effect = lambda _: setattr(
            root, "was_aot_compile_fn_loaded_from_disk", True
        )
        with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
            self.invalidate(root)
        self.assertEqual(self.hook.epoch, 0)
        self.assertIsNone(self.hook.last_invalidation)
        self.assertTrue(root._allow_aot_compile)
        self.assertEqual(root.aot_compiled_fn, "old")
        self.assertEqual(self.config.cache_dir, "/prior")
        self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "0")
        self.assertEqual(os.environ["VLLM_CACHE_ROOT"], "/prior")

    def test_partial_reset_failure_restores_every_wrapper(self):
        root, child = Wrapper(), Wrapper()
        root.modules = lambda: iter((root, child))
        self.reset.side_effect = [None, RuntimeError("reset failed")]
        with self.assertRaisesRegex(RuntimeError, "reset failed"):
            self.invalidate(root)
        self.assertTrue(root._allow_aot_compile and child._allow_aot_compile)
        self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", os.environ)
        self.runner._dummy_run.assert_not_called()
        self.assertIsNone(self.hook.last_invalidation)

    def test_no_wrapper_never_warms_up_or_changes_environment(self):
        with self.assertRaises(CompilerInvalidationError):
            self.invalidate(SimpleNamespace(modules=lambda: []))
        self.reset.assert_not_called()
        self.runner._dummy_run.assert_not_called()
        self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", os.environ)

    def test_counter_baseline_and_cached_env_restored_across_commit_and_rollback(self):
        self.envs.VLLM_USE_AOT_COMPILE = True
        self.envs.VLLM_CACHE_ROOT = "/cached"
        os.environ["VLLM_USE_AOT_COMPILE"] = "1"
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/inductor"
        self.config.local_cache_dir = "/local"
        saved_env = dict(os.environ)
        saved_cached = vars(self.envs).copy()
        root, child = Wrapper(), Wrapper()
        root.modules = lambda: [child]
        child.compiled = True
        child._aot_cache_dir = "/old/aot"
        child._aot_compilation_path = "/old/aot/code"
        self.counter.num_aot_artifacts_loaded = 11

        def reset(sub):
            self.reset_wrapper(sub)
            sub.compiled = False
            if sub is root:
                self.counter.num_aot_artifacts_loaded = 4

        self.reset.side_effect = reset

        def warmup(_):
            self.assertEqual(self.hook.aot_loaded_before, 0)
            for key, flag in (
                ("VLLM_USE_AOT_COMPILE", False),
                ("VLLM_USE_MEGA_AOT_ARTIFACT", False),
                ("VLLM_DISABLE_COMPILE_CACHE", True),
            ):
                self.assertIs(vars(self.envs)[key], flag)
                self.assertEqual(os.environ[key], str(int(flag)))
            self.assertEqual(self.envs.VLLM_CACHE_ROOT, self.config.cache_dir)
            self.assertEqual(self.envs.TORCHINDUCTOR_CACHE_DIR, os.environ["TORCHINDUCTOR_CACHE_DIR"])
            self.assertTrue(self.config.local_cache_dir.startswith(self.config.cache_dir + "/"))
            self.assertIsNone(child._aot_compilation_path)
            self.assertIsNone(child._aot_cache_dir)
            self.assertFalse(child.compiled)
            child._compiled_callable = object()

        self.runner._dummy_run.side_effect = warmup
        self.hook.observe = lambda: {"regions": {"a": "new"}}
        proof = self.invalidate(root)
        ok, witness = self.hook.verify_recompiled({"a": "old"})
        self.assertTrue(ok)
        self.assertEqual(
            (
                witness.aot_artifacts_loaded_delta,
                witness.wrappers_reset_count,
                witness.aot_compile_disabled_count,
            ),
            (0, 2, 2),
        )
        self.assertEqual(proof["aot_artifacts_loaded_delta"], 0)
        self.hook.commit("v1")
        live = vars(child).copy()
        self.invalidate(root)
        self.hook.restore()  # Aborted rollback keeps the candidate's exact callable.
        self.assertEqual(vars(child), live)
        self.assertEqual(vars(self.envs), saved_cached)
        self.assertEqual(dict(os.environ), saved_env)
        rollback_proof = self.invalidate(root)
        verified = vars(child).copy()
        self.hook.commit("Base", rollback_of="v1")
        self.assertEqual(vars(child), {**verified, "_allow_aot_compile": True})
        self.assertEqual(dict(os.environ), saved_env)
        self.assertEqual(vars(self.envs), saved_cached)
        self.assertEqual(vars(self.config), dict(mode=3, cache_dir="/prior", local_cache_dir="/local"))
        self.assertEqual(self.hook.last_invalidation, rollback_proof)

    def test_materialize_keeps_policy_through_canary(self):
        for commit in (True, False):
            root = Wrapper()
            self.runner.get_model.return_value = root
            self.hook.observe = lambda: {"regions": {"op": root.aot_compiled_fn or "new"}}
            worker = SimpleNamespace(
                hook=self.hook,
                plan=SimpleNamespace(
                    requires_compiler_invalidation=True, affected_symbols=("op",), rollback=False
                ),
                intent=SimpleNamespace(modules=[]),
                target="v",
                buckets=(),
                runtime_before=None,
            )
            VllmWorker.materialize_graph(worker)
            self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "1")
            self.assertEqual(os.environ["VLLM_USE_AOT_COMPILE"], "0")
            self.assertEqual(self.config.cache_dir, self.hook.last_invalidation["cache_dir"])
            self.assertNotEqual(self.config.cache_dir, "/prior")
            if not commit:
                self.hook.restore()
            VllmWorker.finish(worker, commit)
            self.assertIsNone(self.hook._policy_undo)
            self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", os.environ)
            self.assertEqual(self.config.cache_dir, "/prior")

    def test_mode3_rollback_finish_preserves_canary_verified_wrapper(self):
        wrapper = Wrapper()
        wrapper._compiled_callable = lambda: "boot"
        compiled = iter((lambda: "candidate", lambda: "recompiled Base"))
        self.runner._dummy_run.side_effect = lambda _: setattr(
            wrapper, "_compiled_callable", next(compiled)
        )
        self.invalidate(wrapper)
        self.hook.commit("v1")
        self.invalidate(wrapper)
        verified = wrapper._compiled_callable
        self.assertEqual(verified(), "recompiled Base")
        worker = SimpleNamespace(
            hook=self.hook,
            recompiled=True,
            target="Base",
            intent=SimpleNamespace(base_version="v1"),
            plan=SimpleNamespace(rollback=True),
            runtime_before=None,
            stats=SimpleNamespace(bound=[], instances=[]),
        )
        VllmWorker.finish(worker, commit=True)
        self.assertIs(wrapper._compiled_callable, verified)
        self.assertIsNone(wrapper.aot_compiled_fn)
        self.assertIs(wrapper._allow_aot_compile, True)
        self.assertFalse(wrapper.was_aot_compile_fn_loaded_from_disk)
        self.assertFalse(self.hook.has_snapshot("v1"))
        self.assertEqual(self.config.cache_dir, "/prior")
        self.assertFalse(hasattr(self.config, "local_cache_dir"))

    def test_multistep_aot_cleanliness(self):
        child, absent = Wrapper(), Wrapper()
        child._allow_aot_compile = False
        del absent._allow_aot_compile
        root = SimpleNamespace(_allow_aot_compile=True, modules=lambda: [child, absent])
        worker = object.__new__(VllmWorker)
        worker.hook, worker.model = self.hook, root
        worker.runner = SimpleNamespace(sampler=None)
        worker.native_sampler = worker.bank = worker._active_tx_id = worker.verify_stack = None
        worker.stats = SimpleNamespace(bound=[], instances=[])
        worker.banks = SimpleNamespace(staged_banks={})
        worker.logical = SimpleNamespace(version="Base")
        worker.slots = {}
        ext = HybridRsiVllmExtension()
        ext._hybridrsi = worker
        for version, rollback in (("v1", None), ("v2", None), ("v1", "v2"), ("Base", "v1")):
            worker._hook_baseline = worker._hook_state()
            self.invalidate(root)
            with self.assertRaisesRegex(RecoveryRequired, "compiler policy"):
                worker.assert_post_tx_clean()
            self.assertFalse(ext.check_cleanliness()["compiler_policy_restored"])
            verified = child._compiled_callable = object()
            self.hook.commit(version, rollback_of=rollback)
            worker.logical.version = version
            self.assertIsNone(self.hook._policy_undo)
            self.assertIs(child._compiled_callable, verified)
            self.assertTrue(all(m.aot_compiled_fn is None for m in (root, child, absent)))
            if version != "Base":
                self.assertTrue(all(m._allow_aot_compile is False for m in (root, child, absent)))
                with patch.object(root, "_allow_aot_compile", True), self.assertRaises(RecoveryRequired):
                    worker.assert_post_tx_clean()
            self.assertTrue(ext.check_cleanliness()["clean"])
        self.assertIs(root._allow_aot_compile, True)
        self.assertIs(child._allow_aot_compile, False)
        self.assertNotIn("_allow_aot_compile", vars(absent))
        for module, drift in ((root, False), (child, True), (absent, False)):
            with patch.object(module, "_allow_aot_compile", drift, create=True):
                with self.assertRaisesRegex(RecoveryRequired, "_allow_aot_compile"):
                    worker.assert_post_tx_clean()
                flags = ext.check_cleanliness()
                self.assertFalse(flags["clean"] or flags["compiler_aot_restored"])

    def test_noncompiled_parent_keeps_aot_disabled(self):
        root = Wrapper()
        self.invalidate(root)
        self.hook.commit("compiled")
        self.invalidate(root)
        self.hook.commit("policy", rollback_of="compiled")
        self.assertIs(root._allow_aot_compile, False)
        worker = SimpleNamespace(
            hook=self.hook,
            recompiled=False,
            target="Base",
            plan=SimpleNamespace(rollback=True),
            runtime_before=None,
        )
        VllmWorker.finish(worker, commit=True)
        self.assertIs(root._allow_aot_compile, True)
        self.assertIsNone(root.aot_compiled_fn)

    def test_dummy_rejects_surviving_callable_or_counter_delta(self):
        for kind in ("fn", "counter"):
            root = Wrapper()

            def warmup(_):
                if kind == "fn":
                    root.aot_compiled_fn = object()
                else:
                    self.counter.num_aot_artifacts_loaded += 1

            self.runner._dummy_run.side_effect = warmup
            with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
                self.invalidate(root)
            self.assertEqual(root.aot_compiled_fn, "old")
            self.assertFalse(vars(self.envs))
            self.assertFalse(hasattr(self.config, "local_cache_dir"))

    def test_capture_rechecks_callable_and_counter_before_activation(self):
        for kind in ("fn", "counter"):
            root = Wrapper()
            self.runner.get_model.return_value = root
            self.hook.observe = lambda: {"regions": {"op": root.aot_compiled_fn or "new"}}

            def capture(*args):
                if kind == "fn":
                    root.aot_compiled_fn = object()
                else:
                    self.counter.num_aot_artifacts_loaded += 1

            worker = SimpleNamespace(
                binder=Mock(),
                _active_tx_id="tx",
                runtime_before=None,
                hook=self.hook,
                plan=SimpleNamespace(requires_compiler_invalidation=True, affected_symbols=("op",)),
                intent=SimpleNamespace(modules=[]),
                target="v",
                buckets=(1,),
                banks=Mock(),
                bank=Mock(),
                next_slots={},
                _capture=capture,
            )
            with self.assertRaisesRegex(CompiledOpBypassError, "AOT_TIER2_STALE_RELOAD"):
                VllmWorker.build(worker)
            if kind == "counter":
                ok, witness = self.hook.verify_recompiled({"op": "old"})
                self.assertFalse(ok)
                self.assertEqual(witness.aot_artifacts_loaded_delta, 1)
            self.hook.restore()
            self.assertEqual(root.aot_compiled_fn, "old")
            self.assertFalse(vars(self.envs))


class CaptureProfile(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        self.device = SimpleNamespace(
            graph=lambda graph: nullcontext(),
            synchronize=Mock(),
            mem_get_info=Mock(return_value=(2 << 30, 4 << 30)),
            empty_cache=Mock(),
        )
        self.acc = SimpleNamespace(empty_cache=Mock(), get_memory_info=Mock())
        self.torch = SimpleNamespace(npu=self.device, accelerator=self.acc)
        self.upstream = SimpleNamespace(freeze_gc_for_cudagraph_capture=Mock(side_effect=nullcontext))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.gc_utils = SimpleNamespace(freeze_gc_for_cudagraph_capture=Mock(side_effect=nullcontext))
        stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "vllm.v1.worker.gpu.model_runner": self.upstream,
                    "vllm.utils.gc_utils": self.gc_utils,
                },
            )
        )
        stack.enter_context(
            patch("vllm_ascend_hotswap.adapters.vllm_ascend._BOOT_HEAP_FROZEN_PID", os.getpid())
        )
        self.freeze_count = stack.enter_context(patch.object(gc, "get_freeze_count", return_value=984463))
        self.freeze = stack.enter_context(patch.object(gc, "freeze"))
        self.thaw = stack.enter_context(patch.object(gc, "unfreeze"))
        self.runner = SimpleNamespace(
            cudagraph_manager=SimpleNamespace(graphs={}), capture_model=self.capture
        )

    def capture(self):
        from vllm_ascend_hotswap.core.graph_bank import GraphBankKey

        with self.upstream.freeze_gc_for_cudagraph_capture():
            self.acc.empty_cache()
            self.acc.get_memory_info()
            for n in (16, 8, 4, 2, 1):
                graph = object()
                with self.device.graph(graph):
                    self.assertFalse(gc.isenabled())
                self.runner.cudagraph_manager.graphs[GraphBankKey("FULL", n)] = graph
            self.acc.get_memory_info()
            self.acc.empty_cache()

    def test_preserves_boot_freeze_across_repeated_captures(self):
        gc.enable()
        runner_helper = self.upstream.freeze_gc_for_cudagraph_capture
        utils_helper = self.gc_utils.freeze_gc_for_cudagraph_capture

        def stock():
            gc.unfreeze()
            return nullcontext()

        runner_helper.side_effect = utils_helper.side_effect = stock
        self.thaw.side_effect = lambda: setattr(self.freeze_count, "return_value", 375)
        events = []

        def capture():
            self.assertFalse(gc.isenabled())
            self.assertIs(self.upstream.freeze_gc_for_cudagraph_capture, nullcontext)
            self.assertIs(self.gc_utils.freeze_gc_for_cudagraph_capture, nullcontext)
            events.append("capture")
            with self.gc_utils.freeze_gc_for_cudagraph_capture():
                self.capture()

        self.runner.capture_model = capture
        self.device.empty_cache.side_effect = lambda: events.append("flush")
        with patch.object(gc, "collect", side_effect=lambda: events.append(("collect", gc.isenabled()))):
            for _ in range(3):
                self.runner.cudagraph_manager.graphs.clear()
                profile = _capture_model(self.runner, self.torch)
                self.assertEqual(profile["gc_unfreeze_ms"], 0)
                self.assertTrue(gc.isenabled())
                self.assertEqual(gc.get_freeze_count(), 984463)
                self.assertIs(self.upstream.freeze_gc_for_cudagraph_capture, runner_helper)
                self.assertIs(self.gc_utils.freeze_gc_for_cudagraph_capture, utils_helper)
        self.assertEqual(events, [("collect", True), "capture", ("collect", True), "flush"] * 3)
        self.freeze.assert_not_called()
        self.thaw.assert_not_called()

    def test_tp_workers_freeze_once_despite_nonzero_inherited_freeze_count(self):
        self.freeze_count.return_value = 375
        parent = os.getpid()
        with patch.object(gc, "collect") as collect, patch.object(os, "getpid") as pid:
            for rank in (1, 2):
                pid.return_value = parent + rank
                for _ in range(3):
                    with preserve_boot_freeze_gc(self.device, coalesce_gc=True):
                        self.assertFalse(gc.isenabled())
                self.assertEqual(self.freeze.call_count, rank)
                self.assertEqual(collect.call_count, rank)
        self.thaw.assert_not_called()

    @patch("vllm_ascend_hotswap.adapters.vllm_ascend._BOOT_HEAP_FROZEN_PID", None)
    def test_missing_boot_freeze_initialized_once_and_failure_restores_hooks(self):
        self.freeze_count.return_value = 0
        self.freeze.side_effect = lambda: setattr(self.freeze_count, "return_value", 984463)
        gc.disable()
        original = [vars(m).copy() for m in (self.gc_utils, self.upstream)]
        with patch.object(gc, "collect") as collect:
            with preserve_boot_freeze_gc(self.device):
                self.assertFalse(gc.isenabled())
                self.assertEqual(gc.get_freeze_count(), 984463)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with preserve_boot_freeze_gc(self.device):
                    raise RuntimeError("interrupted")
        self.assertFalse(gc.isenabled())
        self.assertEqual(collect.call_args_list, [call()] * 5)
        self.assertEqual(original, [vars(m) for m in (self.gc_utils, self.upstream)])
        self.freeze.assert_called_once_with()
        self.thaw.assert_not_called()

    def test_coalesced_gc_collects_only_at_release(self):
        from vllm_ascend_hotswap.core.graph_bank import GraphBankPool

        pool = GraphBankPool("Base", device=self.device)
        pool.begin("tx", "v1")
        with patch.object(gc, "collect") as collect:
            _capture_model(self.runner, self.torch, coalesce_capture_gc=True)
            collect.assert_not_called()
            self.device.empty_cache.assert_called_once_with()
            pool.validate("tx", self.runner.cudagraph_manager.graphs, object())
            pool.abort("tx")
            collect.assert_called_once_with()
        self.freeze.assert_not_called()
        self.thaw.assert_not_called()

    def test_disjoint_profile_and_controlled_flushes(self):
        for preserve, coalesce, suppress, expected, post in (
            (False, False, False, 2, 0),
            (True, False, False, 1, 1),
            (True, True, False, 0, 1),
            (True, True, True, 0, 0),
        ):
            self.runner.cudagraph_manager.graphs.clear()
            self.acc.empty_cache.reset_mock()
            self.device.empty_cache.reset_mock()
            with patch.object(gc, "collect") as collect:
                profile = _capture_model(
                    self.runner,
                    self.torch,
                    preserve_boot_freeze=preserve,
                    coalesce_capture_gc=coalesce,
                    suppress_post_capture_empty_cache=suppress,
                )
            if coalesce:
                collect.assert_not_called()
            self.thaw.assert_not_called()
            self.assertEqual(self.device.empty_cache.call_count, post)
            self.assertEqual(self.acc.empty_cache.call_count, expected)
            keys = (
                "gc_before_ms",
                "empty_cache_before_ms",
                "acl_capture_ms",
                "empty_cache_after_ms",
                "gc_unfreeze_ms",
                "gc_after_ms",
                "sync_ms",
                "other_ms",
            )
            self.assertTrue(all(profile[k] >= 0 for k in keys))
            self.assertAlmostEqual(sum(profile[k] for k in keys), profile["total_capture_ms"])
            self.assertEqual(set(profile["per_bucket_ms"]), {"1", "2", "4", "8", "16"})
            self.assertEqual(profile["per_bucket_ms"], profile["acl_capture_per_bucket_ms"])
            self.assertAlmostEqual(sum(profile["per_bucket_ms"].values()), profile["acl_capture_ms"])
        self.upstream.freeze_gc_for_cudagraph_capture.assert_called_once()

    def test_low_headroom_and_gc_state_restored_even_on_failure(self):
        self.device.mem_get_info.return_value = (256 << 20, 4 << 30)
        for enabled in (True, False):
            (gc.enable if enabled else gc.disable)()
            with _coalesced_capture_gc(True, self.device):
                self.assertFalse(gc.isenabled())
            self.assertEqual(gc.isenabled(), enabled)
            original = [vars(owner).copy() for owner in (self.device, self.acc, self.upstream)]

            def fail():
                with self.device.graph(object()):
                    self.assertFalse(gc.isenabled())
                    raise RuntimeError("capture interrupted")

            self.runner.capture_model = fail
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                _capture_model(self.runner, self.torch, coalesce_capture_gc=True)
            self.assertEqual(gc.isenabled(), enabled)
            self.assertEqual(original, [vars(owner) for owner in (self.device, self.acc, self.upstream)])
        self.assertEqual(self.device.empty_cache.call_count, 4)
