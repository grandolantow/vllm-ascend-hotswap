"""Device-free checks for Wave 0 Round 3 compiler and verification failures."""

import ast
from collections import Counter
from functools import lru_cache, partial
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

from tools.v2_950dt_verify import dso_budget, shadow_factory
from vllm_ascend_hotswap import ConsistencyError
from vllm_ascend_hotswap.adapters import compiler
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.adapters.shadow_compiler import fusion_edges
from vllm_ascend_hotswap.adapters.shadow_worker import needs_context
from vllm_ascend_hotswap.core.graph_bank import Bank


class CompilerLifetime(unittest.TestCase):
    def test_detach_only_new_dynamo_guards_after_last_bank_release(self):
        class CheckFunctionManager:
            __module__ = "torch._dynamo.guards"

            def invalidate(self, *, obj_str):
                raise AssertionError("detaching a guard must not invoke it")

        def register(manager):
            fin = weakref.finalize(CheckFunctionManager, partial(manager.invalidate, obj_str="model"))
            self.addCleanup(fin.detach)
            return fin

        dynamo = NS(utils=NS())
        boot = register(CheckFunctionManager())
        first = compiler.CompileResources([], dynamo, Counter())
        manager = CheckFunctionManager()
        reference = weakref.ref(manager)
        owned = register(manager)
        del manager
        foreign_cls = type("CheckFunctionManager", (CheckFunctionManager,), {"__module__": "other"})
        foreign = register(foreign_cls())
        unrelated = weakref.finalize(CheckFunctionManager, partial(lambda: None))
        self.addCleanup(unrelated.detach)
        first.finish([])
        bank = Bank("shared")
        first.attach(bank)
        first()
        self.assertTrue(owned.alive)
        second = compiler.CompileResources([], dynamo, Counter())
        active = register(CheckFunctionManager())
        second.finish([])
        bank.release_hooks.pop()()
        gc.collect()
        self.assertFalse(owned.alive)
        self.assertIsNone(reference())
        self.assertTrue(active.alive)
        second()
        self.assertFalse(active.alive)
        self.assertTrue(boot.alive and foreign.alive and unrelated.alive)

    def test_shape_env_method_caches_do_not_pin_fake_graphs(self):
        class ShapeEnv:
            @lru_cache(None)
            def get_axioms(self, enabled):
                return enabled

            @lru_cache(None)
            def another_cached_method(self):
                return True

        env = ShapeEnv()
        reference = weakref.ref(env)
        env.get_axioms(True)
        env.another_cached_method()
        del env
        self.assertIsNotNone(reference())
        with patch.dict(sys.modules, {"torch.fx.experimental.symbolic_shapes": NS(ShapeEnv=ShapeEnv)}):
            compiler._prune_transient_compiler_caches()
        self.assertIsNone(reference())

    def test_unsaved_aot_uses_real_code_from_each_supported_source(self):
        def first(x):
            return x + 1

        def second(x):
            return x + 2

        for make in (
            lambda f: NS(fn=f),
            lambda f: NS(_artifacts=NS(runtime_env=NS(bytecode=f.__code__))),
            lambda f: NS(_artifacts=NS(original_code=f.__code__)),
            lambda f: f,
        ):
            with self.subTest(source=make), patch.object(Path, "open", side_effect=FileNotFoundError):
                module = NS(
                    aot_compiled_fn=make(first),
                    _aot_compilation_path="missing",
                    was_aot_compile_fn_loaded_from_disk=False,
                )
                before = compiler._boot_region(module, 0)
                self.assertEqual(before["domain"], "boot_aot")
                module.aot_compiled_fn = make(second)
                self.assertNotEqual(compiler._boot_region(module, 0), before)
                module.was_aot_compile_fn_loaded_from_disk = True
                with self.assertRaisesRegex(ConsistencyError, "unreadable boot AOT"):
                    compiler._boot_region(module, 0)

    def test_generic_callable_and_artifact_read_failures_are_not_proof(self):
        class Generic:
            def __call__(self):
                return 1

        module = NS(
            aot_compiled_fn=Generic(), _compiled_bytecode=b"other", _aot_compilation_path="missing"
        )
        for error in (FileNotFoundError, IsADirectoryError, PermissionError, OSError):
            with patch.object(Path, "open", side_effect=error), self.assertRaises(ConsistencyError):
                compiler._boot_region(module, 0)
            if error is FileNotFoundError:
                module.aot_compiled_fn = lambda: 1
        with (
            tempfile.NamedTemporaryFile() as artifact,
            patch("hashlib.file_digest", side_effect=FileNotFoundError),
        ):
            module._aot_compilation_path = artifact.name
            with self.assertRaises(ConsistencyError):
                compiler._boot_region(module, 0)


class FusionFlow(unittest.TestCase):
    def test_fused_early_return_and_unfused_transform(self):
        source = """def forward_oot(self, x, residual):
    if residual is not None:
        x, _, residual = npu_add_rms_norm_bias(x, residual)
        return x, residual
    x = npu_rms_norm(x)
    return quantize(x)
"""
        expected = fusion_edges(ast.parse(source))
        self.assertEqual(expected[0][2], ("input", "input"))
        self.assertEqual(expected[1][2], ("input",))
        self.assertEqual(expected[2][2], ("npu_rms_norm",))
        changed = source.replace(
            "npu_rms_norm(x)", "npu_rms_norm(x * 2 / 2 if self.hidden_size > 256 else x)"
        )
        self.assertEqual(fusion_edges(ast.parse(changed)), expected)
        self.assertNotEqual(
            fusion_edges(ast.parse(source.replace("quantize(x)", "quantize(x * 2)"))), expected
        )

    def test_terminating_paths_and_nested_scopes_are_isolated(self):
        for branch in (
            "if flag:\n    x = rms_norm(x)\n    if test: return x\n    else: raise ValueError",
            "try:\n    x = rms_norm(x)\n    return x\nexcept ValueError:\n    pass",
            "for i in items:\n    x = rms_norm(x)\n    continue",
            "while flag:\n    x = rms_norm(x)\n    break",
            "if flag:\n    with ctx:\n        x = rms_norm(x)\n        return x",
            "match flag:\n    case True:\n        x = rms_norm(x)\n        return x",
            "def inner():\n    x = rms_norm(x)\n    return x",
        ):
            with self.subTest(branch=branch):
                src = "def outer(x):\n    " + branch.replace("\n", "\n    ") + "\n    return quantize(x)"
                edges = fusion_edges(ast.parse(src))
                self.assertIn(("outer", "quantize", ("input",)), edges)
                self.assertEqual(sum(name == "rms_norm" for _, name, _ in edges), 1)

    def test_fallthrough_branch_retains_producer_and_dead_code_is_skipped(self):
        src = "def f(x):\n    if flag: x = rms_norm(x)\n    return quantize(x)\n    rotary(x)"
        edges = fusion_edges(ast.parse(src))
        self.assertEqual(len(edges), 2)
        self.assertNotEqual(edges[-1][2], ("input",))


class ShadowAndBudget(unittest.TestCase):
    def test_cpu_guard_direct_nested_and_device_mode(self):
        device = Mock(side_effect=AssertionError("unexpected NPU initialization"))
        platform = NS(current_device=device)
        modules = {
            "vllm.platforms": NS(current_platform=platform),
            "torch": NS(device=lambda s: s),
            "vllm.distributed": NS(parallel_state=NS()),
            "vllm_ascend.distributed.parallel_state": NS(),
        }
        spec = dict(parallel=dict(tp=1, dp=1, ep=False, rank=0, dp_rank=0, tp_rank=0, ep_rank=0))

        def build(*args):
            return platform.current_device()

        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=""),
            patch.object(shadow_factory, "_build", build),
        ):
            self.assertEqual(shadow_factory.build(spec, None), "cpu")
            self.assertIs(platform.current_device, device)
            with HookStack() as stack:
                shadow_factory.install_parallel(spec, stack)
                self.assertEqual(shadow_factory.build(spec, None), "cpu")
                self.assertEqual(platform.current_device(), "cpu")
            self.assertIs(platform.current_device, device)
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "5"
            with HookStack() as stack:
                shadow_factory.install_parallel(spec, stack)
                self.assertIs(platform.current_device, device)
        device.assert_not_called()

    def test_context_retry_is_specific_to_device_errors(self):
        for msg in (
            "aclInit 107001 [Error]: Invalid device ID",
            "aclInit: Invalid device ID",
            "ACL_ERROR_RT_CONTEXT_NULL",
        ):
            self.assertTrue(needs_context(RuntimeError(msg)))
            self.assertFalse(needs_context(ValueError(msg)))
        for msg in (
            "CPU shadow opened device",
            "CPU shadow opened device: aclInit 107001",
            "Invalid device ID",
            "aclInit success",
            "aclInit" + "." * 81 + "107001",
        ):
            self.assertFalse(needs_context(RuntimeError(msg)))

    def budget(self, drift=None, wrong_loader=None):
        fd = 7
        verifier = Mock(pinned=[])

        def verify(ref):
            nonlocal fd
            if len(verifier.pinned) == 16:
                if drift == 16:
                    fd += 1
                raise ConsistencyError("NATIVE_DSO_BUDGET_EXCEEDED")
            return NS(note="test")

        def load(meta):
            nonlocal fd
            i = len(verifier.pinned)
            if i == 0:
                fd += 11
            if drift == i:
                fd += 1
            verifier.pinned.append(meta)
            return NS(
                __file__="bad" if i == wrong_loader else f"/proc/self/fd/{i}", abi_info=lambda: "abi"
            )

        verifier.verify_static.side_effect = verify
        verifier.load.side_effect = load
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, torch=NS()),
            patch.object(dso_budget, "NativeArtifactVerifier", return_value=verifier),
            patch.object(dso_budget, "os", NS(listdir=lambda _: range(fd))),
        ):
            root = Path(root)
            image = root / "op.so"
            image.write_bytes(b"test")
            ref = dict(name="op", path=str(image), sha256="sha", abi_tag="abi", target_symbol="op")
            (root / "manifest.json").write_text(json.dumps([ref]))
            return dso_budget.test_dso_budget_16(root)

    def test_only_first_dso_may_open_process_global_fds(self):
        result = self.budget()
        self.assertEqual(len(result["loaded"]), 16)
        self.assertEqual(
            (result["initial_fd_count"], result["steady_fd_count"], result["fd_count"]), (7, 18, 18)
        )
        for i in (1, 15, 16):
            with self.subTest(drift=i), self.assertRaises(RuntimeError):
                self.budget(drift=i)
        for i in (0, 15):
            with self.subTest(loader=i), self.assertRaises(RuntimeError):
                self.budget(wrong_loader=i)
