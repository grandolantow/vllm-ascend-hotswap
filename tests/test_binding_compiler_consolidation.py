"""Offline checks for the shared live/shadow binding and compiler boundaries."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

from vllm_ascend_hotswap.adapters import compiler, compiler_bank, quirks, shadow_worker
from vllm_ascend_hotswap.adapters import vllm_ascend as va
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.adapters.patching import stage_bindings
from vllm_ascend_hotswap.adapters.targets import python_slots
from vllm_ascend_hotswap.core import ConsistencyError, ModulePatch, binding, references
from vllm_ascend_hotswap.core.binding import HotBinder, StagedBindings

ROOT = Path(__file__).resolve().parents[1]


def isolated(script):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            "import sys\nsys.path.insert(0,sys.argv[1])\n" + script,
            str(ROOT),
        ],
        check=True,
    )


class BindingTests(unittest.TestCase):
    def test_live_and_shadow_digest_and_lanes(self):
        source = "class Op:\n    def forward_oot(self, x): return x + 1\n"
        module = ModuleType("shared_binding_fixture")
        exec(source, vars(module))
        edit = ModulePatch(module.__name__, "op.py", source, source.replace("+ 1", "+ 2"))
        symbol = module.__name__ + ".Op.forward_oot"

        def model():
            op = module.Op()
            op._forward_method = op.forward_oot
            return NS(op=op, modules=lambda: (op,), named_modules=lambda: [("model.norm", op)])

        main, draft = model(), model()
        worker = object.__new__(va.VllmWorker)
        worker.runner = NS(speculator=NS(model=draft))
        worker.model, worker.raw_worker = main, None
        worker.plan = NS(
            affected_symbols=(symbol,),
            executable_targets=(symbol,),
            requires_compiler_invalidation=True,
            recapture_decode_graph=True,
            rollback=False,
        )
        worker.intent = NS(modules=(edit,), slots={})
        worker.manifest = {"kind": "apply"}
        worker.hook = object.__new__(compiler.NativeCompilerCacheHook)
        worker.clean, worker.native_meta, worker.slots = False, (), {}
        worker.binder, worker._active_tx_id, worker.strategy = HotBinder(), "live", "recapture"
        spec = dict(
            intent=dict(modules=[vars(edit)], native_artifacts=[]),
            identity=dict(clean_flag=False),
            targets=[symbol],
        )
        hits = []

        def exercise():
            self.assertEqual(main.op._forward_method(2), 4)
            self.assertEqual(draft.op._forward_method(3), 5)
            self.assertEqual(hits, [0, 16])
            hits.clear()

        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(va, "compiled_touch", return_value=hits.append),
        ):
            stage_bindings(worker)
            worker._activate_bindings()
            try:
                self.assertEqual(worker._draft_slots([symbol]), {16: "draft:" + symbol})
                with HookStack() as stack:
                    worker.patch_target(stack, (1,))
                    exercise()
            finally:
                worker.binder.finish("live", False)
            self.assertEqual(main.op._forward_method(2), 3)
            with HookStack() as stack:
                shadow_digest = shadow_worker.bind_candidate(spec, main, stack, draft=draft)
                self.assertEqual(shadow_digest, worker.binding_digest)
                exercise()
            self.assertEqual(draft.op._forward_method(3), 4)
        self.assertEqual(python_slots(["native", symbol], {"native"}), {1: symbol})
        tree = ast.parse(Path(shadow_worker.__file__).read_text())
        self.assertFalse(any(isinstance(n, ast.ClassDef) and n.name == "Capture" for n in ast.walk(tree)))

    def test_native_append_is_atomic_and_reversible(self):
        class Op:
            def forward_oot(self):
                return "base"

        op = Op()
        op._forward_method = op.forward_oot
        original = op._forward_method
        binder = HotBinder()
        binder.prepare("a", [])
        item = StagedBindings(
            [(Op, "forward_oot", lambda self: "native")], [(op, "forward_oot")], None, "", ""
        )
        with self.assertRaises(ConsistencyError):
            binder.append_staged("b", [item])
        with self.assertRaisesRegex(ConsistencyError, "conflicting native"):
            binder.append_staged("a", [item, item])
        self.assertEqual(binder.binding_locations(), ())
        binder.append_staged("a", [item])
        binder.activate("a")
        self.assertEqual(op._forward_method(), "native")
        with self.assertRaises(ConsistencyError):
            binder.append_staged("a", [item])
        binder.finish("a", False)
        self.assertIs(op._forward_method, original)
        self.assertIsNone(binder.active_tx_id)
        binder.prepare("b", [])
        binder.append_staged("b", [item])
        binder.activate("b")
        binder.finish("b", True, "v1")
        del item
        binder.prepare("undo", [binder.inverse("v1")])
        binder.activate("undo")
        binder.finish("undo", True)
        self.assertIs(op._forward_method, original)

    def test_scan_is_direct_and_deferred_reset_checks_counts(self):
        self.assertIs(binding.scan_references, references.scan_references)
        self.assertIs(binding.EscapedReferenceError, references.EscapedReferenceError)
        module = ModuleType("deferred_fixture")
        exec("def f(): return 1", vars(module))
        retained = [module.f]
        checks = []
        binding.scan_references(module, "f", deferred_checks=checks)
        checks[0](inventory_only=True)
        with self.assertRaises(binding.EscapedReferenceError) as error:
            checks[0]()
        self.assertFalse(error.exception.server_untouched)
        retained.clear()
        checks[0]()
        module.f = lambda: 2
        with self.assertRaisesRegex(binding.EscapedReferenceError, "binding changed"):
            checks[0](inventory_only=True)

    def test_frozen_owner_in_fresh_process(self):
        isolated("""
import gc, types
from vllm_ascend_hotswap.core.references import scan_references, EscapedReferenceError
m = types.ModuleType("frozen_fixture")
exec("def f(): return 1", vars(m))
owner = [m.f]
gc.freeze()
try:
    try:
        scan_references(m, "f")
    except EscapedReferenceError as error:
        assert error.needs_cold_restart and error.server_untouched
        assert "refcount=4, expected=3" in str(error), str(error)
    else:
        raise AssertionError("frozen owner accepted")
    owner.clear()
    assert scan_references(m, "f") == ([], [])
finally:
    gc.unfreeze()
""")


class CompilerBoundaryTests(unittest.TestCase):
    def test_reset_and_snapshot_views(self):
        class Wrapper:
            pass

        class Model:
            _allow_aot_compile = True

            def __init__(self, *nodes):
                self.nodes = nodes

            def modules(self):
                return (self, *self.nodes)

        child = NS(_allow_aot_compile=True)
        shared, second = Wrapper(), Wrapper()
        main, draft = Model(shared, child), Model(shared, second)
        runner = NS(get_model=lambda: main, speculator=NS(model=draft))
        with patch.dict(
            sys.modules, {"vllm.compilation.wrapper": NS(TorchCompileWithNoGuardsWrapper=Wrapper)}
        ):
            self.assertEqual(
                quirks.reset_targets(main, draft), ([shared, second], [shared, second, main])
            )
            self.assertEqual(compiler_bank.wrappers(runner), (main, shared, child, draft, second))
        self.assertIs(compiler_bank.FIELDS, quirks.WRAPPER_STATE_FIELDS)
        self.assertEqual(len(compiler_bank.FIELDS), 10)
        self.assertIs(compiler_bank._MISSING, compiler._MISSING)
        self.assertTrue(all(v is compiler._MISSING for v in compiler_bank.state([shared])[0].values()))

    def test_lazy_imports(self):
        for name in (
            "vllm_ascend_hotswap",
            "vllm_ascend_hotswap.adapters.quirks",
            "vllm_ascend_hotswap.adapters.vllm_ascend",
        ):
            with self.subTest(name=name):
                isolated(f"""
import {name}
forbidden = {{"torch","torch_npu","vllm","vllm_ascend","triton"}}
loaded = forbidden & {{name.split(".")[0] for name in sys.modules}}
assert not loaded, loaded
""")

    def test_core_stdlib(self):
        for path in (ROOT / "vllm_ascend_hotswap/core").glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    modules = [m.name for m in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    self.assertIn(module.split(".")[0], sys.stdlib_module_names, (path, node.lineno))
