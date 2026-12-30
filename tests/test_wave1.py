"""Wave 1 adversarial cases. All engine calls are local and device-free."""

import gc
import sys
import subprocess
import unittest
import weakref
from dataclasses import replace
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import Mock, patch

if __package__:
    from . import test_v2 as fixtures
else:
    import test_v2 as fixtures
from vllm_ascend_hotswap.adapters import vllm_ascend as va
from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph, _boot_region
from vllm_ascend_hotswap.adapters.compiler_bank import CompilerSnapshotBank, executable
from vllm_ascend_hotswap.adapters.fingerprint import Semantic, comparable, region, cache_key
from vllm_ascend_hotswap.adapters.markers import KernelLaunch, validate_storage
from vllm_ascend_hotswap.adapters.numeric import with_steps
from vllm_ascend_hotswap.core.tiering import plan_patch
from vllm_ascend_hotswap.core.graph_bank import GraphBankPool, GraphBankKey, descriptor_key
from vllm_ascend_hotswap.core.types import (
    ModulePatch,
    ConsistencyError,
    Verdict,
    AdapterCapabilities,
    ProbeOutcome,
    digest,
    to_wire,
)
from vllm_ascend_hotswap.core.witness import bucket_proof, first_difference
from vllm_ascend_hotswap.core.cold_verify import tax_ok, top20_metrics, step_pair
from tools.v2_950dt_verify import metrics


class Transactions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        f = self.f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.tx, self.intent = f.tx, f.intent

    async def test_prewarm(self):
        result = await self.tx.prewarm(self.intent)
        self.assertEqual((result.version, result.epoch, result.verdict), ("Base", 0, Verdict.PREWARMED))
        self.assertFalse(to_wire(result)["is_verified"] or self.tx.pending)
        self.assertIn(result.staged_version, self.f.w.banks.inventory())

    async def test_repeat(self):
        first = await self.tx.prewarm(self.intent)
        second = await self.tx.prewarm(self.intent)
        self.assertEqual(first.staged_version, second.staged_version)
        self.assertEqual(len(self.f.captures), 1)

    async def test_failed_warm(self):
        self.f.w.fault = "materialize"
        with self.assertRaises(ConsistencyError):
            await self.tx.prewarm(self.intent)
        self.assertEqual(self.tx.head, "Base")
        self.assertFalse(self.tx.pending)

    async def test_evicted_warm(self):
        warm = await self.tx.prewarm(self.intent)
        await self.tx.prewarm(replace(self.intent, slots={"attention@1": fixtures.SLOT + "\n"}))
        self.assertNotIn(warm.staged_version, self.f.w.banks.inventory())

    async def test_receipt(self):
        result = await self.tx.apply(self.intent)
        self.assertTrue(result.is_verified)
        self.assertFalse(replace(result, witness=None).is_verified)
        self.assertFalse(replace(result, witness=replace(result.witness, ok=False)).is_verified)

    def compiled(self, capacity=2):
        f = self.f

        class Wrapper:
            _allow_aot_compile = True

            def __call__(self):
                return self._compiled_bytecode

        class Backend:
            def __call__(self, gm):
                pass

        self.wrapper = Wrapper()
        self.wrapper._compiled_bytecode = b"base"
        self.wrapper.compiled_codes = [b"base"]
        f.model.modules = lambda: [self.wrapper, f.attn]

        def register(callback):
            self.callback = callback
            return NS(remove=lambda: setattr(self, "callback", None))

        f.model.register_forward_hook = register
        probe = f.link.probe

        def run(*args):
            if getattr(self, "callback", None):
                with patch.object(f.w.stats, "capturing", return_value=False):
                    self.callback(f.model, (), self.wrapper())
            return probe(*args)

        f.link.probe = run
        f.cfg.compilation_config = NS(mode=3, cache_dir=None)
        f.runner.vllm_config = f.cfg
        self.counter = NS(num_aot_artifacts_loaded=0)
        self.reset = Mock()
        f.torch._dynamo = NS(reset=Mock(), utils=NS(counters={}))
        f.stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "vllm.envs": ModuleType("vllm.envs"),
                    "vllm.compilation.wrapper": NS(
                        TorchCompileWithNoGuardsWrapper=Wrapper, reset_compile_wrapper=self.reset
                    ),
                    "vllm.compilation.counter": NS(compilation_counter=self.counter),
                    "vllm.compilation.backends": NS(VllmBackend=Backend),
                },
            )
        )
        f.w = f.worker(max_banks=capacity)
        f.link.workers = [f.w]
        self.worker = f.w
        self.count = 0

        def compile_graph(_):
            self.count += 1
            self.wrapper._compiled_bytecode = b"candidate" + bytes([self.count])
            self.wrapper.compiled_codes.append(b"extra")
            node = NS(
                op="call_function",
                target="add",
                args=(1 if self.count == 1 or getattr(self, "noop", False) else 2,),
                kwargs={},
                users=[],
            )
            Backend()(NS(graph=NS(nodes=[node])))

        f.runner._dummy_run = Mock(side_effect=compile_graph)

    async def cycles(self, capacity):
        self.compiled(capacity)
        seen = set()
        refs = []
        for i in range(100):
            intent = replace(self.intent, slots={"attention@1": fixtures.SLOT + f"\nversion={i}"})
            if i % 3 == 0:
                warm = await self.tx.prewarm(intent)
                self.assertEqual(set(self.worker.banks.inventory()), self.worker.snapshots.inventory())
                self.assertIn(warm.staged_version, self.worker.snapshots.inventory())
            if i % 4 == 1:
                self.worker.fault = "activate"
                with self.assertRaises(ConsistencyError):
                    await self.tx.apply(intent)
                self.assertEqual(set(self.worker.banks.inventory()), self.worker.snapshots.inventory())
            result = await self.tx.apply(intent)
            seen.add(result.version)
            self.assertEqual(set(self.worker.banks.inventory()), self.worker.snapshots.inventory())
            self.assertLessEqual(len(self.worker.banks.inventory()), capacity)
            refs.extend(
                (
                    weakref.ref(self.worker.bank.compiler_snapshot),
                    weakref.ref(self.worker.bank.artifact[descriptor_key(fixtures.DESC)]),
                )
            )
            await self.tx.rollback()
            self.f.captures.clear()
            self.assertEqual(self.worker.snapshots.inventory(), {"Base"})
        self.assertEqual(len(seen), 100)
        gc.collect()
        self.assertFalse(any(ref() for ref in refs))

    async def test_two_banks(self):
        await self.cycles(2)

    async def test_three_banks(self):
        await self.cycles(3)

    async def test_opaque(self):
        self.compiled()
        self.worker.caps = replace(self.worker.caps, opaque_ops=("attention",))
        warm = await self.tx.prewarm(self.intent)
        self.assertEqual(self.worker.snapshots.inventory(), {"Base", warm.staged_version})
        self.assertTrue((await self.tx.apply(self.intent)).is_verified)
        self.assertTrue((await self.tx.rollback()).is_verified)
        self.assertEqual(self.worker.snapshots.inventory(), {"Base"})
        self.assertEqual(self.count, 0)

    async def test_restore(self):
        self.compiled()
        warm = await self.tx.prewarm(self.intent)
        self.assertEqual(self.wrapper(), b"base")
        self.assertEqual(self.wrapper.compiled_codes, [b"base"])
        self.reset.side_effect = self.f.runner._dummy_run.side_effect = (
            self.f.torch._dynamo.reset.side_effect
        ) = AssertionError
        a = await self.tx.apply(self.intent)
        self.assertEqual(a.version, warm.staged_version)
        self.assertEqual(self.wrapper(), b"candidate\x02")
        b = await self.tx.rollback()
        for receipt in (a, b):
            cw = receipt.witness.ranks[0].compiler_witness
            self.assertEqual(
                (cw.compiler_source, cw.backend_compilations_delta, cw.wrappers_reset_count),
                ("snapshot_restore", 0, 0),
            )
        self.assertEqual(self.wrapper(), b"base")
        self.assertEqual(self.worker.snapshots.inventory(), {"Base"})
        self.assertEqual((len(self.f.captures), self.count), (1, 2))

    async def corrupt(self, change):
        self.compiled()
        r = await self.tx.prewarm(self.intent)
        bank = self.worker.banks.committed_banks[r.staged_version]
        change(bank)
        with self.assertRaises(ConsistencyError):
            await self.tx.apply(self.intent)
        self.assertEqual(self.tx.head, "Base")
        self.assertEqual(self.wrapper(), b"base")

    async def test_missing(self):
        await self.corrupt(lambda bank: setattr(bank, "compiler_snapshot", None))

    async def test_wrong_code(self):
        await self.corrupt(
            lambda b: setattr(b, "compiler_snapshot", replace(b.compiler_snapshot, code_sha256="x"))
        )

    async def test_bad_marker(self):
        await self.corrupt(lambda b: b.symbol_bucket_markers.clear())

    async def test_bad_wrapper(self):
        await self.corrupt(
            lambda b: setattr(b, "compiler_snapshot", replace(b.compiler_snapshot, owners=()))
        )

    async def test_old_process(self):
        await self.corrupt(
            lambda b: setattr(b, "compiler_snapshot", replace(b.compiler_snapshot, incarnation=None))
        )

    async def test_bad_bytecode(self):
        await self.corrupt(
            lambda b: b.compiler_snapshot.attributes[0].update(_compiled_bytecode=b"wrong")
        )

    async def test_corrupt_base(self):
        self.compiled()
        await self.tx.apply(self.intent)
        base = self.worker.banks.committed_banks["Base"]
        base.compiler_snapshot.attributes[0]["_compiled_bytecode"] = b"corrupt"
        with self.assertRaises(ConsistencyError):
            await self.tx.rollback()
        self.assertNotEqual(self.tx.head, "Base")

    async def test_plan_b(self):
        self.compiled()
        receipt = await self.tx.apply(replace(self.intent, recapture_clean_graph=True))
        self.assertTrue(receipt.witness.plan_b_ir_equivalent and receipt.witness.clean_graph_verified)
        self.assertEqual(self.count, 3)
        await self.tx.rollback()

    async def test_prewarmed_clean(self):
        self.compiled()
        await self.tx.prewarm(self.intent)
        # Retain the committed prewarm through the decision, retire only Pass 1.
        self.f.captures.clear()
        result=await self.tx.apply(replace(self.intent,recapture_clean_graph=True))
        self.assertTrue(result.witness.clean_graph_verified)
        self.assertIsNone(self.worker.bank.artifact)
        await self.tx.rollback()

    async def test_failed_replacement_preserves_prewarm(self):
        self.compiled()
        warm=await self.tx.prewarm(self.intent)
        bank=self.worker.banks.committed_banks[warm.staged_version]
        epoch=self.worker.hook.epoch
        for op in (self.tx.apply,self.tx.prewarm):
            self.worker.fault="materialize"
            with self.assertRaises(ConsistencyError):
                await op(replace(self.intent,slots={"attention@1":fixtures.SLOT+"\nother=2"}))
            self.assertIs(self.worker.banks.committed_banks[warm.staged_version],bank)
            self.assertEqual(self.worker.hook.epoch,epoch)
        self.assertTrue((await self.tx.apply(self.intent)).is_verified)

    async def test_module_restore_held_by_wrapper(self):
        self.compiled()
        mod=ModuleType("w1_restore")
        source="def op(x):return x+1"
        exec(source,vars(mod))
        change=replace(self.intent,slots={},modules=(ModulePatch(mod.__name__,"ops.py",source,source.replace("+1","+2")),))
        graph=self.f.runner._dummy_run.side_effect
        def compile_graph(n):
            graph(n)
            if self.count>1:
                self.worker.hook.observe.slots=[0]
        self.f.runner._dummy_run.side_effect=compile_graph
        def capture(runner,*args,**kw):
            mod.op(1)
            runner.cudagraph_manager.graphs[fixtures.DESC]=fixtures.Graph(va.ROUTES[0])
            return {}
        with patch.dict(sys.modules,{mod.__name__:mod}),patch.object(va,"_capture_model",capture),patch.object(va,"compiled_touch",return_value=lambda i:va.ROUTES[i].add_(1)):
            await self.tx.prewarm(change)
            base=self.worker.bank.compiler_snapshot
            self.assertRegex(base.code_sha256,r"^[a-f0-9]{64}$")
            self.wrapper.retained=[mod.op]
            self.f.torch._dynamo.reset.side_effect=AssertionError
            self.worker.fault="activate"
            with self.assertRaises(ConsistencyError):
                await self.tx.apply(change)
            self.assertEqual(self.worker.hook.epoch,0)
            await self.tx.apply(change)
            self.assertEqual(mod.op(1),3)
            self.wrapper.retained.append(mod.op)
            await self.tx.rollback()
            self.assertEqual(mod.op(1),2)
            self.assertFalse(self.worker.hook._versions)

    async def test_resealed_wrong_base(self):
        self.compiled()
        await self.tx.apply(self.intent)
        bank=self.worker.banks.committed_banks["Base"]
        snap=replace(bank.compiler_snapshot,code_sha256="f"*64)
        bank.compiler_snapshot=replace(snap,seal=snap.checksum())
        with self.assertRaises(ConsistencyError):
            await self.tx.rollback()
        self.assertNotEqual(self.tx.head,"Base")

    async def test_noop(self):
        self.compiled()
        self.noop = True
        with self.assertRaises(ConsistencyError):
            await self.tx.apply(self.intent)

    async def test_multi(self):
        mod = ModuleType("wave1_operators")
        src = "def helper(x):return x+1\ndef caller(x):return helper(x)+1"
        exec(src, vars(mod))
        patch1 = ModulePatch(mod.__name__, "ops.py", src, src.replace("+1", "+2"))

        def capture(runner, *args, **kwargs):
            self.assertEqual(mod.caller(1), 5)
            counters = list(va.ROUTES.values())

            class Replay(fixtures.Graph):
                def replay(self):
                    for counter in counters:
                        counter.add_(1)

            runner.cudagraph_manager.graphs[fixtures.DESC] = Replay()
            return {}

        with patch.dict(sys.modules, {mod.__name__: mod}), patch.object(va, "_capture_model", capture):
            result = await self.tx.apply(replace(self.intent, modules=(patch1,), slots={}))
            self.assertEqual(len(result.witness.ranks[0].symbol_bucket_markers), 2)
            await self.tx.rollback()
            self.assertEqual(mod.caller(1), 3)

    async def exercise(self, sources, invoke, expected, baseline, *, missing=False, setup=None):
        modules = {name: ModuleType(name) for name in sources}
        with patch.dict(sys.modules, modules):
            edits = []
            for name, (old, new) in sources.items():
                exec(old, vars(modules[name]))
                edits.append(ModulePatch(name, "ops.py", old, new))
            if setup:
                setup(modules)

            def capture(runner, *a, **kw):
                self.assertEqual(invoke(modules), expected)
                counters = [c for c in va.ROUTES.values() if c.item()]
                if missing:
                    counters.pop()

                class Graph(fixtures.Graph):
                    def replay(self):
                        for counter in counters:
                            counter.add_(1)

                runner.cudagraph_manager.graphs[fixtures.DESC] = Graph()
                return {}

            with patch.object(va, "_capture_model", capture):
                intent = replace(self.intent, modules=tuple(edits), slots={})
                if missing:
                    with self.assertRaises(ConsistencyError):
                        await self.tx.apply(intent)
                else:
                    self.assertTrue((await self.tx.apply(intent)).is_verified)
                    self.assertEqual(invoke(modules), expected)
                    self.assertTrue((await self.tx.rollback()).is_verified)
                self.assertEqual(invoke(modules), baseline)

    async def test_cross_module(self):
        old = "from wave_a import helper\ndef call():return helper()+1"
        await self.exercise(
            {
                "wave_a": ("def helper():return 1", "def helper():return 2"),
                "wave_b": (old, old.replace("+1", "+3")),
            },
            lambda m: m["wave_b"].call(),
            5,
            2,
        )

    async def test_sixteen(self):
        src = "\n".join(f"def f{i}():return 1" for i in range(16))
        await self.exercise(
            {"wave_many": (src, src.replace("return 1", "return 2"))},
            lambda m: sum(getattr(m["wave_many"], f"f{i}")() for i in range(16)),
            32,
            16,
        )

    async def test_partial(self):
        src = "def f():return 1\ndef g():return 1"
        await self.exercise(
            {"wave_ops": (src, src.replace("1", "2"))},
            lambda m: m["wave_ops"].f() + m["wave_ops"].g(),
            4,
            2,
            missing=True,
        )

    async def draft_case(self, missing):
        src = "class Op:\n def forward_oot(self):return 1"
        layers = []

        def setup(modules):
            for _ in range(2):
                op = modules["wave_draft"].Op()
                op._forward_method = op.forward_oot
                layers.append(op)
            self.f.model.modules = lambda: [layers[0], self.f.attn]
            self.f.model.named_modules = lambda: [("model.norm", layers[0]), ("m.self_attn", self.f.attn)]
            self.f.runner.speculator.model = NS(modules=lambda: [layers[1]])

        await self.exercise(
            {"wave_draft": (src, src.replace("1", "2"))},
            lambda m: [op._forward_method() for op in layers],
            [2, 2],
            [1, 1],
            missing=missing,
            setup=setup,
        )

    async def test_draft(self):
        await self.draft_case(False)

    async def test_draft_miss(self):
        await self.draft_case(True)

    async def test_launcher(self):
        class JITFunction:
            def __init__(self, fn):
                self.fn = fn

            def __call__(self, *args):
                raise AssertionError("lost grid")

            def __getitem__(self, grid):
                return lambda x: NS(hash="compiled", src=NS(fn=self), value=self.fn(x) * grid)

        mod = ModuleType("wave_jit")
        mod.jit = JITFunction
        src = "from wave_jit import jit\n@jit\ndef k(x):return x+1\ndef launch():return k[2](3).value+1"
        with patch.dict(sys.modules, {"wave_jit": mod}):
            await self.exercise(
                {"wave_launch": (src, src.replace("+1", "+2"))},
                lambda m: m["wave_launch"].launch(),
                12,
                9,
            )

    async def test_methods(self):
        src = "class Op:\n @staticmethod\n def f():return 1\n @classmethod\n def g(cls):return 1"
        await self.exercise(
            {"wave_methods": (src, src.replace("1", "2"))},
            lambda m: m["wave_methods"].Op.f() + m["wave_methods"].Op.g(),
            4,
            2,
        )

    async def test_native_pair(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        if __package__:
            from .test_native import image, publish
        else:
            from test_native import image, publish
        module = ModuleType("wave_native")
        layers = []
        for name in ("A", "B"):
            cls = type(name, (), {"forward_oot": lambda self, x: x})
            setattr(module, name, cls)
            inst = cls()
            inst._forward_method = inst.forward_oot
            layers.append(inst)
        self.f.model.modules = lambda: layers
        verifier = self.f.w.native_verifier = va.NativeArtifactVerifier("test")

        class Buffer(fixtures.Scalar):
            def __getitem__(self, index):
                return self if not index else NS(item=lambda: self.tag)

        self.f.torch.zeros.side_effect = Buffer

        def load(meta):
            def run(x, buf):
                if buf is not None:
                    buf.add_(1)
                    buf.tag = int(meta.note["artifact_tag_u64"], 0)
                return x + 2

            return NS(run=run)

        def capture(runner, *a, **kw):
            self.assertEqual([x._forward_method(1) for x in layers], [3, 3])
            cells = list(verifier.buffers.values())

            class Graph(fixtures.Graph):
                def replay(self):
                    for c in cells:
                        c.add_(1)

            runner.cudagraph_manager.graphs[fixtures.DESC] = Graph()
            return {}

        with (
            TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(verifier, "load", side_effect=load),
            patch.object(va, "_capture_model", capture),
        ):
            refs = tuple(
                replace(
                    publish(Path(tmp).resolve(), image(artifact_tag=hex(i))),
                    target_symbol=f"wave_native:{name}.forward_oot",
                )
                for i, name in enumerate(("A", "B"), 1)
            )
            r = await self.tx.apply(replace(self.intent, slots={}, native_artifacts=refs))
            self.assertEqual(len(r.witness.ranks[0].symbol_bucket_tags), 2)
            await self.tx.rollback()
            self.assertEqual([x._forward_method(1) for x in layers], [1, 1])

    async def test_prefill_miss(self):
        self.compiled()
        await self.tx.apply(self.intent)
        self.f.model.register_forward_hook = lambda callback: NS(remove=lambda: None)
        with self.assertRaises(ConsistencyError):
            await self.tx.rollback()
        self.assertNotEqual(self.tx.head, "Base")

    async def test_missing_counter(self):
        self.compiled()
        del self.counter.num_aot_artifacts_loaded
        with self.assertRaises(ConsistencyError):
            await self.tx.prewarm(self.intent)
        self.assertEqual(self.wrapper(), b"base")


class Proof(unittest.TestCase):
    def setUp(self):
        self.plan = NS(
            affected_slots=(),
            affected_buckets=(3, 6),
            min_replays=2,
            descriptors={"a": [3, 1], "b": [6, 2]},
            excluded_descriptors=(),
            executable_targets=("x", "y"),
        )

        def row(n):
            return NS(
                graph_replays=2 * n,
                bucket_replays=dict(a=n, b=n),
                descriptor_graphs=dict(a=1, b=2),
                symbol_bucket_markers={s: dict(a=n, b=n) for s in ("x", "y")},
                markerless=False,
                symbol_bucket_tags={},
            )

        self.a, self.b = row(10), row(12)

    def check(self):
        return bucket_proof(self.plan, self.a, self.b, ())

    def test_all(self):
        self.assertTrue(self.check())

    def test_one_bucket(self):
        self.b.bucket_replays.update(a=14, b=10)
        self.assertFalse(self.check())

    def test_one_symbol(self):
        self.b.symbol_bucket_markers["y"]["b"] = 10
        self.assertFalse(self.check())

    def test_forged(self):
        self.b.graph_replays += 1
        self.assertFalse(self.check())

    def test_bool(self):
        self.b.bucket_replays["a"] = True
        with self.assertRaises(ConsistencyError):
            self.check()

    def test_excluded(self):
        self.plan.excluded_descriptors = ("b",)
        self.assertFalse(self.check())
        self.b.bucket_replays["b"] = 10
        self.b.graph_replays -= 2
        for cells in self.b.symbol_bucket_markers.values():
            cells["b"] = 10
        self.assertFalse(self.check())
        self.assertTrue(
            bucket_proof(
                self.plan,
                self.a,
                self.b,
                [
                    NS(
                        probe_id="excluded",
                        excluded_descriptor="b",
                        parity_ok=True,
                        token_ids=((1,2), (1,2)), decode_shape=(6,2),
                    )
                ],
            )
        )

    def test_prefill_and_shape_are_insufficient(self):
        self.plan.excluded_descriptors=("b",)
        self.b.bucket_replays["b"]=10
        self.b.graph_replays-=2
        for cells in self.b.symbol_bucket_markers.values():
            cells["b"]=10
        p=NS(probe_id="negative",excluded_descriptor="b",parity_ok=True,token_ids=((1,),(1,)),decode_shape=(6,2))
        self.assertFalse(bucket_proof(self.plan,self.a,self.b,[p]))
        p.token_ids=((1,2),(1,2))
        p.decode_shape=(4,2)
        self.assertFalse(bucket_proof(self.plan,self.a,self.b,[p]))

    def test_missing_draft(self):
        self.plan.draft_targets=("draft:x",)
        self.assertFalse(self.check())

    def test_excluded_cell(self):
        self.plan.excluded_descriptors = ("b",)
        self.b.bucket_replays["b"] = 10
        self.b.graph_replays -= 2
        for row in (self.a, self.b):
            row.symbol_bucket_markers["x"].pop("b")
            row.symbol_bucket_markers["y"]["b"] = 10
        probe = NS(probe_id="excluded", excluded_descriptor="b", parity_ok=True, token_ids=((1,), (1,)))
        self.assertFalse(bucket_proof(self.plan, self.a, self.b, (probe,)))

    def test_descriptors(self):
        desc = GraphBankKey("FULL", 6, 2, 3)
        for d in (
            replace(desc, num_reqs=3),
            replace(desc, uniform_query_len=2),
            replace(desc, cg_mode="OTHER"),
        ):
            self.assertNotEqual(descriptor_key(desc), descriptor_key(d))

    def test_cells(self):
        banks = [{s: {i: fixtures.Scalar() for i in range(4)} for s in range(3)} for _ in range(2)]
        validate_storage(*[(m, {}) for m in banks])
        cells = [c for m in banks for row in m.values() for c in row.values()]
        for c in cells:
            c.add_(1)
            self.assertEqual([x for x in cells if x.item()], [c])
            c.add_(-1)

    def test_overlap(self):
        c, d = fixtures.Scalar(), fixtures.Scalar()
        d.storage = c.storage
        with self.assertRaises(ConsistencyError):
            validate_storage(({"x": {1: c, 2: d}}, {}))

    def test_native_width(self):
        with self.assertRaises(ConsistencyError):
            validate_storage(({"x": {1: fixtures.Scalar()}}, {"x": {1: 123}}))

    def test_limits(self):
        caps = AdapterCapabilities("test", "FULL", "0", False, (1,))
        for count in (16, 17):
            src = "\n".join(f"def op{i}():return 1" for i in range(count))
            intent = fixtures.PatchIntent(
                "Base",
                modules=(ModulePatch("mod", "op.py", src, src.replace("return 1", "return 2")),),
                state_compatibility=fixtures.SAME,
            )
            if count == 16:
                self.assertEqual(len(plan_patch(intent, caps).executable_targets), 16)
            else:
                with self.assertRaises(ConsistencyError):
                    plan_patch(intent, caps)

    def test_kernel(self):
        class JITFunction:
            def __getitem__(self, grid):
                return lambda x: NS(hash="kernel", answer=grid * x, src=NS(fn=self))

        mark = Mock()
        self.assertEqual(KernelLaunch(JITFunction(), mark)[3](2).answer, 6)
        mark.assert_called_once()

    def test_kernel_miss(self):
        mark = Mock()
        with self.assertRaises(ConsistencyError):
            KernelLaunch({1: lambda: None}, mark)[1]()
        mark.assert_not_called()


class Fingerprints(unittest.TestCase):
    def graph(self, expr="s53", delta="", stride=1):
        class SymInt:
            def __init__(self, text):
                self.text = text

            def __str__(self):
                return self.text

        x = NS(
            op="placeholder",
            target="x",
            args=(),
            meta={
                "val": NS(shape=(SymInt(expr), 4), stride=lambda: (4, stride), dtype="fp16", device="cpu")
            },
        )
        y = NS(op="call_function", target="getitem", args=(x, slice(None, SymInt(expr + delta), None)))
        return _analyze_fx_graph(NS(graph=NS(nodes=[x, y])))[0]

    def test_slice(self):
        self.assertEqual(self.graph(), self.graph("s91"))
        self.assertNotEqual(self.graph(), self.graph(delta="+1"))

    def test_stride(self):
        self.assertNotEqual(self.graph(), self.graph(stride=2))

    def test_closure(self):
        def factory(n):
            data = {"nested": [n]}
            return lambda: data

        self.assertEqual(len({digest(Semantic()(factory(3))) for _ in range(100)}), 1)
        self.assertNotEqual(Semantic()(factory(1)), Semantic()(factory(2)))

    def test_partial(self):
        from functools import partial

        class A:
            def run(self, x):
                return x

        def make(x):
            return Semantic()(partial(A().run, x))

        self.assertEqual(make(2), make(2))
        self.assertNotEqual(make(2), make(3))

    def test_alias(self):
        a = []
        self.assertNotEqual(Semantic()([a, a]), Semantic()([[], []]))

    def test_opaque(self):
        class Opaque:
            __slots__ = ()

        with self.assertRaises(ConsistencyError):
            Semantic()(Opaque())

    def test_domains(self):
        before = {"0": _boot_region(NS(_compiled_bytecode=b"base"), 0)}
        after = {"0": region("fx_ir", 0, digest("new"))}
        self.assertFalse(comparable(before, after))
        self.assertTrue(comparable(after, after))

    def test_first_diff(self):
        msg = first_difference(4, {"layer": [1, 2]}, {"layer": [1, 4, 5]})
        self.assertEqual(msg, "rank=4 region=layer node=1 lengths=2,3 left=2 right=4")

    def test_triton(self):
        def fingerprint(idx, kernel, constant):
            table = NS(get_kernel=lambda i: kernel, get_constant_args=lambda i: {"BLOCK": constant})
            n = NS(
                op="call_function",
                target="triton_kernel_wrapper",
                args=(),
                kwargs=dict(kernel_idx=idx, constant_args_idx=idx),
            )
            with patch.dict(
                sys.modules, {"torch._higher_order_ops.triton_kernel_wrap": NS(kernel_side_table=table)}
            ):
                return _analyze_fx_graph(NS(graph=NS(nodes=[n])))[0]

        self.assertEqual(fingerprint(1, "a", 32), fingerprint(9, "a", 32))
        self.assertNotEqual(fingerprint(1, "a", 32), fingerprint(1, "a", 64))
        self.assertNotEqual(fingerprint(1, "a", 32), fingerprint(1, "b", 32))

    def test_cache_fields(self):
        values = dict.fromkeys(
            "model mode backend fusion dtype quant tp dp ep descriptor abi versions clean slots".split(),
            0,
        )

        def key(config, rank=0):
            return cache_key(["code"], config, rank)

        for name in values:
            self.assertNotEqual(key(values), key({**values, name: 1}))
        self.assertNotEqual(key(values), key(values, 1))

    def test_processes(self):
        script = """from vllm_ascend_hotswap.adapters.fingerprint import cache_key,Semantic
import os
from types import SimpleNamespace as NS
from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph
class SymInt:
 def __str__(self): return "s" + str(os.getpid())
x=NS(op="placeholder",target="x",args=(),meta={"val": SymInt()})
y=NS(op="call_function",target="getitem",args=(x,slice(None,SymInt(),None)))
print(_analyze_fx_graph(NS(graph=NS(nodes=[x,y])))[0])
print(cache_key(Semantic()(compile('def f(x=2):return x+1',str(os.getpid()),'exec')),{},0))"""
        self.assertEqual(
            len({subprocess.check_output([sys.executable, "-c", script]) for _ in range(20)}), 1
        )

    def test_executable(self):
        self.assertNotEqual(executable([{"a": b"boot"}]), executable([{"a": b"stale"}]))


class Numbers(unittest.TestCase):
    def setUp(self):
        self.row = [(i, -float(i + 1)) for i in range(20)]
        self.top = [[self.row] * 16] * 16
        self.sample = dict(
            step_ms=[1] * 16,
            step_count=16,
            timing_source="device_event",
            spec_proposed_tokens=100,
            spec_accepted_tokens=80,
            spec_accept_rate=0.8,
            token_ids=[[0] * 16] * 16,
            nonfinite_count=0,
            top20=self.top,
        )

    def test_exact(self):
        self.assertEqual(top20_metrics(self.top, self.top, strict=True)["mean_kl"], 0)

    def test_logit(self):
        with self.assertRaises(ValueError):
            step_pair(self.sample, dict(self.sample, max_abs_logit_diff=10.445))

    def test_fusion(self):
        with self.assertRaises(ValueError):
            top20_metrics(self.top, [[[(k, v - 0.765 * (k % 2)) for k, v in self.row]] * 16] * 16)

    def test_support(self):
        for row in (
            self.row[:-1],
            self.row[:-1] + [self.row[1]],
            self.row[::-1],
            self.row[:-1] + [(30, -20.01)],
        ):
            with self.assertRaises(ValueError):
                top20_metrics(self.top, [[row] * 16] * 16)

    def test_spec(self):
        with self.assertRaises(ValueError):
            step_pair(
                self.sample,
                dict(self.sample, step_ms=[1.1] * 16, spec_accept_rate=0.77, spec_accepted_tokens=77),
            )

    def test_missing_samples(self):
        for values in ([], [0] * 16, [float("nan")] * 16, [float("inf")] * 16, [1]):
            with self.assertRaises(ValueError):
                step_pair(self.sample, dict(self.sample, step_ms=values))
        with self.assertRaises(ValueError):
            top20_metrics(self.top[:15], self.top[:15])
        with self.assertRaises(ValueError):
            step_pair(
                self.sample,
                dict(
                    self.sample,
                    step_ms=[1],
                    step_count=1,
                    spec_accept_rate=None,
                    spec_proposed_tokens=None,
                    spec_accepted_tokens=None,
                ),
            )

    def test_events(self):
        probe = ProbeOutcome("p", 1, ((1,),), "x", "x", True, 1)
        rows = [NS(step_ms=(1.0, 3.0)), NS(step_ms=(2.0, 1.0))]
        self.assertEqual(with_steps([probe], rows)[0].step_ms, (2.0, 3.0))
        with self.assertRaises(ConsistencyError):
            with_steps([probe], [*rows, NS(step_ms=())])

    def test_tax(self):
        for phase in ("native", "lazy", "plan_a", "plan_b", "rollback", "ascendc"):
            for dk in (-1, 0, 1, 2):
                self.assertEqual(tax_ok(dk, 1, 0, phase), dk == 0 or phase == "plan_a" and dk == 1)

    def test_noise(self):
        for ratio in (0.989, 0.99, 1, 1.01, 1.011):
            self.assertEqual(metrics.tpot_ok(ratio, 0), 0.99 <= ratio <= 1.01)
            self.assertEqual(metrics.tpot_ok(ratio, 0), tax_ok(0, ratio, 0))
        self.assertFalse(tax_ok(0, 1, 0.031))


class Capacity(unittest.TestCase):
    def test_invalid(self):
        for n in (1, 4, True, 2.0, None):
            with self.assertRaises(ValueError):
                GraphBankPool("Base", n)

    def test_cycles(self):
        class Owned:
            pass

        for capacity in (2, 3):
            pool = GraphBankPool("Base", capacity)
            snapshots = CompilerSnapshotBank(pool)
            refs = []
            for i in range(-1, 100):
                key = "Base" if i < 0 else str(i)
                snapshots.reserve(key)
                bank = pool.begin(key, key)
                pool.validate(key, {1: fixtures.Graph()}, object())
                bank.compiler_snapshot = Owned()
                bank.symbol_bucket_markers = {"x": {1: Owned()}}
                if i >= 0:
                    refs.extend(
                        [
                            weakref.ref(bank.compiler_snapshot),
                            weakref.ref(bank.symbol_bucket_markers["x"][1]),
                        ]
                    )
                if i >= 0 and i % 3 == 0:
                    pool.abort(key)
                else:
                    if i >= 0 and i % 3 == 1:
                        pool.abort(key, preserve_prewarm=True)
                    pool.commit(key, key)
                    if i >= 0:
                        pool.commit("rb", "Base", evict_version=key)
                self.assertEqual(snapshots.inventory(), set(pool.inventory()))
                self.assertLessEqual(len(pool.inventory()), capacity)
            gc.collect()
            self.assertFalse(any(r() for r in refs))

    def test_pinned(self):
        pool = GraphBankPool("Base")
        for key in ("Base", "A"):
            pool.begin(key, key)
            pool.validate(key, {1: fixtures.Graph()}, object())
            pool.commit(key, key)
        with self.assertRaises(ConsistencyError):
            CompilerSnapshotBank(pool).reserve("B")


class Harness(unittest.TestCase):
    def test_guardrails(self):
        import os
        from pathlib import Path
        from tools.v2_950dt_verify.run_stage_a import plan

        with patch.dict(os.environ, {}, clear=True):
            launch = plan("t6_tp2_27b_rss15", Path("."))
        for flag in (
            "VAHS_ALLOW_FAULT_INJECT=0",
            "HYBRIDRSI_ALLOW_FAULT_INJECT=0",
            "VLLM_WORKER_MULTIPROC_METHOD=spawn",
            "VLLM_USE_V2_MODEL_RUNNER=1",
        ):
            self.assertIn(flag, launch["docker"])
        self.assertEqual(launch["arm_modes"]["soak3"], 3)
        self.assertEqual(launch["arm_modes"]["soak"], 0)

    def test_leak(self):
        rows = [
            dict(
                candidate=i,
                rollback_diff=0,
                processes={
                    name: dict(
                        pid=j,
                        fd=1,
                        maps=1,
                        VmRSS=2000,
                        RssAnon=1,
                        smaps_rollup={"Rss": 2},
                        anatomy=dict(mallinfo2={"arena": 1}, gc_objects_count=1),
                    )
                    for j, name in enumerate(("driver", "engine_core", "worker0", "worker1"))
                },
                devices=[
                    dict(pid=j, device=j, allocated_mb=1, reserved_mb=2, device_mb=3) for j in range(2)
                ],
            )
            for i in range(10)
        ]
        self.assertEqual(metrics.compiled_convergence(rows)["net_kib"], 0)
        from copy import deepcopy
        for k,n in (("worker0",4097),("driver",2049)):
            bad=deepcopy(rows)
            bad[-1]["processes"][k]["VmRSS"]+=n
            with self.assertRaises(RuntimeError):
                metrics.compiled_convergence(bad)
        bad=deepcopy(rows)
        bad[-1]["devices"][1]["device_mb"]+=5
        with self.assertRaises(RuntimeError):
            metrics.compiled_convergence(bad)
        bad=deepcopy(rows)
        bad[0]["processes"]["worker1"]["VmRSS"]+=200000
        self.assertEqual(metrics.compiled_convergence(bad)["slope_kib"],0)
        retained = []
        for r in rows:
            retained.append(bytearray(1 << 20))
            r["processes"]["worker0"]["VmRSS"] += sum(map(len, retained)) // 1024
        with self.assertRaises(RuntimeError):
            metrics.compiled_convergence(rows)

    def test_trace(self):
        from tools.v2_950dt_verify.probes import decode_kernels

        self.assertEqual(decode_kernels([["p"]], [["p"] + ["a", "b"] * 16]), [[2] * 16])
        with self.assertRaises(RuntimeError):
            decode_kernels([["p"]], [["p"] + ["a", "b"] * 15 + ["c", "a"]])

    def test_publish(self):
        from vllm_ascend_hotswap.adapters.build_cache import BuildCache

        cache = BuildCache()
        self.addCleanup(cache.owner.cleanup)
        for i in range(4):
            key = digest(i)
            path = cache.begin(key)
            with self.assertRaises(ConsistencyError):
                cache.begin(key)
            (path / "result").write_text("complete")
            cache.finish(i != 3)
        self.assertEqual(set(cache.entries), {digest(1), digest(2)})
        self.assertEqual(len(list(cache.root.iterdir())), 2)


class Transport(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.output = NS(
            token_ids=[1] * 16,
            logprobs=[{i: NS(rank=i, logprob=-float(i)) for i in range(1, 21)} for _ in range(16)],
        )
        self.request = dict(
            id="qt",
            expected_digest=digest([[1] * 16] * 16),
            expected_top20=[
                [[[i, -float(i)] for i in range(1, 21)] for _ in range(16)] for _ in range(16)
            ],
        )

    def test_sync(self):
        def generate(request):
            self.assertEqual(request["logprobs"], 20)
            return [self.output] * 16

        adapter = va.VllmAscendHotSwapAdapter(NS(), [0], generate=generate)
        (p,) = adapter.probe("active", [dict(self.request, request=dict(batch=16))])
        self.assertEqual((len(p.top20), p.mean_kl, p.p99_abs_logprob_diff), (16, 0, 0))
        self.output.logprobs[0][1].logprob = -9
        with self.assertRaises(ConsistencyError):
            list(adapter.probe("active", [dict(self.request, request=dict(batch=16))]))

    async def test_async(self):
        from vllm_ascend_hotswap.adapters.control import AsyncVllmAscendHotSwapAdapter
        from unittest.mock import AsyncMock

        async def generate(prompt, params, request):
            self.assertEqual(params.logprobs, 20)
            yield NS(outputs=[self.output])

        a = AsyncVllmAscendHotSwapAdapter(NS(engine_core=NS(), generate=generate), NS())
        a.prefix_cache = False
        a.rpc = AsyncMock(return_value=[NS(step_ms=(1.0, 2.0))])
        with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}):
            r = await a.witness(
                NS(tx_id="tx"),
                "active",
                "v",
                NS(rollback=False, effective_tier=2),
                probes=[dict(self.request, prompts=list(range(16)), max_tokens=16)],
            )
        self.assertEqual((r.probes[0].mean_kl, r.probes[0].step_count), (0, 2))

    def test_acceptance(self):
        from vllm_ascend_hotswap.adapters.numeric import spec_totals, with_spec

        def totals(x, y):
            return spec_totals(
                [
                    NS(name="vllm:spec_decode_num_" + k + "_tokens_total", value=v)
                    for k, v in (("draft", x), ("accepted", y))
                ]
            )

        probe = ProbeOutcome("p", 1, ((1,),), "x", "x", True, 1)
        (p,) = with_spec([probe], totals(10, 5), totals(20, 13))
        self.assertEqual(p.spec_accept_rate, 0.8)
        with self.assertRaises(ConsistencyError):
            with_spec([probe], totals(10, 5), totals(9, 5))

    def test_stale_loader(self):
        from vllm_ascend_hotswap.adapters.compiler import NativeCompilerCacheHook
        from vllm_ascend_hotswap.adapters.hooks import HookStack

        loader = Mock()
        api = NS(load_compiled_function=loader)
        runner = NS(vllm_config=NS(compilation_config=NS(cache_dir=None)))
        hook = NativeCompilerCacheHook(runner, lambda: {}, ())
        with patch.dict(
            sys.modules,
            {"vllm.compilation.counter": NS(compilation_counter=NS()), "torch": NS(compiler=api)},
        ):
            with HookStack() as stack:
                hook.guard_loaders(stack)
                with self.assertRaisesRegex(ConsistencyError, "STALE_RELOAD"):
                    api.load_compiled_function()
                self.assertEqual(hook._loaded(), 1)
            self.assertIs(api.load_compiled_function, loader)
            loader.assert_not_called()
