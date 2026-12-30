import functools
import gc
import linecache
import os
from unittest import mock
import sys
import types
import unittest
import weakref
from dataclasses import replace

from vllm_ascend_hotswap.core import (
    AdapterCapabilities,
    ConsistencyError,
    ModulePatch,
    PatchIntent,
    StateCompatibility,
    TierDowngradeError,
    plan_patch,
    strict_rpc_ok,
)
from vllm_ascend_hotswap.core.binding import (
    CallCounters,
    HotBinder,
    compile_slot,
    rehome_globals,
    stage_module_patch,
)
from vllm_ascend_hotswap.core.cold_verify import cold_verify, controls, screen
from vllm_ascend_hotswap.core.graph_bank import GraphBankPool
from vllm_ascend_hotswap.core.protocol import WeightTensorDescriptor
from vllm_ascend_hotswap.core.types import BankState

SAME = StateCompatibility.IDENTICAL
CAPS = AdapterCapabilities("test", "FULL", "0", False, (1, 2), True)


def module(source):
    mod = types.ModuleType("hot_test")
    exec(source, vars(mod))
    return mod


def patch(a, b):
    return ModulePatch("hot_test", "model.py", a, b)


class Binding(unittest.TestCase):
    def test_globals_closures_descriptors_and_atomic_error(self):
        original = """X=1
def helper(): return X
def caller(): return helper()
class C:
    def m(self): return helper()
    @staticmethod
    def s(): return helper()
    @classmethod
    def c(cls): return helper()
    @property
    def p(self): return helper()
"""
        mod = module(original)
        obj = mod.C()
        first = original.replace("return helper()", "return helper()+10")
        undo1 = stage_module_patch(mod, patch(original, first)).activate()
        caller = mod.caller
        self.assertEqual(caller(), 11)
        undo2 = stage_module_patch(mod, patch(first, first.replace("X=1", "X=2"))).activate()
        self.assertIs(caller.__globals__, vars(mod))
        self.assertEqual((caller(), obj.m(), obj.s(), obj.c(), obj.p), (12,) * 5)
        before = vars(mod).copy()
        with self.assertRaises(NameError):
            stage_module_patch(mod, patch(first, first + "Y=unbound\n"))
        self.assertEqual(vars(mod), before)
        undo2()
        self.assertEqual(caller(), 11)
        undo1()
        self.assertEqual(obj.m(), 1)

    def test_shared_recursive_empty_cells_partial_and_triton(self):
        ns = {}
        exec(
            """import functools
def make():
    n=0
    def read(): return n+X
    def inc():
        nonlocal n
        n+=1
    def empty(): return y
    y=1
    del y
    return read,inc,empty
def recurse(n): return X if n==0 else recurse(n-1)
class JITFunction:
    def __init__(self,fn):
        self.fn=fn
        self.cache={'stale':1}
        self.best_config=1
class Autotuner(JITFunction): pass
""",
            ns,
        )
        live = {"X": 12}
        read, inc, empty = rehome_globals(ns["make"](), ns, live)
        self.assertIs(read.__closure__[0], inc.__closure__[0])
        inc()
        self.assertEqual(read(), 13)
        with self.assertRaises(ValueError):
            _ = empty.__closure__[0].cell_contents
        jit = ns["Autotuner"](ns["JITFunction"](ns["recurse"]))
        fresh = rehome_globals(jit, ns, live)
        self.assertEqual(fresh.fn.cache, {})
        self.assertIsNone(fresh.best_config)
        self.assertIs(fresh.fn.fn.__globals__, live)
        self.assertTrue(jit.fn.cache)
        live["recurse"] = fresh.fn.fn
        self.assertEqual(rehome_globals(functools.partial(ns["recurse"], 2), ns, live)(), 12)

    def test_deleted_members_and_masking(self):
        for member in (
            "def old(self): return 1",
            "@property\n    def old(self): return 1",
            "CONST=3",
            "class Nested: pass",
            "def old(cls): return 2",
        ):
            a = (
                "class Parent:\n    def old(self): pass\nclass C(Parent):\n    "
                + member
                + "\n    def f(self): return 2\n"
            )
            for b in (
                a.replace(member, "pass"),
                a.replace(member, "new=4").replace("return 2", "return 7"),
            ):
                intent = PatchIntent("Base", (patch(a, b),), state_compatibility=SAME)
                p = plan_patch(intent, CAPS)
                self.assertEqual(p.effective_tier, 4)
                self.assertTrue(p.deleted_members)
                with self.assertRaises(ConsistencyError) as result:
                    stage_module_patch(module(a), patch(a, b))
                self.assertTrue(result.exception.server_untouched and result.exception.needs_cold_restart)
        mod = module("class C:\n    x=1")
        mod.C.stale = 1
        with self.assertRaises(ConsistencyError):
            stage_module_patch(mod, patch("class C:\n    x=1", "class C:\n    x=2"))

    def test_no_downgrade_or_implicit_compatibility(self):
        edit = patch("def forward(): return 1", "def forward(): return 2")
        intent = PatchIntent("Base", (edit,), state_compatibility=SAME)
        self.assertEqual(plan_patch(intent, CAPS).effective_tier, 2)
        for opts in (dict(requested_recapture=False), dict(requested_tier="hot_fast")):
            with self.assertRaises(TierDowngradeError):
                plan_patch(replace(intent, **opts), CAPS)
        self.assertEqual(plan_patch(PatchIntent("Base"), CAPS).effective_tier, 4)
        self.assertEqual(plan_patch(replace(intent, requested_tier="tier3"), CAPS).effective_tier, 4)
        self.assertTrue(
            plan_patch(
                replace(intent, launch_updates={"num_speculative_tokens": 1}), CAPS
            ).requires_full_drain
        )

    def test_imperatives_rejected_before_exec(self):
        for stmt in (
            "stash.append(f)",
            "if True:\n    stash.append(f)",
            "if stash.append(f): pass",
            "try:\n    stash.append(f)\nexcept Exception: pass",
            "stash[0] = f",
            "assert not stash.append(f)",
        ):
            mod = module("def f(): return 1")
            mod.stash = []
            src = stmt + "\ndef f(): return 1"
            with self.subTest(stmt=stmt), self.assertRaisesRegex(ConsistencyError, "imperative") as error:
                stage_module_patch(mod, patch(src, src.replace("return 1", "return 2")))
            self.assertTrue(error.exception.server_untouched)
            self.assertEqual(mod.stash, [])
        stub = """from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from vllm_ascend import Stub
try:
    import optional_vllm_stub
except (ImportError, OSError):
    optional_vllm_stub = None
def f(): return 1
"""
        mod = module(stub)
        undo = stage_module_patch(mod, patch(stub, stub.replace("return 1", "return 2"))).activate()
        self.assertEqual(mod.f(), 2)
        undo()

    def test_initializer_escape_after_scan(self):
        for stmt in (
            "x = stash.append(f)",
            "class Holder:\n    x = stash.append(f)",
            "if enabled:\n    x = stash.append(f)",
        ):
            mod = module("def f(): return 1")
            mod.stash, mod.enabled = [], True
            src = stmt + "\ndef f(): return 1"
            with self.subTest(stmt=stmt), self.assertRaisesRegex(ConsistencyError, "ESCAPED") as error:
                stage_module_patch(mod, patch(src, src.replace("return 1", "return 2")))
            self.assertIs(error.exception.server_untouched, False)
            self.assertTrue(error.exception.needs_cold_restart)
            self.assertEqual(mod.stash, [mod.f])

    def test_initializer_mutates_then_raises(self):
        for stmt in ("x = mutate()", "if enabled:\n    x = mutate()", "class C:\n    x = mutate()"):
            mod = module("def f(): return 1")
            mod.enabled, mod.stash = True, []

            def mutate():
                mod.stash.append("changed")
                raise RuntimeError("initializer failed")

            mod.mutate = mutate
            src = stmt + "\ndef f(): return 1"
            with self.subTest(stmt=stmt):
                with self.assertRaisesRegex(ConsistencyError, "initializer failed") as error:
                    stage_module_patch(mod, patch(src, src.replace("return 1", "return 2")))
                self.assertIs(error.exception.server_untouched, False)
                self.assertEqual(mod.stash, ["changed"])

    def test_deferred_scan_rejects_new_heap_owner(self):
        mod = module("def f(): return 1")
        mod.stash = []
        dynamo = [mod.f]
        src = "x = stash.append(f)\ndef f(): return 1"
        with self.assertRaisesRegex(ConsistencyError, "ESCAPED") as error:
            stage_module_patch(mod, patch(src, src.replace("return 1", "return 2")), deferred_checks=[])
        self.assertIs(error.exception.server_untouched, False)
        self.assertEqual(mod.stash, dynamo)

    def test_initializer_changed_bindings(self):
        for action in ("other.alias = f", "live.f = lambda: 3"):
            mod = module("def f(): return 1")
            mod.live = mod
            mod.other = types.ModuleType("other")
            exec("def mutate(): " + action, vars(mod))
            src = "x = mutate()\ndef f(): return 1"
            with (
                self.subTest(action=action),
                self.assertRaisesRegex(ConsistencyError, "ESCAPED") as error,
            ):
                stage_module_patch(
                    mod,
                    patch(src, src.replace("return 1", "return 2")),
                    engine_modules=[mod.other],
                    rebind_module_aliases=True,
                )
            self.assertIs(error.exception.server_untouched, False)

    def test_escapes(self):
        a = "def f(): return 1\nclass C:\n    def m(self): return 1\n"
        mod = module(a)

        def capture(fn):
            return lambda: fn()

        for val in (mod.f, functools.partial(mod.f), mod.C().m, capture(mod.f), {1: mod.f}):
            other = types.ModuleType("other")
            other.alias = val
            with self.assertRaisesRegex(ConsistencyError, "ESCAPED"):
                stage_module_patch(mod, patch(a, a.replace("1", "2")), engine_modules=[other])
            with self.assertRaisesRegex(ConsistencyError, "ESCAPED"):
                stage_module_patch(
                    mod,
                    patch(a, a.replace("1", "2")),
                    instances=[types.SimpleNamespace(_forward_hooks=val)],
                )
        cached = "from functools import cached_property\nclass C:\n    @cached_property\n    def x(self): return 1"
        with self.assertRaisesRegex(ConsistencyError, "ESCAPED"):
            stage_module_patch(module(cached), patch(cached, cached.replace("1", "2")))

    def test_counter_windows_freeze_and_overlapping_l1(self):
        a = "class C:\n    def forward_oot(self): return 1"
        mod = module(a)
        inst = mod.C()
        inst._forward_method = inst.forward_oot
        stats = CallCounters(lambda: True)
        staged = stage_module_patch(mod, patch(a, a.replace("1", "2")), instances=[inst], counters=stats)
        binder = HotBinder()
        binder.prepare("a", [staged])
        binder.activate("a")
        with self.assertRaisesRegex(ConsistencyError, "transaction_already_pending"):
            binder.prepare("b", [])
        self.assertEqual(inst._forward_method(), 2)
        self.assertFalse(stats.infer_call_counts)
        stats.capturing = lambda: False
        inst._forward_method()
        stats.capturing = lambda: (_ for _ in ()).throw(RuntimeError())
        inst._forward_method()
        self.assertTrue(stats.stream_state_unknown)
        self.assertEqual(list(stats.capture_call_counts.values()), [1])
        stats.freeze_stats()
        self.assertFalse(getattr(inst._forward_method, "_hybridrsi_counted", False))
        inst._forward_method()
        self.assertEqual(list(stats.eager_call_counts.values()), [1])
        binder.finish("a", False)
        self.assertEqual(inst._forward_method(), 1)

    def test_guard_preserves_worker_stamps_and_rejects_real_deletions(self):
        class CustomOp:
            @classmethod
            def register(cls, *args, **kwargs):
                raise AssertionError("registry mutation")

            register_oot = register

        registry = types.SimpleNamespace(CustomOp=CustomOp)
        body = "class Norm:\n    def forward(self): return 1\n"
        with mock.patch.dict(sys.modules, {"vllm.model_executor.custom_op": registry}):
            for form in (
                "register_oot",
                "register_oot()",
                'register("rms_norm")',
                'register_oot(name="rms_norm")',
            ):
                with self.subTest(form=form):
                    mod = module(body)
                    mod.Norm.name = "rms_norm"
                    source = (
                        "from vllm.model_executor.custom_op import CustomOp\n@CustomOp."
                        + form
                        + "\n"
                        + body
                        + "stamp = Norm.name\n"
                    )
                    undo = stage_module_patch(
                        mod, patch(source, source.replace("return 1", "return 2"))
                    ).activate()
                    self.assertEqual((mod.Norm.name, mod.Norm().forward()), ("rms_norm", 2))
                    undo()
                    self.assertEqual(mod.Norm().forward(), 1)
        mod = module(body)
        mod.Norm.name = "worker"
        stage_module_patch(mod, patch(body, body.replace("1", "2")))
        for value in (lambda: None, property(lambda self: "x")):
            mod.Norm.name = value
            with self.assertRaises(ConsistencyError):
                stage_module_patch(mod, patch(body, body.replace("1", "2")))
        original = body + "    name = 'explicit'\n"
        with self.assertRaises(ConsistencyError):
            stage_module_patch(module(original), patch(original, body))

    def test_registration_guards_and_descriptor_counts(self):
        class CustomOp:
            @classmethod
            def register(cls, *args, **kwargs):
                raise AssertionError("already registered")

            register_oot = register

        class PluggableLayer(CustomOp):
            register = vars(CustomOp)["register"]
            register_oot = register

        decorators = vars(CustomOp)["register"], vars(PluggableLayer)["register_oot"]
        registry = types.SimpleNamespace(CustomOp=CustomOp, PluggableLayer=PluggableLayer)
        methods = """class C:
    @staticmethod
    def s(): return 1
    @classmethod
    def c(cls): return 1
    @property
    def p(self): return 1
"""
        prefix = """from vllm.model_executor.custom_op import CustomOp, PluggableLayer
@CustomOp.register("name")
@CustomOp.register_oot
@PluggableLayer.register(name="name")
@PluggableLayer.register_oot()
"""
        mod = module(methods)
        original = prefix + methods
        stats = CallCounters()
        with mock.patch.dict(sys.modules, {"vllm.model_executor.custom_op": registry}):
            undo = stage_module_patch(
                mod, patch(original, original.replace("1", "2")), counters=stats
            ).activate()
            self.assertEqual((mod.C.s(), mod.C.c(), mod.C().p), (2, 2, 2))
            self.assertEqual(stats.infer_call_counts, {"hot_test.C." + k: 1 for k in "scp"})
            stats.freeze_stats()
            self.assertEqual((mod.C.s(), mod.C.c(), mod.C().p), (2, 2, 2))
            self.assertEqual(sum(stats.infer_call_counts.values()), 3)
            undo()
            self.assertEqual(mod.C().p, 1)
            with self.assertRaises(NameError):
                bad = original.replace('register("name")', "register(missing)")
                stage_module_patch(mod, patch(bad, bad.replace("1", "2")))
        self.assertEqual(decorators, (vars(CustomOp)["register"], vars(PluggableLayer)["register_oot"]))

    def test_compiled_unknown_graph_edits_require_explicit_opacity(self):
        from vllm_ascend_hotswap.core import CompiledOpBypassError

        caps = replace(CAPS, compilation_mode="3")
        edit = patch("def unlisted(): return 1", "def unlisted(): return 2")
        change = PatchIntent("Base", (edit,), state_compatibility=SAME)
        with self.assertRaises(CompiledOpBypassError):
            plan_patch(change, caps)
        native = replace(caps, supports_compiler_invalidation=True)
        self.assertTrue(plan_patch(change, native).requires_compiler_invalidation)
        opaque = replace(caps, opaque_ops=("hot_test.unlisted",))
        self.assertFalse(plan_patch(change, opaque).requires_compiler_invalidation)
        with self.assertRaises(CompiledOpBypassError):
            plan_patch(replace(change, slots={"other@1": "pass"}), opaque)
        policy = replace(change, modules=(replace(edit, rel_path="v1/sample/sampler.py"),))
        self.assertEqual(plan_patch(policy, caps).effective_tier, 1)

    def test_only_committed_inverse_may_delete_helpers(self):
        from vllm_ascend_hotswap.core.tiering import reverse_intent
        from vllm_ascend_hotswap.core.types import digest, canonical
        import json

        old = "class C:\n    def run(self): return 1"
        new = "class C:\n    def helper(self): return 2\n    def run(self): return self.helper()"
        change = PatchIntent("Base", (patch(old, new),), state_compatibility=SAME)
        body = json.loads(canonical(dict(intent=change, slots={})))
        reverse = reverse_intent(digest(body), body)
        self.assertEqual(plan_patch(reverse, CAPS).effective_tier, 4)
        plan = plan_patch(reverse, CAPS, rollback_of=body)
        self.assertEqual(plan.effective_tier, 2)
        self.assertEqual(plan.deleted_members, ("hot_test.C.helper",))
        with self.assertRaises(ConsistencyError):
            plan_patch(replace(reverse, modules=(patch(new, "class C: pass"),)), CAPS, rollback_of=body)
        with self.assertRaises(ConsistencyError):
            plan_patch(reverse, CAPS, rollback_of=dict(body, slots={"bad": "pass"}))
        mod = module(new)
        undo = stage_module_patch(mod, reverse.modules[0], allowed_deletions=("C.helper",)).activate()
        self.assertFalse(hasattr(mod.C, "helper"))
        self.assertEqual(mod.C().run(), 1)
        undo()
        self.assertEqual(mod.C().run(), 2)

    def test_strict_ack(self):
        for x in (1, {}, None, False, "yes", {"ok": 1}, {"ok": False}, {"ok": True, "error": "failed"}):
            self.assertFalse(strict_rpc_ok(x))
        for x in (True, {"ok": True}, {"ok": True, "error": None}):
            self.assertTrue(strict_rpc_ok(x))


class Graph:
    def __init__(self):
        self.dead = False

    def reset(self):
        if self.dead:
            raise AssertionError("double reset")
        self.dead = True

    def replay(self):
        if self.dead:
            raise AssertionError("freed graph")
        return 42


class Lifecycle(unittest.TestCase):
    def test_leases_eviction_abort_and_prewarm(self):
        with self.assertRaises(ValueError):
            GraphBankPool("Base", 1)
        pool = GraphBankPool("Base")
        pool.begin("b", "Base")
        pool.validate("b", {1: Graph(), 2: Graph()}, Graph())
        pool.commit("b", "Base")
        refs = []
        for i in range(10):
            key = str(i)
            pool.begin(key, key)
            a, b = Graph(), Graph()
            refs.append((weakref.ref(a), weakref.ref(b)))
            pool.validate(key, {1: a}, b, share_from="Base")
            pool.commit(key, key)
            pool.commit("restore", "Base")
            self.assertLessEqual(len(pool.graphs), 4)
            self.assertEqual(pool.committed_banks[key].descriptors[2].graph.replay(), 42)
        gc.collect()
        self.assertTrue(all(x() is y() is None for x, y in refs[:-2]))
        initial = pool.inventory()
        pool.begin("fail", "bad")
        failed = Graph()
        pool.validate("fail", {1: failed}, Graph(), share_from="Base")
        pool.abort("fail")
        self.assertEqual(initial, pool.inventory())
        self.assertTrue(failed.dead)
        pool.begin("pre", "new")
        pool.validate("pre", {1: Graph()}, Graph(), share_from="Base")
        pool.abort("pre", preserve_prewarm=True)
        self.assertEqual(pool.select("other", "new").state, BankState.PREWARMED)

    def test_rollback_victim_is_deferred_and_protects_prewarm_and_baseline(self):
        self.assertTrue(CAPS.evict_on_rollback)
        pool = GraphBankPool("Base", 3)
        for version in ("Base", "candidate", "warm"):
            pool.begin(version, version)
            pool.validate(version, {1: Graph()}, object())
            pool.commit(version, version, prewarm=version == "warm")
        candidate = pool.committed_banks["candidate"]
        initial = pool.inventory()
        pool.select("rollback", "Base")
        pool.abort("rollback")
        self.assertEqual(pool.inventory(), initial)
        for protected in ("Base", "warm", "candidate"):
            self.assertIsNone(pool.commit("noop", "candidate", evict_version=protected))
            self.assertEqual(pool.inventory(), initial)
        self.assertEqual(pool.commit("rollback", "Base", evict_version="candidate"), "candidate")
        self.assertEqual(candidate.state, BankState.RETIRED)
        self.assertEqual(pool.committed_banks["warm"].state, BankState.PREWARMED)
        self.assertEqual(set(pool.committed_banks), {"Base", "warm"})

    def test_logit_mutation_and_nonfinite_outputs_do_not_prove_parity(self):
        from vllm_ascend_hotswap.core.types import ProbeOutcome
        from vllm_ascend_hotswap.core.witness import parity

        probe = ProbeOutcome("golden", 1, ((1,),), "same", "same", True, 1.0, max_abs_logit_diff=0)
        self.assertTrue(parity([probe]))
        self.assertFalse(parity([replace(probe, max_abs_logit_diff=1e-12)]))
        self.assertFalse(parity([replace(probe, nonfinite_count=1)]))

    def test_evict_fewest_private_leases_then_oldest(self):
        pool = GraphBankPool("Base", 3)

        def publish(name, partial=False):
            pool.begin(name, name)
            graphs = {1: Graph()} if partial else {1: Graph(), 2: Graph()}
            pool.validate(name, graphs, object(), share_from="Base" if partial else None)
            return pool.commit(name, name)

        publish("Base")
        publish("GB07")
        pool.commit("restore", "Base")
        publish("GB08", partial=True)
        shared = pool.committed_banks["GB08"].descriptors[2]
        self.assertEqual(shared.refs, 2)
        self.assertEqual(publish("A"), "GB08")
        self.assertEqual(shared.refs, 1)
        self.assertEqual(shared.graph.replay(), 42)
        self.assertEqual(publish("B"), "GB07")
        self.assertEqual(publish("C"), "A")
        self.assertEqual(set(pool.inventory()), {"Base", "B", "C"})

    def test_trim_even_without_retiring_device_pool(self):
        from vllm_ascend_hotswap.core import graph_bank

        pool = GraphBankPool("Base")
        with (
            mock.patch.object(graph_bank.gc, "collect") as collect,
            mock.patch.object(graph_bank, "_malloc_trim") as trim,
        ):
            pool.begin("empty", "A")
            pool.abort("empty")
            collect.assert_called_once_with()
            trim.assert_called_once_with()
        with mock.patch("ctypes.CDLL") as load, mock.patch.object(graph_bank, "_LIBC") as libc:
            graph_bank._malloc_trim()
            graph_bank._malloc_trim()
            load.assert_not_called()
            self.assertEqual(libc.malloc_trim.call_args_list, [mock.call(0), mock.call(0)])
        with mock.patch.object(graph_bank, "_LIBC", None):
            graph_bank._malloc_trim()

    def test_two_committed_banks_pin_baseline_and_promote_only_with_room(self):
        self.assertEqual(replace(CAPS, max_banks=2).eviction_policy, "deferred_on_commit")
        for invalid in (1, True, 2.0):
            with self.assertRaises(ValueError):
                replace(CAPS, max_banks=invalid)
            with self.assertRaises(ValueError):
                GraphBankPool("Base", invalid)
        pool = GraphBankPool("Base", 2)

        def stage(key):
            pool.begin(key, key)
            return pool.validate(key, {1: Graph()}, object())

        base = stage("Base")
        pool.commit("Base", "Base")
        old = stage("A")
        pool.commit("A", "A")
        before = pool.inventory()
        staged = stage("B")
        self.assertEqual(pool.inventory(), before)
        with self.assertRaisesRegex(ConsistencyError, "no unpinned"):
            pool.abort("B", preserve_prewarm=True)
        self.assertEqual(pool.inventory(), before)
        self.assertIs(pool.staged_banks["B"], staged)
        pool.abort("B")
        self.assertEqual(pool.inventory(), before)
        self.assertEqual(staged.state, BankState.ABORTED)
        stage("C")
        self.assertEqual(pool.commit("C", "C"), "A")
        self.assertEqual(old.state, BankState.RETIRED)
        self.assertIs(pool.committed_banks["Base"], base)
        pool.commit("rollback", "Base")
        warm = stage("D")
        self.assertEqual(pool.abort("D", preserve_prewarm=True), "C")
        self.assertEqual(warm.state, BankState.PREWARMED)
        self.assertEqual(pool.active, "Base")
        self.assertEqual(set(pool.committed_banks), {"Base", "D"})

    def test_native_teardown_waits_for_last_owner_and_clears_slotted_params(self):
        class Params:
            __slots__ = ("events", "handles", "workspaces", "attn_params")

            def __init__(self):
                for name in self.__slots__:
                    setattr(self, name, {1: object()})

        def wrapper():
            return types.SimpleNamespace(
                tasks=[1], provider_sizes={1: 1}, capture_resources=[1], reset=mock.Mock()
            )

        graph = wrapper()
        inner = graph.graph = wrapper()
        manager = types.SimpleNamespace(graphs={1: graph}, release_graphs=mock.Mock())
        params = Params()
        pool = GraphBankPool("Base")
        pool.begin("base", "Base")
        bank = pool.validate("base", manager.graphs, object(), manager=manager, params=params)
        pool.commit("base", "Base")
        partial = types.SimpleNamespace(graphs={1: graph, 2: Graph()}, release_graphs=mock.Mock())
        pool.begin("partial", "A")
        pool.validate(
            "partial",
            {2: partial.graphs[2]},
            object(),
            manager=partial,
            params=Params(),
            share_from="Base",
        ).params.events = params.events
        pool.abort("partial")
        partial.release_graphs.assert_not_called()
        self.assertTrue(params.events)
        graph.reset.assert_not_called()
        inner.reset.assert_not_called()

        def check_resources():
            for owner in (graph, inner):
                self.assertFalse(owner.tasks or owner.provider_sizes or owner.capture_resources)

        graph.reset.side_effect = inner.reset.side_effect = check_resources
        pool.release_bank(bank)
        graph.reset.assert_called_once()
        inner.reset.assert_called_once()
        manager.release_graphs.assert_called_once()
        self.assertTrue(all(not getattr(params, name) for name in params.__slots__))

    def test_last_lease_resets_inner_graph_and_releases_resources(self):
        device = mock.Mock()
        pool = GraphBankPool("Base", device=device)
        pool.begin("empty", "invalid")
        pool.abort("empty")
        graph = types.SimpleNamespace(
            graph=mock.Mock(), tasks=[1], capture_resources={"key": 1}, provider_sizes={1: 128}
        )
        pool.begin("base", "Base")
        base = pool.validate("base", {1: graph}, object())
        pool.commit("base", "Base")
        pool.begin("partial", "A")
        pool.validate("partial", {2: Graph()}, object(), share_from="Base")
        pool.abort("partial")
        graph.graph.reset.assert_not_called()
        self.assertTrue(graph.tasks)
        graph.graph.reset.side_effect = lambda: self.assertFalse(
            graph.tasks or graph.capture_resources or graph.provider_sizes
        )
        inner = graph.graph
        pool.release_bank(base)
        inner.reset.assert_called_once()
        self.assertIsNone(graph.graph)
        self.assertFalse(graph.tasks or graph.capture_resources or graph.provider_sizes)
        self.assertFalse(pool.graphs or pool.pools)

    def test_bounded_sources(self):
        old = set(linecache.cache)
        mod = module("X=0")
        for i in range(100):
            compile_slot(f"x={i}")
            stage_module_patch(mod, patch(f"X={i}", f"X={i + 1}")).activate()
        self.assertEqual(compile_slot.cache_info().currsize, 64)
        self.assertFalse([k for k in linecache.cache.keys() - old if "hot_sources" in k])

    def test_layout(self):
        descriptor = WeightTensorDescriptor("w", (32,), "bf16", 0, 0, 1024, 64, 0)
        for change in (
            dict(stride=(2,)),
            dict(content_digest="other"),
            dict(quant_group=32),
            dict(scale_layout="FP4"),
        ):
            self.assertFalse(descriptor.compatible(replace(descriptor, **change)))
        self.assertTrue(descriptor.compatible(replace(descriptor, slab_base=2048)))
        self.assertFalse(descriptor.compatible(replace(descriptor, nz_format=50)))

    def test_cold_controls(self):
        if __package__:
            from .test_replays import reports
        else:
            from test_replays import reports

        pairs = reports() + reports()[:2]
        for i, pair in enumerate(pairs):
            for j, r in enumerate(pair):
                r.update(rep=i, process_key=f"cold-{i}-{j}")
                r["results"][0].update(
                    tput=100,
                    step_ms=[1.0] * 16,
                    step_count=16,
                    timing_source="device_event",
                    nonfinite_count=0,
                    token_ids=[[1] * 16] * 16,
                    top20=[[[(k, -float(k + 1)) for k in range(20)]] * 16] * 16,
                )
        a, b = pairs[0]
        check = controls(a, a, b, a, b)
        self.assertNotIn("accepted", screen(pairs))
        self.assertTrue(cold_verify(pairs, check)["accepted"])
        self.assertTrue(controls(a, a, b, b, b)["baseline_polluted"])
        self.assertFalse(cold_verify(pairs, controls(a, a, b, b, b))["accepted"])


class CompilerAndMemory(unittest.TestCase):
    def test_native_hook_invalidates_wrapper_and_disk_key(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        from vllm_ascend_hotswap.adapters.vllm_ascend import NativeCompilerCacheHook

        class Wrapper(types.SimpleNamespace):
            pass

        wrapper = Wrapper(aot_compiled_fn="old", _compiled_callable="old")
        config = types.SimpleNamespace(mode=3, cache_dir="/cache")
        model = types.SimpleNamespace(modules=lambda: [wrapper])
        runner = types.SimpleNamespace(
            get_model=lambda: model,
            vllm_config=types.SimpleNamespace(compilation_config=config),
            _dummy_run=Mock(),
        )
        counters = {"stats": {"unique_graphs": 0}, "graph_break": {}}
        seen = []
        reset = Mock(side_effect=lambda model: seen.append(config.cache_dir))
        clear = Mock(side_effect=counters.clear)
        runner._dummy_run.side_effect = lambda n: counters.update(stats={"unique_graphs": 2})
        torch = types.SimpleNamespace(
            _dynamo=types.SimpleNamespace(utils=types.SimpleNamespace(counters=counters), reset=clear),
            npu=types.SimpleNamespace(synchronize=Mock()),
        )
        modules = {
            "torch": torch,
            "vllm.envs": types.SimpleNamespace(),
            "vllm.compilation.counter": types.SimpleNamespace(
                compilation_counter=types.SimpleNamespace(num_aot_artifacts_loaded=0)
            ),
            "vllm.compilation.wrapper": types.SimpleNamespace(
                TorchCompileWithNoGuardsWrapper=Wrapper, reset_compile_wrapper=reset
            ),
            "vllm.config": types.SimpleNamespace(set_current_vllm_config=lambda _: nullcontext()),
        }
        fx = {"regions": {"op": "base"}}
        hook = NativeCompilerCacheHook(runner, lambda: fx, ["SiluAndMul"])
        with patch.dict(sys.modules, modules):
            keys = []
            for source in ("mul .99", "mul .98"):
                counters["stats"]["unique_graphs"] = 100
                before = hook.fingerprint_regions()
                keys.append(hook.invalidate_regions([source], ["SiluAndMul"])["cache_dir"])
                fx["regions"]["op"] = source
                valid, witness = hook.verify_recompiled(before)
                self.assertTrue(valid)
                self.assertEqual(witness.dynamo_unique_graphs_delta, 2)
                self.assertEqual(seen, ["/cache"] * len(keys))
                reset.assert_called_with(wrapper)
                self.assertIsNone(wrapper.aot_compiled_fn)
                hook.restore()
                self.assertEqual((wrapper.aot_compiled_fn, config.cache_dir), ("old", "/cache"))
            self.assertNotEqual(*keys)
            self.assertEqual(
                (reset.call_count, clear.call_count, runner._dummy_run.call_count), (2, 2, 2)
            )

    def test_empty_cache_root(self):
        from vllm_ascend_hotswap.adapters.vllm_ascend import NativeCompilerCacheHook

        runner = mock.Mock()
        runner.vllm_config.compilation_config.cache_dir = ""
        with mock.patch.dict(os.environ, VLLM_CACHE_ROOT="/test-cache"):
            self.assertEqual(str(NativeCompilerCacheHook(runner, None, ()).root), "/test-cache")
        with mock.patch.dict(os.environ, VLLM_CACHE_ROOT=""):
            self.assertNotEqual(str(NativeCompilerCacheHook(runner, None, ()).root), os.getcwd())

    def test_turbo_layout_mismatch_is_clean_rebuild(self):
        from unittest.mock import Mock
        from vllm_ascend_hotswap.adapters.vllm_ascend import TurboCaMemGenerationHook

        backend = Mock()
        tensor = WeightTensorDescriptor("w", (64,), "bf16", 0, 0, 4096, 128, 1)
        hook = TurboCaMemGenerationHook(backend)
        backend.describe_weights.return_value = [tensor]
        hook.stage_generation({}, [tensor])
        self.assertEqual(backend.stage.call_args.kwargs["shared_weights"], {"w": tensor})
        hook.stage_generation({}, [replace(tensor, nz_format=50)])
        self.assertIsNone(backend.stage.call_args.kwargs["shared_weights"])
        self.assertTrue(backend.stage.call_args.kwargs["isolated_state"])


if __name__ == "__main__":
    unittest.main()
