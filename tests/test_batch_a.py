"""CPU regressions for the frozen Wave 1 and trial verification contracts."""

from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
import subprocess
import sys
from pathlib import PurePath
import re
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import typing
import unittest
from unittest.mock import patch
import weakref

from vllm_ascend_hotswap.adapters import hsb_bridge as bridge, vllm_ascend as va
from vllm_ascend_hotswap.adapters.compiler_bank import executable
from vllm_ascend_hotswap.adapters.fingerprint import Semantic
from vllm_ascend_hotswap.adapters.hooks import observe
from vllm_ascend_hotswap.core.cold_verify import greedy_matches
from vllm_ascend_hotswap.core.graph_bank import GraphBankKey, descriptor_key
from vllm_ascend_hotswap.core.types import ConsistencyError, RecoveryRequired, digest
from vllm_ascend_hotswap.core.witness import bucket_proof

if __package__:
    from . import test_v2 as fixtures, test_wave1 as wave1
else:
    import test_v2 as fixtures
    import test_wave1 as wave1


class StructuralIdentity(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "requires CPU PyTorch")
    def test_compiled_module_resident_closure(self):
        subprocess.run([sys.executable, "-c", """
import torch
from vllm_ascend_hotswap.adapters.compiler_bank import executable
settings = {"bias": 0}
def run():
    scale = 1
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
        def forward(self, x):
            return x * self.weight * scale + settings["bias"]
    model = Model()
    fn = torch.compile(model.forward, backend="eager")
    rows = [{"_compiled_callable": fn, "weight": model.weight}]
    x = torch.ones(2)
    assert torch.equal(fn(x), x)
    before = executable(rows)
    torch._dynamo.reset()
    candidate = torch.compile(Model().forward, backend="eager")
    assert torch.equal(candidate(x), x)
    assert executable(rows) == before
    assert torch.equal(fn(x), x) and executable(rows) == before
    settings["bias"] = 1
    assert executable(rows) != before
    settings["bias"] = 0
    assert executable(rows) == before
    scale = 5
    assert executable(rows) != before and torch.equal(fn(x), 5*x)
    current = executable(rows)
    model.weight.data = model.weight.detach().clone()
    assert executable(rows) != current
run()
"""], check=True)

    def test_callable_and_nested_mutable_globals(self):
        env = {"settings": {"scale": [1], "labels": {1}}}
        exec("class Op:\n def __call__(self): return settings, self.bias", env)
        op = env["Op"]()
        op.bias = 1
        rows = [{"aot_compiled_fn": op}]
        env["settings"]["cycle"] = rows
        for mutate in (lambda: setattr(op, "bias", 5),
                       lambda: env["settings"]["labels"].add(5),
                       lambda: env["settings"]["scale"].append(5),
                       lambda: env["settings"].update(new=5),
                       lambda: setattr(type(op), "__call__", lambda self: 5)):
            before = executable(rows)
            self.assertEqual(before, executable(rows))
            mutate()
            self.assertNotEqual(before, executable(rows))


    def test_typing_and_stdlib(self):
        def hint(bound):
            return typing.Annotated[list[typing.TypeVar("T", bound=bound)], object()]

        self.assertEqual(Semantic()(hint(int)), Semantic()(hint(int)))
        self.assertNotEqual(Semantic()(hint(int)), Semantic()(hint(str)))
        self.assertNotRegex(str(Semantic()(hint(int))), r"0x[0-9a-fA-F]+")
        sentinel = type("Unknown", (), {"__module__": "inspect", "__slots__": ()})()
        with self.assertRaises(ConsistencyError):
            Semantic()(sentinel)

    def test_temp_paths(self):
        paths = [
            PurePath(root, run, "cache", "op.py")
            for root, run in (
                (tempfile.gettempdir(), "tmpxyz"),
                ("/tmp", "tmp123"),
                ("/private/tmp", "tmp456"),
                ("/var/folders/ab/user/T", "tmp789"),
            )
        ]
        self.assertEqual(len({digest(Semantic()(p)) for p in paths}), 1)
        self.assertNotEqual(Semantic()(paths[0]), Semantic()(paths[0].with_name("other.py")))
        self.assertNotEqual(Semantic()(PurePath("/weights/a")), Semantic()(PurePath("/weights/b")))

    def test_proxy_and_weakref_cycles(self):
        class Box:
            pass

        def graph():
            data = {}
            proxy = MappingProxyType(data)
            data["recursive"] = proxy
            box = Box()
            box.ref = weakref.ref(box)
            return Semantic()([proxy, box.ref])

        self.assertEqual(digest(graph()), digest(graph()))

    def test_set_alias(self):
        shared = {1, 2}
        self.assertNotEqual(Semantic()([shared, shared]), Semantic()([{1, 2}, {1, 2}]))

    def test_regex_bytes(self):
        self.assertNotEqual(digest(Semantic()(re.compile(b"x"))), digest(Semantic()(re.compile("x"))))

    def test_unsorted_greedy(self):
        row = [(k, -float(k)) for k in range(20, 0, -1)]
        self.assertTrue(greedy_matches([[1]], [[row]]))
        self.assertFalse(greedy_matches([[20]], [[row]]))

    def test_empty_cell_and_recursive_globals(self):
        x = 1

        def read():
            return x

        del read.__closure__[0].cell_contents
        self.assertEqual(executable([{"f": read}]), executable([{"f": read}]))
        x = read.__closure__[0]
        self.assertEqual(executable([{"f": read}]), executable([{"f": read}]))
        env = {"values": [1]}
        exec("def f(): return values, f", env)
        rows = [{"f": env["f"]}]
        before = executable(rows)
        env["values"][0] = 5
        self.assertNotEqual(before, executable(rows))


class DescriptorFallback(unittest.TestCase):
    def test_ngram_window_rejects_active_and_mixed_request_counts(self):
        w=object.__new__(va.VllmWorker)
        w._active_tx_id="tx"
        w.activated=w.verify_stack=True
        w.excluded_probe=None
        w.capture_window=False
        w.excluded_probe_calls=Counter()
        w.python_calls=0
        w.caps=NS(captured_buckets=(2,4,6))
        w.plan=NS(excluded_descriptors=("k1","k3","other"),
                  descriptors={"k1":[2,2],"k3":[6,2],"other":[4,4],"active":[6,6]})
        for group in ((),("k1","active"),("other","k3"),("unknown",)):
            with self.assertRaises(ConsistencyError):
                w.set_excluded_probe("tx",group)
        with self.assertRaises(ConsistencyError):
            va.excluded_window(dict(excluded_descriptor="k1",excluded_probe=["k3"]))
        with patch.object(va,"_decode_only",return_value=True):
            for group in (("k1","k3"),{"k1","k3"},["k1","k3"]):
                w.set_excluded_probe("tx",group)
                for key in ("k1","k3","active"):
                    w.decode_descriptor=key
                    w.wrap(lambda:NS(shape=w.plan.descriptors[key]))()
                w.set_excluded_probe("tx",None)
        self.assertEqual(w.excluded_probe_calls,{"k1":3,"k3":3})
        self.assertEqual(w.python_calls,3)

    def test_shared_token_count(self):
        from types import ModuleType
        import sys

        active = GraphBankKey("FULL", 6, 6, 1)
        excluded = GraphBankKey("FULL", 6, 2, 3)
        a, b = map(descriptor_key, (active, excluded))
        plan = NS(
            descriptors={a: [6, 6], b: [6, 2]},
            affected_buckets=(6,),
            excluded_descriptors=(b,),
            min_replays=2,
            affected_slots=(),
            executable_targets=("attention",),
        )
        owner = NS(forward=lambda: NS(shape=(6, 8)))
        # The negative request has no graph to dispatch. The active one
        # returns a precise capture descriptor with the same token count.
        manager = NS(run_fullgraph=lambda d: None, dispatch=lambda n, t, u: active if n == 6 else None)
        w = object.__new__(va.VllmWorker)
        vars(w).update(
            bank=NS(manager=manager),
            plan=plan,
            attention=lambda: owner,
            caps=NS(captured_buckets=(6,)),
            python_calls=0,
            capture_window=False,
            activated=True,
            _active_tx_id="t",
            excluded_probe_calls=Counter(),
            replays=0,
            bucket_replays=Counter(),
        )
        with patch.dict(sys.modules, torch=NS(npu=ModuleType("npu"))):
            w.verify_stack = observe(w)
        self.addCleanup(w.verify_stack.close)

        def sample():
            return NS(
                graph_replays=w.replays,
                decode_python_calls=w.python_calls,
                excluded_probe_calls=dict(w.excluded_probe_calls),
                bucket_replays=dict(w.bucket_replays),
                descriptor_graphs={a: 1, b: 2},
                symbol_bucket_tags={},
                markerless=False,
                symbol_bucket_markers={"attention": {a: w.replays, b: 0}},
                decode_shapes=w.decode_shapes,
            )

        before = sample()
        for _ in range(2):
            manager.run_fullgraph(active)
        probe = NS(probe_id="negative", excluded_descriptor=b, parity_ok=True, token_ids=((1, 2),) * 2)
        w.set_excluded_probe("t", b)
        manager.dispatch(2, 6, 3)
        owner.forward()
        self.assertEqual(w.excluded_probe_calls, {b: 1})
        self.assertEqual(w.bucket_replays[b], 0)
        self.assertTrue(bucket_proof(plan, before, sample(), [probe]))
        manager.dispatch(6, 6, 1)
        owner.forward()
        self.assertEqual(w.python_calls, 1)
        self.assertFalse(bucket_proof(plan, before, sample(), [probe]))
        w.set_excluded_probe("t", None)
        manager.dispatch(2, 6, 3)
        owner.forward()
        self.assertEqual(w.python_calls, 2)


class Transactions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.f = f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.stack.close)
        self.addCleanup(f.tx.close)
        self.tx, self.intent = f.tx, f.intent

    async def test_mutated_snapshot_closure(self):
        wave1.Transactions.compiled(self)
        value = 1

        def compiled():
            return value

        self.wrapper._compiled_callable = compiled
        warm = await self.tx.prewarm(self.intent)
        bank = self.worker.banks.committed_banks[warm.staged_version]
        snap = bank.compiler_snapshot
        self.worker.snapshots.validate(self.worker, bank, snap.code_sha256)
        self.assertEqual(compiled(), 1)
        value = 5
        self.assertEqual(compiled(), 5)
        self.assertNotEqual(snap.artifact_sha256, executable(snap.attributes))
        with self.assertRaisesRegex(ConsistencyError, "compiler snapshot mismatch"):
            self.worker.snapshots.validate(self.worker, bank, snap.code_sha256)

    async def test_trial_retention_and_abort(self):
        for i in range(5):
            await self.tx.stage(self.intent, tx_id=str(i))
            result = await self.tx.abort(str(i))
            self.assertTrue(result["restored"]["ok"])
            self.assertEqual(result["restored"]["verdict"], "RESTORE_VERIFIED")
        await self.tx.stage(self.intent, tx_id="open")
        with self.tx.db:
            for state in ("PREPARING", "MATERIALIZED", "VERIFIED_TRIAL"):
                self.tx._write_trial(state, state=state)
        self.tx._reclaim_database()
        self.assertEqual(
            {r[0] for r in self.tx.db.execute("SELECT tx FROM trials")},
            {"2", "3", "4", "open", "PREPARING", "MATERIALIZED", "VERIFIED_TRIAL"},
        )
        await self.tx.abort("open")
        self.assertFalse(self.tx._record("2"))

    async def test_abort_rejects_substituted_reference(self):
        row = await self.tx.stage(self.intent, restore_probes=[dict(id="p", expected_digest=digest([[5]]))])
        with self.assertRaises(RecoveryRequired):
            await self.tx.abort(row["tx_id"])
        self.assertTrue(self.tx.recovery_required)

    async def test_abort_recomputes_numeric_evidence(self):
        row = await self.tx.stage(self.intent)
        witness = self.tx._witness

        async def corrupt(*args, **kwargs):
            report = await witness(*args, **kwargs)
            p = report.probes[-1]
            return replace(report, probes=(*report.probes[:-1], replace(p, expected_top20=())))

        with patch.object(self.tx, "_witness", corrupt), self.assertRaises(RecoveryRequired):
            await self.tx.abort(row["tx_id"])
        self.assertTrue(self.tx.recovery_required)

    async def gb08(self, drift, reason="Top-20 drift"):
        f, link = self.f, self.f.link
        second = replace(fixtures.DESC, num_tokens=2)
        f.boot.graphs[second] = fixtures.Graph()
        f.boot.capture_sizes.append(2)
        f.boot._capture_descs["FULL"].append(second)
        f.w = f.worker()
        link.workers = [f.w]
        link.last, link.route, link.llm = {}, "cpu", NS()
        link.utility = lambda *args: None
        link.snapshots = lambda **kw: [(f.w.snapshot(), list(f.w.dispatch), {})]
        rpc = link.rpc

        def record(env, op, *args, **kw):
            link.last[op] = rpc(env, op, *args, **kw)
            return link.last[op]

        def generate(request):
            n, steps = request["batch"], request["max_tokens"]
            if f.w._active_tx_id:
                for _ in range(steps - 1):
                    f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC if n == 1 else second)
            if "logprobs" not in request:
                return [[1] * steps for _ in range(n)]
            delta = drift if f.w._active_tx_id else 0
            probs = {i: NS(rank=i, logprob=-float(i) - (delta if i == 2 else 0)) for i in range(1, 21)}
            return [NS(token_ids=[1] * steps, logprobs=[probs] * steps) for _ in range(n)]

        link.rpc, link.generate = record, generate
        link.probes = bridge.base_canaries(generate)
        link.probe = va.VllmAscendHotSwapAdapter.probe.__get__(link)
        host = bridge.HsbControlHost(self.tx)
        intent = dict(effect="GB08", challenge="cpu")
        operation = dict(
            task_id="GB08",
            tx_id="gb08",
            base="Base",
            target="candidate",
            operation="apply",
            intent=intent,
            candidate_digest=digest(intent),
        )
        reply = await host.handle(operation)
        self.assertFalse(self.tx.pending)
        if drift:
            self.assertEqual(reply["status"], "rejected")
            self.assertIn(reason, host.audit["attempts"][0]["error"])
            self.assertEqual(self.tx.head, "Base")
        else:
            self.assertEqual(reply["status"], "applied", host.audit)
            self.assertEqual(host.audit["buckets"], [(1,)])
            self.assertEqual([n for n, _ in host.audit["dispatch"]], [1, 2])
            self.assertEqual(
                (
                    await host.handle(
                        dict(operation, tx_id="rb", operation="rollback", base="candidate", target="Base")
                    )
                )["status"],
                "restored",
            )

    async def test_gb08_equivalent(self):
        await self.gb08(0)

    async def test_gb08_core_recomputes_drift(self):
        # Even a false success from the adapter cannot bypass the core's
        # independent recomputation over all 5,120 values.
        claimed = dict(mean_kl=0, p99_abs_logprob_diff=0, topk_mismatch=0)
        with patch("vllm_ascend_hotswap.adapters.numeric.top20_metrics", return_value=claimed):
            await self.gb08(0.5, "candidate parity missing or failed")

    async def test_gb08_drift(self):
        # Preserve rank order so the numeric drift gate itself is exercised.
        await self.gb08(0.5)

    async def test_gb08_invalid_rank_order(self):
        await self.gb08(2, "Top-20 support or order mismatch")
