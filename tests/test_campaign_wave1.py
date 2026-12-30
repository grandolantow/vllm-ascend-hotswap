"""Regression checks for the live audit boundaries. No device or network required."""
import importlib.util
import json
import logging
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from threading import RLock
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from tools.v2_950dt_verify import run_campaign_60m as campaign
from vllm_ascend_hotswap import ModulePatch, PatchIntent, StateCompatibility, AdapterCapabilities, ConsistencyError
from vllm_ascend_hotswap.adapters.compiler_bank import CompilerSnapshotBank
from vllm_ascend_hotswap.adapters.fingerprint import Semantic,callable_code
from vllm_ascend_hotswap.adapters.markers import CaptureDescriptors,KernelLaunch
from vllm_ascend_hotswap.adapters.hooks import HookStack
from vllm_ascend_hotswap.core.binding import stage_modules,HotBinder
from vllm_ascend_hotswap.core.tiering import plan_patch
from vllm_ascend_hotswap.core.graph_bank import GraphBankKey,descriptor_key,GraphBankPool
from vllm_ascend_hotswap.core.witness import bucket_proof,numeric_coverage
from vllm_ascend_hotswap.core.cold_verify import greedy_matches
from vllm_ascend_hotswap.core.types import ProbeOutcome,digest


class Audit(unittest.TestCase):
    def test_logger_nested_and_empty(self):
        ns=dict(logger=logging.getLogger("test.vahs"),lock=RLock(),G=1)
        exec("def f():return lambda: (logger,lock,G)",ns)
        before=Semantic()(ns["f"])
        ns["G"]=2
        self.assertNotEqual(before,Semantic()(ns["f"]))
        def empty():
            def read():
                return missing
            return read
            missing=1
        self.assertIn("empty_cell",repr(Semantic()(empty())))

    def test_descriptors_triton(self):
        def f():
            return 1
        class Autotuner:
            fn=staticmethod(f)
            key=["a"]
        kernel=Autotuner()
        first=Semantic()(kernel)
        kernel.key=["b"]
        self.assertNotEqual(first,Semantic()(kernel))
        for obj in (kernel,classmethod(f),staticmethod(f)):
            self.assertIs(callable_code(obj),f.__code__)
        calls=[]
        class K:
            def __getitem__(self,grid):
                return lambda:calls.append(grid)
        KernelLaunch(K(),lambda:calls.append("mark"),True)[(2,)]()
        self.assertEqual(calls,[(2,),"mark"])

    def test_triton_optional_constants(self):
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph
        table=NS(get_kernel=lambda i: i)
        with patch.dict(sys.modules,{"torch._higher_order_ops.triton_kernel_wrap":NS(kernel_side_table=table)}):
            for kwargs in (dict(kernel_idx=1),dict(kernel_idx=1,constant_args_idx=None)):
                node=NS(op="call_function",target="triton_kernel_wrapper",args=(),kwargs=kwargs)
                _analyze_fx_graph(NS(graph=NS(nodes=[node])))

    def test_eager_capture_boundary(self):
        keys=[]
        class Manager:
            def capture(self,create_forward_fn):
                eager=sorted(list(reversed(self.group)),key=lambda d:d.num_reqs)
                for d in eager:
                    create_forward_fn(d,warmup=False)()
                    self_check(keys[-1] is None)
        self_check=self.assertTrue
        m=Manager()
        group=[GraphBankKey("FULL",6,i,6//i) for i in (2,3)]
        m.group=CaptureDescriptors(group,keys.append)
        with HookStack() as stack:
            self.assertTrue(CaptureDescriptors.bind(stack,m,keys.append))
            m.capture(lambda d,warmup:lambda:self.assertEqual(keys[-1],descriptor_key(d)))
        self.assertEqual(len({descriptor_key(d) for d in group}),2)

    def test_order_and_default(self):
        a,b=ModuleType("provider"),ModuleType("consumer")
        old="def f():return 1"
        new="def f():return 2\ndef helper():return 3"
        exec(old,vars(a))
        exec("def call():return 1",vars(b))
        caller="from provider import helper as h\ndef call(fn=h):return fn()"
        with patch.dict(sys.modules,provider=a,consumer=b):
            edits=stage_modules([ModulePatch("consumer","b.py","def call():return 1",caller),
                                  ModulePatch("provider","a.py",old,new)],rebind_module_aliases=True)
            self.assertFalse(hasattr(a,"helper"))
            binder=HotBinder()
            binder.prepare("t",edits)
            binder.activate("t")
            self.assertEqual(b.call(),3)
            self.assertIs(b.call.__defaults__[0],a.helper)
            binder.finish("t",False)
            self.assertEqual(b.call(),1)

    def test_tiering(self):
        caps=AdapterCapabilities("test","FULL","0",False,(1,))
        src="K=2\nclass Outer:\n class Inner:\n  def call(self):return K"
        user="from . import provider as p\nclass Op:\n def run(self):return p.K"
        change=PatchIntent("Base",modules=(ModulePatch("pkg.provider","p.py",src,src.replace("2","3")),
          ModulePatch("pkg.user","u.py",user,user)),state_compatibility=StateCompatibility.IDENTICAL)
        result=plan_patch(change,caps)
        self.assertEqual(result.executable_targets,("pkg.provider.Outer.Inner.call","pkg.user.Op.run"))
        self.assertEqual(result.dependencies["pkg.user.Op.run"],["pkg.provider.K"])

    def test_capacity_chain(self):
        class Graph:
            def reset(self):
                self.retired=True
        pool=GraphBankPool("Base",3,NS(synchronize=lambda:None,empty_cache=lambda:None))
        snapshots=CompilerSnapshotBank(pool)
        for key in ("Base","A","B","C"):
            snapshots.reserve(key)
            if key=="C":
                self.assertEqual(list(pool.committed_banks),["Base","A","B"])
            pool.begin("t",key)
            bank=pool.validate("t",{1:Graph()},object())
            bank.compiler_snapshot=object()
            pool.commit("t",key)
        self.assertEqual(list(pool.committed_banks),["Base","B","C"])
        pool.max_banks=2
        pool.committed_banks.pop("B")
        with self.assertRaises(ConsistencyError):
            snapshots.reserve("D")

    def test_numeric_mismatch(self):
        ids=((1,)*16,)*16
        top=((tuple((k,-float(k)) for k in range(20)),)*16,)*16
        p=ProbeOutcome("bad",16,ids,digest(ids),digest(ids),True,0,top20=top,expected_top20=top,mean_kl=0,p99_abs_logprob_diff=0)
        self.assertFalse(numeric_coverage((p,)))
        self.assertFalse(greedy_matches(ids,top))
        self.assertFalse(numeric_coverage((replace(p,top20=()),)))

    def test_no_descriptor_table(self):
        plan=NS(min_replays=2,affected_buckets=(1,),descriptors={},excluded_descriptors=(),executable_targets=("x",),affected_slots=())
        def row(n):
            return NS(graph_replays=n,bucket_replays={"1":n},symbol_bucket_tags={},markerless=False,
                      symbol_bucket_markers={"x":{"1":n}},descriptor_graphs={"1":1})
        self.assertTrue(bucket_proof(plan,row(1),row(3),()))

    def test_campaign_dry_run(self):
        raw=subprocess.check_output([sys.executable,campaign.__file__,"--dry-run"],text=True)
        plan=json.loads(raw)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["cutoffs_s"],dict(wave_a=1500,work=2850,teardown=3000))
        self.assertEqual(len(plan["wave_a"]),9)
        self.assertEqual([x["ports"]["http"] for x in plan["wave_b"]],[31971,31981])
        for lane in plan["wave_a"].values():
            self.assertIn("vahs.campaign="+plan["campaign"],lane["docker"])
            self.assertIn("VLLM_HTTP_PORT="+str(lane["port"]),lane["docker"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"requires CPU PyTorch with torch.compile")
    def test_actual_fx(self):
        subprocess.run([sys.executable,"-c","import runpy;runpy.run_path('tests/wave1_torch.py')"],check=True,cwd=Path(__file__).resolve().parents[1])

    def test_same_fx_verified_native_delta(self):
        from vllm_ascend_hotswap.adapters.native import _NATIVE_IMPLEMENTATIONS
        from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph
        from vllm_ascend_hotswap.adapters.fingerprint import comparable,region
        def capture(name,sha):
            op=NS(name=name)
            graph=NS(graph=NS(nodes=[NS(op="call_function",target=op,args=(),kwargs={})]))
            implementations=[]
            with patch.dict(_NATIVE_IMPLEMENTATIONS,{id(op):(op,"swiglu",sha)}):
                ir,_=_analyze_fx_graph(graph,implementations=implementations)
            return {"0":dict(region("fx_ir",0,ir),implementation_sha256=digest(implementations))}
        v1=capture("v1",digest("image 1"))
        v3=capture("v3",digest("image 3"))
        self.assertEqual(v1["0"]["sha256"],v3["0"]["sha256"])
        self.assertTrue(comparable(v1,v3))
        self.assertNotEqual(v1,v3)
        self.assertEqual(v1,capture("renamed",digest("image 1")))
        self.assertFalse(comparable(v1,{"0":dict(v1["0"],marker=1)}))
        v3["0"].pop("implementation_sha256")
        self.assertFalse(comparable(v1,v3))

    def test_zero_tax_equivalence(self):
        from vllm_ascend_hotswap.core.cold_verify import check_zero_tax
        from tools.v2_950dt_verify.metrics import compare,check_w8_tax
        def passes(f,*args):
            try:
                f(*args)
                return True
            except RuntimeError:
                return False
        base=dict(tpot_ms=100,token_ids=[1]*256,kernels=100,trace_digest="trace",workload_digest="work")
        for phase in ("unattached","committed","rolled_back"):
            for plan in ("plan_a","plan_b","native","ascendc"):
                for dk in (-1,0,1,2):
                    for noise,ratio in ((0,1.01),(.01,1.011),(.03,1.03),(.031,1)):
                        states=dict.fromkeys(("unattached","committed","rolled_back"),base)
                        states[phase]=dict(base,tpot_ms=100*ratio,kernels=100+dk)
                        result=check_zero_tax(base,dict(base,tpot_ms=100*(1+noise)),states,plan=plan)
                        live=dict(tpot_ms=[100*(1+noise),100,100,100,100*(1+noise),100],tokens=base["token_ids"],kernels=100)
                        sample=dict(live,tpot_ms=[100*ratio],kernels=100+dk)
                        marked=phase=="committed" and plan=="plan_a"
                        self.assertEqual(passes(compare,live,sample,marked),result["accepted"],(phase,plan,dk,noise,ratio))
                        if marked:
                            self.assertEqual(passes(check_w8_tax,dk,ratio,noise),result["accepted"])

    def test_hw21_on_failed_preflight(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp, patch.dict("os.environ",{}):
            root=Path(tmp)
            spec=campaign.plan(root,"vahs-000000000000")
            with patch.object(campaign.host,"preflight_campaign",side_effect=RuntimeError("incompatible")),patch.object(campaign.host,"seal_campaign") as seal:
                with self.assertRaisesRegex(RuntimeError,"incompatible"):
                    campaign.run(root,spec)
                seal.assert_called_once_with(root,spec["campaign"])
                self.assertTrue((root/"rings"/"STOP_REQUESTED").exists())

    def test_hw21_manifest_failure(self):
        from tempfile import TemporaryDirectory
        from tools.v2_950dt_verify import common
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            common.atomic(root/"arm/HW-08/proof.json",{"ok":True})
            common.atomic(root/"revisions.json",{})
            with patch.object(common,"campaign_ids",return_value=[]),patch.object(common,"smi",side_effect=RuntimeError("residual")),patch.object(common,"revisions",return_value={}),patch.object(common,"lease",return_value="lease"):
                with self.assertRaisesRegex(RuntimeError,"residual"):
                    common.seal_campaign(root,"vahs-000000000000")
            self.assertFalse(json.loads((root/"lease_and_teardown.json").read_text())["ok"])
            self.assertIn("proof.json",(root/"arm/HW-08/SHA256SUMS").read_text())
            self.assertIn("arm/HW-08/SHA256SUMS",(root/"SHA256SUMS").read_text())
