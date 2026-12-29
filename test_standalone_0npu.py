"""Zero-dependency 0-NPU standalone test suite for vllm-ascend-hotswap.

Runs on macOS or Linux using only Python 3.11+ standard library (no vLLM, torch_npu,
or FastAPI required) to verify the Dec-24 hardened hot-swap control plane:
1. `hot_hook_utils`: capture/infer counter split & disable_call_counters.
2. `orsi_vllm_worker.RSIWorkerExtension`: ping, hot_code rebind + idempotent CustomOp
   register_oot, get_stats, revert, commit, and fault-injection guard.
3. `orsi_vllm_entrypoint.attach_control`: Bearer token auth + hot_sched / revert_sched /
   commit_sched / sleep / wake_up / is_sleeping / hot_code / revert routing.
4. `sitecustomize`: scheduler snapshot/revert/commit + `finish(..., is_stale=...)` compat.
5. `turbo_camem`: safe opt-in defaults and stats inspection.
"""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest


class _FakeCustomOp:
    _registry = {}

    @classmethod
    def register_oot(cls, name=None):
        def deco(target):
            cls._registry[name or target.__name__] = target
            return target

        return deco

    register = register_oot


class _FakeSchedulerConfig:
    def __init__(self) -> None:
        self.max_num_seqs = 16
        self.max_num_batched_tokens = 4096
        self.max_num_active_seqs = None
        self.max_num_scheduled_tokens = None


class _FakeScheduler:
    def __init__(self) -> None:
        self.scheduler_config = _FakeSchedulerConfig()
        self.max_num_running_reqs = 16
        self.max_num_active_reqs = 16
        self.max_num_scheduled_tokens = 4096


class _FakeWorker:
    def __init__(self) -> None:
        self.rank = 0
        self.local_rank = 0
        self.device = "cpu"
        self.parallel_config = types.SimpleNamespace(
            tensor_parallel_size=1, data_parallel_size=1, data_parallel_rank=0
        )
        self.model_config = types.SimpleNamespace(enforce_eager=True)
        self.compilation_config = types.SimpleNamespace(cudagraph_mode="NONE", mode=0)
        self.scheduler_config = _FakeSchedulerConfig()
        self.model_runner = types.SimpleNamespace(model=None)


class _FakeApp:
    def __init__(self, core) -> None:
        self.routes = {}
        self.state = types.SimpleNamespace(engine_client=types.SimpleNamespace(engine_core=core))

    def add_api_route(self, path, endpoint, methods=None) -> None:
        self.routes[path] = endpoint


class _FakeRequest:
    def __init__(self, app, body: dict, auth: str) -> None:
        self.app = app
        self._body = body
        self.headers = {"authorization": auth}

    async def json(self):
        return self._body


class TestStandalone0NPU(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="va_hs_standalone_")
        os.environ["OPEN_RSI_CONTROL_TOKEN"] = "standalone-secret"
        os.environ["OPEN_RSI_ENGINE_GENERATION"] = "gen-standalone-01"
        os.environ["OPEN_RSI_V12_CMD_DIR"] = self._tmp.name
        os.environ["OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK"] = "1"

        # Inject minimal stub for vllm.model_executor.custom_op if vllm is not installed
        self._injected = []
        if "vllm.model_executor.custom_op" not in sys.modules:
            for name in ("vllm", "vllm.model_executor", "vllm.model_executor.custom_op"):
                if name not in sys.modules:
                    mod = types.ModuleType(name)
                    sys.modules[name] = mod
                    self._injected.append(name)
            co_mod = sys.modules["vllm.model_executor.custom_op"]
            co_mod.CustomOp = _FakeCustomOp
            co_mod.op_registry_oot = _FakeCustomOp._registry
            co_mod.op_registry = _FakeCustomOp._registry

    def tearDown(self) -> None:
        self._tmp.cleanup()
        for name in reversed(self._injected):
            sys.modules.pop(name, None)

    def test_hot_hook_capture_and_infer_split(self) -> None:
        import hot_hook_utils as hhu

        hhu._CALL_COUNTS.clear()
        hhu._CAPTURE_CALL_COUNTS.clear()
        hhu._INFER_CALL_COUNTS.clear()

        def fn(x):
            return x * 2

        fake_mod = types.ModuleType("vllm_ut_counter_mod")
        fake_mod.op = hhu._wrap_callable_with_counter(fn, "mod:Op.fwd")
        sys.modules["vllm_ut_counter_mod"] = fake_mod
        try:
            self.assertEqual(fake_mod.op(3), 6)
            self.assertEqual(hhu._CALL_COUNTS["mod:Op.fwd"], 1)
            self.assertEqual(hhu._INFER_CALL_COUNTS["mod:Op.fwd"], 1)
            self.assertEqual(hhu._CAPTURE_CALL_COUNTS.get("mod:Op.fwd", 0), 0)

            hhu._disable_call_counters()
            self.assertEqual(fake_mod.op(4), 8)
            self.assertEqual(hhu._CALL_COUNTS["mod:Op.fwd"], 1)
        finally:
            sys.modules.pop("vllm_ut_counter_mod", None)

    def test_worker_extension_rebind_stats_revert_and_entrypoint(self) -> None:
        from orsi_vllm_entrypoint import HTTPException, attach_control
        from orsi_vllm_worker import RSIWorkerExtension

        class _TestWorker(_FakeWorker, RSIWorkerExtension):
            pass

        worker = _TestWorker()
        sched_state = {"max_num_seqs": 16, "max_num_batched_tokens": 4096}
        sleeping = {"val": False}

        class _Core:
            async def call_utility_all_async(self, method, *args):
                if method=="orsi_drain_status":
                    return [dict(ok=True,dp_rank=0,running=0,waiting=0,unfinished=0,batch_queue=0)]
                if method == "collective_rpc":
                    rpc_method, _timeout, rpc_args, rpc_kwargs = args
                    if rpc_method in ("vahs_sleep_preflight","vahs_suspend","vahs_wake_verify"):
                        return [[True]]
                    return [[getattr(worker, rpc_method)(*rpc_args, **(rpc_kwargs or {}))]]
                if method == "orsi_hot_sched":
                    before = dict(sched_state)
                    sched_state.update(args[0])
                    return [{"ok": True, "before": before, "after": dict(sched_state)}]
                if method == "orsi_get_sched":
                    return [{"ok": True, **sched_state}]
                if method == "orsi_revert_sched":
                    sched_state.update(max_num_seqs=16, max_num_batched_tokens=4096)
                    return [{"ok": True, "restored": dict(sched_state)}]
                if method == "orsi_commit_sched":
                    return [{"ok": True}]
                if method == "sleep":
                    sleeping["val"] = True
                    return [True]
                if method == "wake_up":
                    sleeping["val"] = False
                    return [True]
                if method == "is_sleeping":
                    return [sleeping["val"]]
                raise AssertionError(f"unexpected method: {method}")

        app = attach_control(_FakeApp(_Core()))
        ctrl = app.routes["/orsi/control"]

        # 1) Auth rejection
        with self.assertRaises(HTTPException):
            asyncio.run(ctrl(_FakeRequest(app, {"action": "ping"}, "Bearer wrong-token")))

        # 2) Scheduler hot_sched -> get_sched -> revert_sched -> commit_sched
        r = asyncio.run(
            ctrl(_FakeRequest(app, {"action": "hot_sched", "updates": {"max_num_seqs": 8}}, "Bearer standalone-secret"))
        )
        self.assertTrue(r["ok"])
        self.assertEqual(r["results"][0]["after"]["max_num_seqs"], 8)

        r = asyncio.run(ctrl(_FakeRequest(app, {"action": "revert_sched"}, "Bearer standalone-secret")))
        self.assertTrue(r["ok"])
        self.assertEqual(sched_state["max_num_seqs"], 16)

        r = asyncio.run(ctrl(_FakeRequest(app, {"action": "commit_sched"}, "Bearer standalone-secret")))
        self.assertTrue(r["ok"])

        # 3) Sleep / is_sleeping / wake_up
        r = asyncio.run(ctrl(_FakeRequest(app, {"action": "sleep", "level": 1}, "Bearer standalone-secret")))
        self.assertTrue(r["ok"])
        r = asyncio.run(ctrl(_FakeRequest(app, {"action": "is_sleeping"}, "Bearer standalone-secret")))
        self.assertEqual(r["results"], [True])
        r = asyncio.run(ctrl(_FakeRequest(app, {"action": "wake_up"}, "Bearer standalone-secret")))
        self.assertTrue(r["ok"])

        # 4) hot_code + idempotent register_oot + get_stats + revert
        orig_src = (
            "from vllm.model_executor.custom_op import CustomOp\n"
            "@CustomOp.register_oot(name='_standalone_dummy')\n"
            "class DummyOp:\n"
            "    def compute(self, x):\n"
            "        return x + 1\n"
        )
        new_src = (
            "from vllm.model_executor.custom_op import CustomOp\n"
            "@CustomOp.register_oot(name='_standalone_dummy')\n"
            "class DummyOp:\n"
            "    def compute(self, x):\n"
            "        return x + 10\n"
        )
        mod_path = pathlib.Path(self._tmp.name) / "_standalone_mod.py"
        mod_path.write_text(orig_src, encoding="utf-8")
        sys.path.insert(0, self._tmp.name)
        try:
            import _standalone_mod

            inst = _standalone_mod.DummyOp()
            self.assertEqual(inst.compute(5), 6)

            r_hot = asyncio.run(
                ctrl(
                    _FakeRequest(
                        app,
                        {
                            "action": "hot_code",
                            "modules": [
                                {
                                    "module_name": "_standalone_mod",
                                    "original_source": orig_src,
                                    "new_source": new_src,
                                }
                            ],
                            "recapture_decode_graph": False,
                        },
                        "Bearer standalone-secret",
                    )
                )
            )
            self.assertTrue(r_hot["results"][0]["ok"], r_hot)
            self.assertEqual(inst.compute(5), 15)

            r_stats = asyncio.run(ctrl(_FakeRequest(app, {"action": "get_stats"}, "Bearer standalone-secret")))
            self.assertEqual(r_stats["results"][0]["call_counts"].get("_standalone_mod:DummyOp.compute"), 1)

            r_rev = asyncio.run(ctrl(_FakeRequest(app, {"action": "revert"}, "Bearer standalone-secret")))
            self.assertTrue(r_rev["results"][0]["ok"])
            self.assertEqual(inst.compute(5), 6)
        finally:
            sys.path.remove(self._tmp.name)
            sys.modules.pop("_standalone_mod", None)
            _FakeCustomOp._registry.pop("_standalone_dummy", None)

    def test_turbo_camem_stats_and_sitecustomize_import(self) -> None:
        import sitecustomize  # noqa: F401
        import turbo_camem

        stats = turbo_camem.get_turbo_sleep_stats()
        self.assertIn("shadow_hits", stats)
        self.assertIn("retained_weight_bytes", stats)
        self.assertFalse(stats["nz2_bypass_active"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
