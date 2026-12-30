"""0-NPU unit test verifying our fixed control plane inside the vllm-ascend main container.

Tests (zero NPU initialization):
1. `sitecustomize.py` post-import hook attaches `orsi_hot_sched` and `orsi_get_sched` to EngineCore.
2. `orsi_vllm_entrypoint.attach_control(FastAPI())` works cleanly under FastAPI 0.136.3 (`Request` resolved).
3. `POST /orsi/control` handles `hot_sched` / `get_sched` and updates both `scheduler_config` and cached `Scheduler` attrs.
4. `RSIWorkerExtension` hot-rebinds a live class method + idempotent `@CustomOp.register_oot` / `@CustomOp.register`.
5. Unified `hot_hook_utils._CALL_COUNTS` accurately increments on hot-swapped calls, survives `get_stats`/`freeze_stats`, and `revert` restores original method cleanly.
"""

import asyncio
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest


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


class TestControlPlane0NPU(unittest.TestCase):
    def test_end_to_end_control_plane_and_hotswap(self) -> None:
        # Suite collection may already have imported cli without FastAPI. Exercise
        # the standalone launcher's real import order and isolate its global hooks.
        if __name__ != "__main__":
            subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve())], check=True)
            return

        import shutil
        tmp_cmd_dir = tempfile.mkdtemp(prefix="vllm_ascend_hotswap_ut_")
        self.addCleanup(shutil.rmtree, tmp_cmd_dir, True)
        os.environ["OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK"] = "1"
        os.environ["OPEN_RSI_CONTROL_TOKEN"] = "test-secret-token"
        os.environ["OPEN_RSI_V12_CMD_DIR"] = tmp_cmd_dir
        os.environ["OPEN_RSI_ENGINE_GENERATION"] = "gen-ut-01"

        import importlib.util
        if importlib.util.find_spec("fastapi") is None:
            sys.path[:0]=[str(p) for p in pathlib.Path(__file__).parent.glob(".venv/lib/python*/site-packages")]
        if importlib.util.find_spec("vllm") is None:
            # Exercise the actual post-import finder with an isolated package.
            root=pathlib.Path(tmp_cmd_dir)
            for name in ("vllm","vllm/v1","vllm/v1/engine","vllm/model_executor"):
                (root/name).mkdir()
                (root/name/"__init__.py").touch()
            (root/"vllm/v1/engine/core.py").write_text("class EngineCore: pass")
            (root/"vllm/model_executor/custom_op.py").write_text("""
op_registry_oot={}
class CustomOp:
    @classmethod
    def register_oot(cls,name):
        def register(obj):
            if name in op_registry_oot: raise ValueError("duplicate op")
            op_registry_oot[name]=obj
            return obj
        return register
    register=register_oot
""")
            sys.path.insert(0,tmp_cmd_dir)
            self.addCleanup(sys.path.remove,tmp_cmd_dir)
        from vllm_ascend_hotswap.platform_hooks import install
        install()
        import vllm.v1.engine.core as ec_mod
        self.assertTrue(hasattr(ec_mod.EngineCore, "orsi_hot_sched"))
        self.assertTrue(hasattr(ec_mod.EngineCore, "orsi_get_sched"))

        # Test EngineCore live scheduler mutation directly
        fake_ec = types.SimpleNamespace(scheduler=_FakeScheduler())
        fake_ec.scheduler.running=[]
        fake_ec.scheduler.waiting=[]
        fake_ec.scheduler.get_num_unfinished_requests=lambda:0
        res_get = ec_mod.EngineCore.orsi_get_sched(fake_ec)
        self.assertTrue(res_get["ok"])
        self.assertEqual(res_get["max_num_seqs"], 16)

        res_hot = ec_mod.EngineCore.orsi_hot_sched(
            fake_ec, {"max_num_seqs": 4, "max_num_batched_tokens": 1024}
        )
        self.assertTrue(res_hot["ok"])
        self.assertEqual(fake_ec.scheduler.max_num_running_reqs, 4)
        self.assertEqual(fake_ec.scheduler.max_num_active_reqs, 4)
        self.assertEqual(fake_ec.scheduler.max_num_scheduled_tokens, 1024)
        self.assertEqual(fake_ec.scheduler.scheduler_config.max_num_seqs, 4)
        self.assertEqual(fake_ec.scheduler.scheduler_config.max_num_batched_tokens, 1024)

        # Test FastAPI route registration & invocation via ASGI without external deps
        from fastapi import FastAPI
        from orsi_vllm_entrypoint import attach_control
        from orsi_vllm_worker import RSIWorkerExtension

        class _TestWorker(_FakeWorker, RSIWorkerExtension):
            pass

        worker = _TestWorker()

        class _FakeCoreClient:
            async def call_utility_all_async(self, method, *args):
                if method == "orsi_drain_status":
                    return [ec_mod.EngineCore.orsi_drain_status(fake_ec)]
                if method == "orsi_get_sched":
                    return [ec_mod.EngineCore.orsi_get_sched(fake_ec)]
                if method == "orsi_hot_sched":
                    return [ec_mod.EngineCore.orsi_hot_sched(fake_ec, args[0])]
                if method == "collective_rpc":
                    rpc_method, _timeout, rpc_args, rpc_kwargs = args
                    return [[getattr(worker, rpc_method)(*rpc_args, **(rpc_kwargs or {}))]]
                raise AssertionError(f"unexpected utility: {method}")

        app = attach_control(FastAPI())
        app.state.engine_client = types.SimpleNamespace(engine_core=_FakeCoreClient())

        async def _post_control(body: dict):
            raw = json.dumps(body).encode("utf-8")
            sent = {"done": False}
            responses = []

            async def receive():
                if not sent["done"]:
                    sent["done"] = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg):
                responses.append(msg)

            scope = {
                "type": "http",
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/orsi/control",
                "raw_path": b"/orsi/control",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"authorization", b"Bearer test-secret-token"),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 31888),
            }
            await app(scope, receive, send)
            status = next(m["status"] for m in responses if m["type"] == "http.response.start")
            payload = b"".join(m.get("body", b"") for m in responses if m["type"] == "http.response.body")
            return status, json.loads(payload.decode("utf-8"))

        # 1) Verify /orsi/control hot_sched & ping via real FastAPI ASGI stack
        st, resp = asyncio.run(
            _post_control({"action": "hot_sched", "updates": {"max_num_seqs": 8, "max_num_batched_tokens": 2048}})
        )
        self.assertEqual(st, 200)
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["results"][0]["after"]["max_num_seqs"], 8)

        st, resp = asyncio.run(_post_control({"action": "ping"}))
        self.assertEqual(st, 200)
        self.assertTrue(resp["results"][0]["ok"])

        # 2) Verify hot_code + idempotent CustomOp.register_oot + unified _CALL_COUNTS + revert
        from vllm.model_executor.custom_op import op_registry_oot

        orig_src = (
            "from vllm.model_executor.custom_op import CustomOp\n"
            "@CustomOp.register_oot(name='_orsi_ut_dummy_op')\n"
            "class DummyOp:\n"
            "    def compute(self, x):\n"
            "        return x + 1\n"
        )
        new_src = (
            "from vllm.model_executor.custom_op import CustomOp\n"
            "@CustomOp.register_oot(name='_orsi_ut_dummy_op')\n"
            "class DummyOp:\n"
            "    def compute(self, x):\n"
            "        return x + 10\n"
        )
        with tempfile.TemporaryDirectory() as td:
            mod_fp = pathlib.Path(td) / "vllm_orsi_ut_mod.py"
            mod_fp.write_text(orig_src, encoding="utf-8")
            sys.path.insert(0, td)
            try:
                import vllm_orsi_ut_mod

                inst = vllm_orsi_ut_mod.DummyOp()
                self.assertEqual(inst.compute(5), 6)
                self.assertIn("_orsi_ut_dummy_op", op_registry_oot)

                # Hot-swap (must NOT raise Duplicate op name from @CustomOp.register_oot!)
                st, r_hot = asyncio.run(
                    _post_control(
                        {
                            "action": "hot_code",
                            "modules": [
                                {
                                    "module_name": "vllm_orsi_ut_mod",
                                    "original_source": orig_src,
                                    "new_source": new_src,
                                }
                            ],
                            "recapture_decode_graph": False,
                        }
                    )
                )
                self.assertEqual(st, 200)
                w_hot = r_hot["results"][0]
                self.assertTrue(w_hot["ok"], f"hot_code failed: {w_hot}")
                self.assertEqual(inst.compute(5), 15)
                self.assertEqual(inst.compute(7), 17)

                # Unified counter MUST report 2 calls (not empty!)
                st, r_stats = asyncio.run(_post_control({"action": "get_stats"}))
                self.assertEqual(st, 200)
                cc = r_stats["results"][0]["call_counts"]
                self.assertEqual(cc.get("vllm_orsi_ut_mod:DummyOp.compute"), 2)

                # Revert must restore original method cleanly
                st, r_rev = asyncio.run(_post_control({"action": "revert"}))
                self.assertEqual(st, 200)
                self.assertTrue(r_rev["results"][0]["ok"])
                self.assertEqual(inst.compute(5), 6)
            finally:
                sys.path.remove(td)
                sys.modules.pop("vllm_orsi_ut_mod", None)
                op_registry_oot.pop("_orsi_ut_dummy_op", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
