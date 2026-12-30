"""Wheel discovery, both plugin paths and a consumer isolated from any RedRSI checkout."""

import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

if __package__:
    from . import test_v2 as fixtures
else:
    import test_v2 as fixtures
from vllm_ascend_hotswap.adapters.control import Admission, transaction, AdmissionMiddleware
from vllm_ascend_hotswap.cli import attach_control, HTTPException
from vllm_ascend_hotswap.client import HotSwapClient
from vllm_ascend_hotswap.core import RecoveryRequired
from vllm_ascend_hotswap.integrations.redrsi import evaluate, launch, Rejected, patch as intent
from vllm_ascend_hotswap.plugins import endpoint, general

ROOT = Path(__file__).resolve().parents[1]


class Plugins(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            VAHS_ENABLED="1",
            VAHS_PLUGIN_MODE="native",
            VAHS_CONTROL_TOKEN="secret",
            VAHS_CMD_DIR="",
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.routes = {}
        self.app = NS(state=NS(engine_client=NS(engine_core=None)), routes=[], add_middleware=Mock())

        def add(path, fn, methods):
            self.routes[path] = fn
            self.app.routes.append(NS(path=path))

        self.app.add_api_route = add

    def test_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in (
                "pyproject.toml",
                "orsi_vllm_worker.py",
                "orsi_vllm_entrypoint.py",
                "turbo_camem.py",
                "cann_allgather_guard.py",
                "hot_hook_utils.py",
            ):
                shutil.copy(ROOT / file, root)
            shutil.copytree(
                ROOT / "vllm_ascend_hotswap",
                root / "vllm_ascend_hotswap",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1")
            # Offline builds can also use an already provisioned uv setuptools wheel.
            cached = list((Path.home() / ".cache/uv/archive-v0").glob("*/setuptools-*.dist-info"))
            if cached:
                env["PYTHONPATH"] = str(sorted(cached, key=lambda p: p.name)[-1].parent)

            def run(*args):
                result = subprocess.run(
                    [sys.executable, *args], cwd=root, env=env, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stderr[-1200:])

            run("-c", "from setuptools.build_meta import build_wheel;build_wheel('.')")
            run(
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--target",
                "installed",
                str(next(root.glob("*.whl"))),
            )
            run(
                "-I",
                "-c",
                """
import sys,importlib.metadata as m
sys.path.insert(0,'installed')
for group,name in [('vllm.general_plugins','vahs_engine_hooks'),('vllm.endpoint_plugins','vahs_control')]:
    ep,=m.entry_points(group=group,name=name)
    entry=ep.load()
    assert callable(entry)
    if name=='vahs_control': assert entry().name==name
assert 'installed' in sys.modules['vllm_ascend_hotswap'].__file__
""",
            )

    def test_native_and_compat_auth(self):
        for native in (True, False):
            self.routes.clear()
            if native:
                plugin = endpoint.VahsControlEndpointPlugin()
                plugin.attach_router(self.app)
                asyncio.run(plugin.init_state(self.app.state.engine_client, self.app.state, NS()))
            else:
                attach_control(self.app)
            self.assertEqual(set(self.routes), {"/orsi/control", "/vahs/v2/control"})
            for route in self.routes.values():
                for auth in ("", "Bearer wrong"):
                    with self.assertRaises(HTTPException) as exc:
                        asyncio.run(route(NS(headers={"authorization": auth})))
                    self.assertEqual(exc.exception.status_code, 401)

    def test_missing_token(self):
        os.environ["VAHS_CONTROL_TOKEN"] = ""
        with self.assertRaises(RuntimeError):
            endpoint.VahsControlEndpointPlugin().attach_router(self.app)

    def test_late(self):
        self.app.middleware_stack = object()
        with self.assertRaises(RuntimeError):
            endpoint.VahsControlEndpointPlugin().attach_router(self.app)

    def test_disabled(self):
        os.environ["VAHS_ENABLED"] = "0"
        with patch.object(general, "import_module") as load:
            general.register()
            endpoint.VahsControlEndpointPlugin().attach_router(self.app)
            load.assert_not_called()
            self.assertFalse(self.routes)

    def test_general_twice(self):
        core = NS(EngineCore=type("EngineCore", (), {}))
        with patch.object(general, "import_module", return_value=core):
            general.register()
            fn = core.EngineCore.orsi_drain_status
            general.register()
            self.assertIs(fn, core.EngineCore.orsi_drain_status)

    def test_loader_error(self):
        with patch.object(endpoint, "import_module", side_effect=RuntimeError("broken plugin")):
            with self.assertRaises(RuntimeError):
                endpoint.detect_mode()

    def test_missing_loader(self):
        with patch.object(endpoint, "import_module", return_value=NS()):
            self.assertEqual(endpoint.detect_mode(), "compat")

    def test_alternate_server_imported_build_app(self):
        interface = NS(attach_router=Mock(), init_state=Mock())
        plugins = NS(
            ENDPOINT_PLUGINS_GROUP="vllm.endpoint_plugins",
            load_endpoint_plugins=Mock(return_value=[endpoint.VahsControlEndpointPlugin()]),
        )

        def build_app(plugin):
            plugin.attach_router(None)

        async def init_app_state(plugin):
            await plugin.init_state(None, None, None)

        server = NS(build_app=build_app, init_app_state=init_app_state)
        modules = [plugins, NS(EndpointPlugin=interface), ModuleNotFoundError(), server]
        with patch.object(endpoint, "import_module", side_effect=modules) as imported:
            self.assertEqual(endpoint.detect_mode(), "native")
            self.assertEqual(imported.call_args.args, ("vllm.entrypoints.openai.api_server",))
        modules[-1] = ModuleNotFoundError()
        with patch.object(endpoint, "import_module", side_effect=modules):
            self.assertEqual(endpoint.detect_mode(), "compat")

    def test_server_dependency_error(self):
        with patch.object(endpoint, "import_module", side_effect=ModuleNotFoundError(name="broken_dep")):
            with self.assertRaises(ModuleNotFoundError):
                endpoint.server_entry()

    def test_basic_and_full(self):
        for full in (True, False):
            interface = NS(attach_router=Mock(), init_state=Mock())
            if full:
                interface.start = interface.stop = Mock()
            loader = NS(
                ENDPOINT_PLUGINS_GROUP="vllm.endpoint_plugins",
                load_endpoint_plugins=Mock(return_value=[endpoint.VahsControlEndpointPlugin()]),
            )
            with (
                patch.object(
                    endpoint, "import_module", side_effect=[loader, NS(EndpointPlugin=interface), NS()]
                ),
                patch.object(
                    endpoint.inspect,
                    "getsource",
                    return_value="load_endpoint_plugins() attach_router() init_state()",
                ),
            ):
                self.assertEqual(endpoint.detect_mode(), "native")

    def test_headless(self):
        from vllm_ascend_hotswap import cli

        with (
            patch.object(endpoint, "detect_mode", return_value="compat"),
            patch.object(general, "register"),
            patch.object(cli, "_run_headless_worker") as run,
            patch.object(sys, "argv", ["serve", "--headless"]),
        ):
            cli.main()
            run.assert_called_once()

    def test_admission(self):
        gate = Admission()
        gate.open.clear()
        paths = []

        async def next_app(scope, *args):
            paths.append(scope["path"])

        app = AdmissionMiddleware(next_app, gate)
        for path in ("/orsi/control", "/vahs/v2/control"):
            asyncio.run(asyncio.wait_for(app(dict(type="http", path=path), None, None), 1))
        self.assertEqual(len(paths), 2)


class Consumer(unittest.TestCase):
    def setUp(self):
        self.f = f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.loop = asyncio.Runner()
        self.addCleanup(self.loop.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.commands = []
        self.app = NS(state=NS(vahs=f.tx))
        self.client = HotSwapClient(self.transport, ranks=[0], mode="native", generation="generation")
        root = Path(tmp.name)
        self.run = run = Mock(
            run_dir=root,
            engine_dir=root / "engine",
            current_best_ms=101,
            best_wave_ms=100,
            requested_min_gain_pct=0.5,
        )
        run.engine_dir.mkdir()
        for key in (
            "unit_tests",
            "golden_accuracy",
            "dead_code_slo",
            "commit_sources",
            "confirm_parent",
            "independent_cold_verify",
        ):
            getattr(run, key).return_value = True
        run.matched_wave_applicable.return_value = True
        run.matched_wave.return_value = 101.2
        run.full_benchmark.return_value = 100
        run.baseline_gain_floor.return_value = 1
        run.external_acceptance.return_value = "evidence"
        run.fast_probe.side_effect = lambda: (
            f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC),
            True,
        )[1]
        self.lose = False

    def transport(self, command):
        action = command["action"]
        self.commands.append(action)
        if action == "ping":
            return dict(results=[dict(generation="generation", ok=True, rank=0, dp_rank=0)])
        result = self.loop.run(transaction(self.app, Admission(), None, command, None))
        if action == "tx_commit" and self.lose:
            raise ConnectionError("lost ACK")
        return result

    def evaluate(self):
        return evaluate(
            self.client, self.run, self.f.intent, probes=[dict(id="p")], restore_probes=[dict(id="p")]
        )

    def test_success(self):
        self.assertEqual(self.evaluate()["state"], "COMMITTED")
        self.assertEqual(
            self.commands,
            ["ping", "tx_inspect", "tx_stage", "tx_observe_start", "tx_observe_stop", "tx_commit"],
        )
        self.run.accept_metrics.assert_called_once_with(100, "evidence")
        self.assertEqual(
            [c[0] for c in self.run.method_calls],
            [
                "prepare",
                "unit_tests",
                "golden_accuracy",
                "untimed_jit_warmup",
                "fast_probe",
                "dead_code_slo",
                "matched_wave_applicable",
                "matched_wave",
                "full_benchmark",
                "baseline_gain_floor",
                "external_acceptance",
                "commit_sources",
                "independent_cold_verify",
                "accept_metrics",
            ],
        )
        self.f.clean()

    def test_ack_lost(self):
        self.lose = True
        self.assertEqual(self.evaluate()["state"], "COMMITTED")
        self.assertEqual(self.commands[-2:], ["tx_commit", "tx_status"])
        self.assertNotIn("tx_abort", self.commands)
        self.run.accept_metrics.assert_called_once()

    def test_lost_commit_and_status(self):
        self.lose = True
        with patch.object(self.client, "status", side_effect=ConnectionError("disconnected")):
            with self.assertRaisesRegex(RecoveryRequired, "status unavailable"):
                self.evaluate()
        self.assertEqual(self.commands.count("tx_commit"), 1)
        self.assertNotIn("tx_abort", self.commands)
        self.run.restore_sources.assert_not_called()
        self.run.accept_metrics.assert_not_called()

    def test_stage_ack_lost(self):
        def lost(command):
            result = self.transport(command)
            if command["action"] == "tx_stage":
                raise ConnectionError("stage ACK lost")
            return result

        self.client.transport = lost
        with self.assertRaises(ConnectionError):
            self.evaluate()
        self.assertEqual(self.commands[-3:], ["tx_stage", "tx_status", "tx_abort"])
        self.run.restore_sources.assert_called_once()
        self.run.confirm_parent.assert_called_once_with("Base")
        self.assertFalse(self.f.tx.pending)
        self.f.clean()

    def test_uncertain(self):
        rpc = self.f.link.rpc

        def lost(env, op, *args, **kw):
            if op == "commit":
                raise ConnectionError("worker lost")
            return rpc(env, op, *args, **kw)

        self.f.link.rpc = lost
        with self.assertRaises(RecoveryRequired):
            self.evaluate()
        self.assertEqual(self.commands[-1], "tx_status")
        self.assertNotIn("tx_abort", self.commands)
        self.run.restore_sources.assert_not_called()
        self.run.accept_metrics.assert_not_called()

    def failure(self, name, value=False):
        getattr(self.run, name).return_value = value
        with self.assertRaises(Rejected):
            self.evaluate()
        self.assertEqual(self.commands.count("tx_abort"), 1)
        self.assertNotIn("tx_commit", self.commands)
        self.assertIn("restored", self.f.link.ops)
        self.run.restore_sources.assert_called_once()
        self.run.confirm_parent.assert_called_once_with("Base")
        self.run.accept_metrics.assert_not_called()
        self.f.clean()

    def test_golden(self):
        self.failure("golden_accuracy")

    def test_fast(self):
        self.run.fast_probe.side_effect = Rejected("error")
        self.failure("fast_probe")
        self.assertEqual(self.commands[-2:], ["tx_observe_stop", "tx_abort"])

    def test_dead(self):
        self.failure("dead_code_slo")

    def test_matched(self):
        self.failure("matched_wave", 101.201)

    def test_full_gain_floor(self):
        self.failure("full_benchmark", 100.01)

    def expire_during_drain(self):
        pause = self.f.tx._paused

        async def expire(tx):
            await pause(tx)
            if self.run.commit_sources.called:
                self.f.tx.trial.deadline = 0

        with patch.object(self.f.tx, "_paused", expire):
            with self.assertRaisesRegex(Rejected, "TTL_EXPIRED"):
                self.evaluate()
        self.run.commit_sources.assert_called_once()
        self.run.restore_sources.assert_called_once()
        self.run.confirm_parent.assert_called_once_with("Base")
        self.run.accept_metrics.assert_not_called()
        self.assertEqual(self.commands.count("tx_commit"), 1)
        self.assertNotIn("tx_abort", self.commands)
        self.assertFalse(self.f.tx.pending)
        self.assertEqual(self.f.tx.head, "Base")
        self.assertEqual(self.f.link.ops.count("abort"), 1)
        self.f.clean()

    def test_commit_ttl_expiry(self):
        self.expire_during_drain()

    def test_commit_ttl_expiry_lost_ack(self):
        self.lose = True
        self.expire_during_drain()
        self.assertEqual(self.commands[-1], "tx_status")

    def test_compat_does_not_disable_platform(self):
        self.client.mode = "compat"
        self.assertNotIn("VLLM_PLUGINS", self.client.launch_env({}, self.run.run_dir, "secret"))
        for mode in ("native", "compat"):
            self.client.mode = mode
            env = self.client.launch_env({"VLLM_PLUGINS": "other"}, self.run.run_dir, "secret")
            self.assertTrue({"ascend", "other"}.issubset(env["VLLM_PLUGINS"].split(",")))

    def test_git_failure(self):
        self.failure("commit_sources")

    def test_cold_failure(self):
        self.run.independent_cold_verify.return_value = False
        with self.assertRaises(Rejected):
            self.evaluate()
        self.assertIn("tx_commit", self.commands)
        self.run.accept_metrics.assert_not_called()

    def test_generation(self):
        self.client.generation = "other"
        with self.assertRaises(RecoveryRequired):
            self.evaluate()
        self.assertNotIn("tx_stage", self.commands)

    def test_launch(self):
        env = dict(VLLM_PLUGINS="ascend,platform")
        cmd, out = launch(
            self.client,
            "python",
            ["model", "--worker-extension-cls", "old"],
            env,
            self.run.run_dir,
            "secret",
        )
        self.assertEqual(cmd.count("--worker-extension-cls"), 1)
        self.assertIn("serve", cmd)
        self.assertNotIn("old", cmd)
        self.assertEqual(out["VLLM_PLUGINS"], "ascend,platform,vahs_engine_hooks,vahs_control")
        self.assertEqual(out["VAHS_ENGINE_GENERATION"], "generation")
        self.assertEqual(out["VLLM_WORKER_MULTIPROC_METHOD"], "spawn")
        self.assertEqual(list(self.run.engine_dir.iterdir()), [])
        for opts in (dict(custom=True), dict(enabled=False), dict(backend="sglang")):
            self.assertIsNone(launch(self.client, "python", [], env, self.run.run_dir, "secret", **opts))

    def test_merge(self):
        merged = intent(
            "Base",
            modules=["x"],
            slots={"policy": "y"},
            launch_updates={"max_num_seqs": 4},
            native_artifacts=["ref"],
        )
        self.assertEqual(
            (merged.modules, merged.native_artifacts, merged.launch_updates["max_num_seqs"]),
            (("x",), ("ref",), 4),
        )


class Wire(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, native):
        from contextlib import nullcontext
        from vllm_ascend_hotswap.adapters.vllm_ascend import HybridRsiVllmExtension
        from vllm_ascend_hotswap.core.types import digest, to_wire

        f = fixtures.Transactions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        ext = HybridRsiVllmExtension()
        ext.model_runner, ext.vllm_config, ext.rank = f.runner, f.cfg, 0
        f.torch.inference_mode = nullcontext

        async def call(method, *args):
            base = dict(ok=True, dp_rank=0)
            if method == "orsi_drain_status":
                return [dict(base, running=0, waiting=0, unfinished=0, batch_queue=0)]
            if method in ("orsi_flush_cache", "orsi_reclaim_host_memory", "orsi_get_sched"):
                return [base]
            name, timeout, params, kw = args
            result = getattr(ext, name)(*params, **kw)
            f.w = ext._hybridrsi
            return [[result]]

        async def generate(*args):
            for _ in range(2):
                f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC)
            if args[1].logprobs:
                row = {k: NS(rank=k, logprob=-float(k)) for k in range(1, 21)}
                yield NS(outputs=[NS(token_ids=[1] * 16, logprobs=[row] * 16)])
            else:
                yield NS(outputs=[NS(token_ids=[1])])

        client = NS(engine_core=NS(call_utility_all_async=call), generate=generate)
        app = NS(state=NS(engine_client=client), routes=[], add_middleware=Mock())
        routes = {}

        def add(path, fn, methods):
            routes[path] = fn
            app.routes.append(NS(path=path))

        app.add_api_route = add

        async def invoke(action, alias=False, **kwargs):
            async def payload():
                return dict(action=action, **kwargs)

            req = NS(headers={"authorization": "Bearer trial"}, json=payload, app=app)
            return await routes["/orsi/control" if alias else "/vahs/v2/control"](req)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                VAHS_ENABLED="1",
                VAHS_PLUGIN_MODE="native" if native else "compat",
                VAHS_CMD_DIR=tmp,
                VAHS_CONTROL_TOKEN="trial",
            ),
            patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
            patch.object(Path, "read_text", return_value="(proc) " + "1 " * 24),
            patch.object(os, "readlink", return_value="ns"),
        ):
            if native:
                plugin = endpoint.VahsControlEndpointPlugin()
                plugin.attach_router(app)
                await plugin.init_state(client, app.state, NS())
            else:
                attach_control(app)
            probes = [dict(id="p", prompts=["q"], max_tokens=1, expected_digest=digest([[1]]))]
            probes.append(
                dict(
                    id="numeric",
                    prompts=["q"] * 16,
                    max_tokens=16,
                    expected_digest=digest([[1] * 16] * 16),
                    expected_top20=[[[(k, -float(k)) for k in range(1, 21)]] * 16] * 16,
                )
            )
            row = await invoke("tx_stage", probes=probes, restore_probes=probes, intent=to_wire(f.intent))
            self.addCleanup(app.state.vahs.close)
            gate = app.add_middleware.call_args.kwargs["gate"]
            self.assertTrue(gate.open.is_set() and not gate.failed)
            self.assertEqual(await invoke("tx_status", alias=True), dict(head="Base", pending=True))
            with self.assertRaises(HTTPException):
                await invoke("sleep")
            t = row["tx_id"]
            await invoke("tx_observe_start", tx_id=t)
            f.runner.cudagraph_manager.run_fullgraph(fixtures.DESC)
            evidence = await invoke("tx_observe_stop", tx_id=t, alias=True)
            self.assertEqual(evidence["ranks"][0]["graph_replays"], 1)
            self.assertFalse(f.w.verify_stack)
            self.assertEqual((await invoke("tx_abort", tx_id=t))["state"], "RESTORED")
            self.assertTrue(gate.open.is_set() and not gate.failed)
            f.clean()

    async def test_native(self):
        await self.exercise(True)

    async def test_compat(self):
        await self.exercise(False)
