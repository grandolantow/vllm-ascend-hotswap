"""Probe the installed serving implementation, including vendor release candidates."""

import inspect
import logging
import os
from importlib import import_module

log = logging.getLogger(__name__)


def server_entry():
    for name in ("vllm.entrypoints.launchers.api_server.entry", "vllm.entrypoints.openai.api_server"):
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name and not (name == exc.name or name.startswith(exc.name + ".")):
                raise  # Broken dependencies must not silently select compat.
    return None


def source_of(obj):
    if obj is None:
        return ""
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return ""


def probe():
    plugins = import_module("vllm.plugins")
    loader = getattr(plugins, "load_endpoint_plugins", None)
    group = getattr(plugins, "ENDPOINT_PLUGINS_GROUP", None)
    if loader is None and group is None:
        return dict(loader=False, interface=False, server=False)
    if not callable(loader) or group != "vllm.endpoint_plugins":
        raise RuntimeError("incomplete vLLM endpoint plugin loader")
    interface = import_module("vllm.plugins.endpoint_plugins.interface").EndpointPlugin
    if not callable(getattr(interface, "attach_router", None)) or not callable(
        getattr(interface, "init_state", None)
    ):
        raise RuntimeError("invalid endpoint interface")
    entry = server_entry()
    source = source_of(entry)
    build = source_of(getattr(entry, "build_app", None))
    init = source_of(getattr(entry, "init_app_state", None))
    calls = all(k in source for k in ("load_endpoint_plugins", "attach_router", "init_state")) or (
        ("attach_endpoint_plugins(" in build or "attach_router(" in build)
        and ("init_endpoint_plugins_state(" in init or "init_state(" in init)
    )
    if calls and os.getenv("VAHS_PLUGIN_MODE") == "native" and os.getenv("VAHS_ENABLED") == "1":
        found = [p for p in loader(("generate",)) if p.name == "vahs_control"]
        if len(found) != 1 or not isinstance(found[0], VahsControlEndpointPlugin):
            raise RuntimeError("VAHS endpoint not loaded")
    return dict(
        loader=True,
        interface=True,
        server=calls,
        lifecycle=tuple(n for n in ("start", "stop") if hasattr(interface, n)),
    )


def detect_mode():
    info = probe()
    mode = "native" if info["loader"] and info["server"] else "compat"
    log.warning("plugin_mode=%s detected=%s", mode, info)
    return mode


class VahsControlEndpointPlugin:
    name = "vahs_control"
    required_tasks = ("generate",)

    def attach_router(self, app, *args, **kwargs):
        if os.getenv("VAHS_ENABLED") != "1" or os.getenv("VAHS_PLUGIN_MODE") != "native":
            return
        from ..cli import attach_control

        attach_control(app, native=True)
        self.app = app
        self._verify()

    def _verify(self):
        paths = [r.path for r in self.app.routes]
        if any(paths.count(path) != 1 for path in ("/orsi/control", "/vahs/v2/control")):
            raise RuntimeError("missing or duplicate VAHS endpoint")

    async def init_state(self, engine_client, state, args):
        if os.getenv("VAHS_ENABLED") != "1" or os.getenv("VAHS_PLUGIN_MODE") != "native":
            return
        if not getattr(self, "app", None) or not engine_client:
            raise RuntimeError("VAHS endpoint was not attached")
        self._verify()
        state.engine_client = engine_client
        log.warning("plugin_mode=native attached=true loader=true")

    async def start(self, *args, **kwargs):
        if hasattr(self, "app"):
            self._verify()

    async def stop(self, *args, **kwargs):
        if hasattr(self, "app") and hasattr(self.app.state, "vahs"):
            self.app.state.vahs.close()
