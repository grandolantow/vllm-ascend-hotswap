"""Native vLLM & vLLM-Ascend worker extension for Tier-1B / Tier-2 hot-code + ACLGraph recapture.

Integrates `vllm-ascend-hotswap` upgrades while retaining full RedRSI-Serve worker contracts:
1. Single canonical import from `hot_hook_utils` (fixes P1-1 dual-module counter split).
2. Retains the accepted Ascend V2 graph generation for rollback, and uses the native release path
   (`graph_manager.release_graphs()` + `AclGraphSleepWakeupManager.sleep()` +
   `current_platform.reset_global_graph_pool()` + `BreakableACLGraphWrapper._all_instances`
   pool rebind + `runner.capture_model()`), avoiding `NPUCachingAllocator use_count > 0`
   crashes during in-place ACLGraph recapture.
3. Isolated `run_dir/hot_sources/` + `linecache` for `@triton.jit` hot-compile without
   mutating `/vllm-workspace`, plus live `CustomOp._forward_method` instance rebinding.
4. Preserves `operator_probe`, `profile_detach`, `hook_install_{pid}.json`, and full
   `ping` identity/metadata fields required by RedRSI-Serve.
"""

from collections import deque
import contextlib
import enum
import gc
import importlib
import inspect
import json
import linecache
import os
import pathlib
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from hot_hook_utils import (
        _CALL_COUNTS, _CAPTURE_CALL_COUNTS, _INFER_CALL_COUNTS,
        _ColdImportRequiredError,
        _EAGER_CALL_COUNTS,
        _changed_module_code,
        _disable_call_counters,
        _wrap_callable_with_counter,
    )
except ImportError:
    from redrsi_serve.hot_hook_utils import (
        _CALL_COUNTS, _CAPTURE_CALL_COUNTS, _INFER_CALL_COUNTS,
        _ColdImportRequiredError,
        _EAGER_CALL_COUNTS,
        _changed_module_code,
        _disable_call_counters,
        _wrap_callable_with_counter,
    )

_VLLM_ACTIVE_RESTORERS: List[Callable[[], None]] = []
_VLLM_GRAPH_RECAPTURED_DIRTY: bool = False


_DEVICE_MARKERS = {}
_EVENTS = deque(maxlen=64)
_COUNTERS = dict(graph_replays=0, decode_python_calls=0, last_sleep_hbm_mb=None)


def _event(event, **detail):
    _EVENTS.append(dict(seq=_EVENTS[-1]["seq"] + 1 if _EVENTS else 1, event=event, detail=detail))


def _watch(obj, name, after):
    original = getattr(obj, name, None)
    if not callable(original) or getattr(original, "_orsi_watched", False):
        return

    def watched(*args, **kwargs):
        result = original(*args, **kwargs)
        after()
        return result

    watched._orsi_watched = True
    try:
        setattr(obj, name, watched)
    except (AttributeError, TypeError):
        pass  # Read-only graph manager. No replay credit.


def _monitor(worker, npu):
    def slept():
        _COUNTERS["last_sleep_hbm_mb"] = _npu_snapshot(npu).get("dev_used_mb")
        _event("sleep_enter")

    if npu is not None:
        _watch(worker, "sleep", slept)
        _watch(worker, "wake_up", lambda: _event("wake_done"))

    def replay():
        _COUNTERS["graph_replays"] += 1

    for _, manager in _graph_managers(getattr(worker, "model_runner", None)):
        _watch(manager, "run_fullgraph", replay)


def _mark(name, x):
    import torch
    # An eager prefill must never increment the in-graph witness.
    if torch.npu.is_current_stream_capturing():
        _DEVICE_MARKERS[name].add_(1)
    elif x.shape[0] in (1, 2, 4, 8):
        _COUNTERS["decode_python_calls"] += 1


_GRAPH_MAPS = ("graphs", "_graphs", "concrete_cudagraph_entries", "concrete_aclgraph_entries")
_GRAPH_OWNERS = ("speculator", "drafter", "draft_model_runner", "cudagraph_dispatcher",
                 "cudagraph_manager", "aclgraph_manager", "graph_manager")


def _graph_managers(runner):
    """Follow runner graph owners, including arbitrarily named managers on speculators."""
    seen = set()

    def visit(obj, path):
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple, dict)):
            for key, child in (obj.items() if isinstance(obj, dict) else enumerate(obj)):
                yield from visit(child, f"{path}[{key}]")
            return
        if callable(getattr(obj, "release_graphs", None)) or any(
            isinstance(getattr(obj, name, None), dict) for name in _GRAPH_MAPS
        ):
            yield path, obj
        attrs = getattr(obj, "__dict__", {})
        for name in dict.fromkeys((*_GRAPH_OWNERS, *attrs)):
            if name in _GRAPH_MAPS or name in ("release_graphs", "capture_model"):
                continue
            if inspect.getattr_static(obj, name, None) is None:
                continue
            child = getattr(obj, name)
            if (name in _GRAPH_OWNERS or "graph" in name.lower()
                    or inspect.getattr_static(child, "release_graphs", None) is not None
                    or any(isinstance(inspect.getattr_static(child, k, None), dict) for k in _GRAPH_MAPS)):
                yield from visit(child, f"{path}.{name}")

    yield from visit(runner, "runner")


def _wrapper_instances():
    seen = set()
    for module, name, registry in (
        ("vllm.compilation.cuda_graph", "CUDAGraphWrapper", "_all_instances"),
        ("vllm.compilation.breakable_cudagraph", "BreakableCUDAGraphWrapper", "_all_instances"),
        ("vllm_ascend.compilation.breakable_aclgraph", "BreakableACLGraphWrapper", "_all_instances"),
        ("vllm_ascend.compilation.acl_graph", None, "_acl_graph_wrappers"),
    ):
        owner = sys.modules.get(module)
        if name:
            owner = getattr(owner, name, None)
        # BreakableACLGraphWrapper inherits the CUDA registry.
        for wrapper in list(getattr(owner, registry, ()) or ()):
            if id(wrapper) not in seen:
                seen.add(id(wrapper))
                yield wrapper


def _graph_count(manager):
    return sum(len(d) for k in _GRAPH_MAPS if isinstance(d := getattr(manager, k, None), dict))


def _pool_summary(device):
    """Aggregate only scalar counts. A freeable private pool can still reserve blocks."""
    pools = {}
    for seg in device.memory_snapshot():
        pool = seg.get("segment_pool_id")
        if isinstance(pool, (list, tuple)):
            pool = tuple(pool)
        key = f"{seg.get('device', '?')}/{pool if pool is not None else 'unknown'}"
        item = pools.setdefault(key, dict(segments=0, expandable=0, reserved_bytes=0,
                                          active_bytes=0, largest_idle_large_block_bytes=0))
        item["segments"] += 1
        item["expandable"] += int(bool(seg.get("is_expandable")))
        item["reserved_bytes"] += seg["total_size"]
        item["active_bytes"] += seg["active_size"]
        if seg.get("segment_type") == "large":
            idle = max((b["size"] for b in seg["blocks"] if b["state"] == "inactive"), default=0)
            item["largest_idle_large_block_bytes"] = max(item["largest_idle_large_block_bytes"], idle)
    return pools


def _npu_snapshot(device, *, pools=False):
    """Control-plane samples only. Missing allocator metrics must not look like zeros."""
    out = {}
    if device is None:
        return out
    for key, method in (("alloc_mb", "memory_allocated"), ("res_mb", "memory_reserved"),
                        ("dev_used_mb", "mem_get_info"), ("allocator", "memory_stats"),
                        ("stream", "current_stream")):
        fn = getattr(device, method, None)
        if not callable(fn):
            continue
        try:
            value = fn()
            if key == "allocator":
                out[key] = {k: value[k] for k in (
                    "segment.all.current", "segment.all.allocated", "segment.all.freed",
                    "reserved_bytes.all.allocated", "reserved_bytes.all.freed",
                    "inactive_split_bytes.all.current", "num_alloc_retries", "num_ooms",
                    "num_device_alloc", "num_device_free",
                ) if k in value}
            elif key == "stream":
                out[key] = str(getattr(value, "stream_id", value))
            elif key == "dev_used_mb":
                free, total = value
                out[key] = round((total - free) / 2**20, 2)
                out["device_total_mb"] = round(total / 2**20, 2)
            else:
                out[key] = round(value / 2**20, 2)
        except Exception as exc:
            out.setdefault("errors", {})[method] = str(exc)[:200]
    if hasattr(os, "sched_getaffinity"):
        try:
            out["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        except OSError as exc:
            out.setdefault("errors", {})["cpu_affinity"] = str(exc)
    if pools:
        try:
            out["pools"] = _pool_summary(device)
        except Exception as exc:
            out.setdefault("errors", {})["memory_snapshot"] = str(exc)[:200]
    counters = getattr(sys.modules.get("torch._dynamo.utils"), "counters", None)
    if isinstance(counters, dict):
        out["dynamo"] = {name: counters.get(group, {}).get(name, 0)
                         for group, name in (("frames", "total"), ("stats", "unique_graphs"))}
    out["gc_frozen"] = gc.get_freeze_count()
    out["gc_collections"] = [gen["collections"] for gen in gc.get_stats()]
    out["torch_npu_version"] = str(getattr(sys.modules.get("torch_npu"), "__version__", "unknown"))
    return out


def _temporary_attr(stack, obj, name, value):
    """Restore local attributes and unshadow inherited methods on every exit."""
    local = name in vars(obj)
    old = vars(obj).get(name)
    setattr(obj, name, value)
    if local:
        stack.callback(setattr, obj, name, old)
    else:
        stack.callback(delattr, obj, name)


@contextlib.contextmanager
def _capture_cache_scope(torch, policy, diag, managers):
    """Optional A/B for device-cache eviction. Never intercept allocator retries or host GC."""
    diag["cache_policy"] = policy
    if policy == "native":
        yield
        return
    if policy not in ("observe", "preserve"):
        raise ValueError(f"unknown ACL capture cache policy: {policy}")
    owner = threading.get_ident()
    calls = diag["empty_cache_calls"] = {}
    seen = set()

    def intercept(fn, key):
        def call(*args, **kwargs):
            if threading.get_ident() != owner:
                return fn(*args, **kwargs)
            calls[key] += 1
            first = "first_empty_cache" not in diag
            if first:
                diag["first_empty_cache"] = {"api": key, "before": _npu_snapshot(torch.npu)}
            if policy == "preserve":
                # Retain the device barrier while removing explicit Python cache eviction.
                torch.npu.synchronize()
                result = None
            else:
                result = fn(*args, **kwargs)
            if first:
                diag["first_empty_cache"]["after"] = _npu_snapshot(torch.npu)
            return result
        return call

    def trace_stream(select, path, manager):
        def wrapped(*args, **kwargs):
            selected = select(*args, **kwargs)
            try:
                current = torch.npu.current_stream()
                update = getattr(manager, "update_stream", None)
                ids = [str(getattr(x, "stream_id", x)) for x in (current, selected, update)]
                streams = diag.setdefault("capture_streams", {}).setdefault(path, [])
                if ids not in streams:
                    streams.append(ids)
            except Exception as exc:
                diag["capture_stream_error"] = str(exc)[:200]
            return selected
        return wrapped

    with contextlib.ExitStack() as stack:
        for path, manager in managers:
            select = getattr(manager, "_capture_stream", None)
            if callable(select):
                _temporary_attr(stack, manager, "_capture_stream", trace_stream(select, path, manager))
        for name, module in (("torch.accelerator", getattr(torch, "accelerator", None)),
                             ("torch.npu", getattr(torch, "npu", None)),
                             ("torch_npu.npu", sys.modules.get("torch_npu.npu"))):
            fn = getattr(module, "empty_cache", None)
            if not callable(fn) or id(module) in seen:
                continue
            seen.add(id(module))
            calls[name] = 0
            # ACLGraphWrapper may nest its own gc_disable patch inside this scope.
            _temporary_attr(stack, module, "empty_cache", intercept(fn, name))
        yield


def _full_graph_summary(manager):
    """Legacy GraphParams can all be empty when updates live on UpdatableGraph."""
    counts = {}
    for desc, graph in manager.graphs.items():
        key = str(getattr(desc, "num_tokens", desc))
        tasks = getattr(graph, "tasks", None)
        resources = getattr(graph, "capture_resources", None)
        signature = (type(graph).__name__, len(tasks) if tasks is not None else None,
                     len(resources) if resources is not None else None)
        counts.setdefault(signature, []).append(key)
    return [dict(type=kind, tasks=tasks, resources=resources, tokens=tokens)
            for (kind, tasks, resources), tokens in counts.items()]


class _AclStepProbe:
    """Opt-in, bounded C1 diagnostic. No per-step hooks outside a get_stats window."""

    def __init__(self, runner, npu, events):
        self.npu = npu
        self.events = events
        self.timing_error = None
        self.rows = []
        self.dropped = 0
        self.shape = "unknown"
        self.stack = contextlib.ExitStack()
        if events and not callable(getattr(npu, "Event", None)):
            raise RuntimeError("NPU timing events unavailable")
        with contextlib.ExitStack() as setup:
            setup.callback(self.stack.close)
            prepare = runner._prepare_inputs_impl

            def observe_batch(scheduler_output, batch_req_state, batch_desc):
                self.shape = f"{batch_desc.cg_mode}/{batch_req_state.num_tokens}->{batch_desc.num_tokens}"
                return prepare(scheduler_output, batch_req_state, batch_desc)

            _temporary_attr(self.stack, runner, "_prepare_inputs_impl", observe_batch)
            self._time(runner, "execute_model", "target_step")
            for path, manager in _graph_managers(runner):
                if callable(getattr(manager, "run_fullgraph", None)):
                    self._time(manager, "run_fullgraph", path + ".full")
                    for desc, graph in manager.graphs.items():
                        # Only install instance hooks on Python UpdatableGraph objects.
                        # replay() can wait for updates, so these intervals can overlap.
                        if hasattr(graph, "tasks") and callable(getattr(graph, "update", None)):
                            if callable(getattr(graph, "replay", None)):
                                self._time(graph, "replay", path + ".replay", desc)
                            self._time(graph, "update", path + ".update", desc, manager.update_stream)
            setup.pop_all()

    def _time(self, obj, name, stage, fixed_desc=None, stream=None):
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            if self.timing_error is not None or len(self.rows) >= 1024:
                self.dropped += 1
                return original(*args, **kwargs)
            if name == "execute_model":
                self.shape = "unknown"
            begin = end = None
            if self.events:
                try:
                    begin = self.npu.Event(enable_timing=True)
                    end = self.npu.Event(enable_timing=True)
                    begin.record(stream)
                except Exception as exc:
                    self.timing_error = str(exc)
                    return original(*args, **kwargs)
            start = time.perf_counter_ns()
            result = original(*args, **kwargs)
            elapsed = time.perf_counter_ns() - start
            if self.events:
                try:
                    end.record(stream)
                except Exception as exc:
                    self.timing_error = str(exc)
                    return result
            desc = fixed_desc if fixed_desc is not None else (args[0] if args else kwargs.get("desc"))
            shape = self.shape if name == "execute_model" else str(getattr(desc, "num_tokens", desc))
            self.rows.append((stage + "/" + shape, elapsed, begin, end))
            return result

        _temporary_attr(self.stack, obj, name, timed)

    def finish(self):
        self.stack.close()
        if self.events:
            self.npu.synchronize()  # One drain after the window, never per token.
        if self.timing_error is not None:
            raise RuntimeError(f"event recording failed: {self.timing_error}")
        groups = {}
        for key, elapsed, begin, end in self.rows:
            item = groups.setdefault(key, {"calls": 0, "host_ms": 0.0})
            item["calls"] += 1
            item["host_ms"] += elapsed / 1e6
            if self.events:
                item["stream_ms"] = item.get("stream_ms", 0.0) + begin.elapsed_time(end)
        return {"stages": groups, "dropped": self.dropped, "events": self.events}


def _acl_restore_exclusion(runner, managers, platform, acl, device, config):
    """Only reuse recordings with known storage ownership on the Ascend V2 runner."""
    if os.environ.get("OPEN_RSI_ACL_GRAPH_ROLLBACK", "restore") != "restore":
        return "disabled"
    main = getattr(runner, "cudagraph_manager", None)
    if type(main).__module__ != "vllm_ascend.worker.v2.aclgraph_utils":
        return "not_ascend_v2"
    # Inductor graph partitions can reclaim earlier recordings' storages
    # during capture. The encoder has its own separate graph lifecycle.
    if getattr(getattr(config, "compilation_config", None), "use_inductor_graph_partition", False):
        return "inductor_graph_partition"
    encoder = getattr(getattr(runner, "model_state", None), "encoder_runner", None)
    if getattr(encoder, "cudagraph_manager", None) is not None:
        return "separate_encoder_graphs"
    if (device is None or acl is None or config is None
            or not callable(getattr(platform, "graph_pool_handle", None))
            or not hasattr(type(platform), "_global_graph_pool")):
        return "missing_acl_runtime"
    if not getattr(main, "graphs", None) or not all(
        isinstance(getattr(m, "graphs", None), dict) for _, m in managers
    ):
        return "unsupported_graph_storage"
    return None


class _AcceptedAclGraphs:
    """One in-flight V2 generation. Keep graph-owned storage alive, never copy device tensors."""

    def __init__(self, runner, managers, platform, acl, device):
        self.runner = runner
        self.device = device
        self.platform = platform
        self.pool = platform.get_global_graph_pool()
        self.candidate_pool = None
        self.cache_policy = os.environ.get("OPEN_RSI_ACL_CAPTURE_CACHE", "native")
        self.acl = acl
        self.managers = dict(managers)
        self.wrappers = list(_wrapper_instances())
        self.bindings = [(obj, name, vars(obj)[name])
                         for obj in (runner, getattr(runner, "speculator", None), *self.managers.values())
                         if obj is not None
                         for name in ("model", "input_buffers", "block_tables", "update_stream", "kv_caches")
                         if name in vars(obj)]
        self.dispatch = self._decode_dispatch()
        self.fields = []
        self.tables = []
        self.graphs = {}
        self.wrapper_entries = []
        self.params = {}
        # release_graphs() also clears breakable entries globally. Snapshot ALL
        # tables before the first release, including both draft phases.
        for path, manager in managers:
            self._remember(manager, ("pool", "_graphs_captured", "hidden_states",
                                     "aux_hidden_states", "intermediate_tensors",
                                     "use_aux_hidden_state_outputs"))
            self.graphs[path] = self._save_table(manager, "graphs")
        for wrapper in self.wrappers:
            self._remember(wrapper, ("graph_pool", "first_run_finished"))
            for key in ("entries", "concrete_aclgraph_entries", "concrete_cudagraph_entries"):
                if isinstance(vars(wrapper).get(key), dict):
                    self.wrapper_entries.append((wrapper, key, self._save_table(wrapper, key)))
        for key in ("_graph_params", "_draft_graph_prefill_params", "_draft_graph_params"):
            params = getattr(acl, key, None)
            if params is not None:
                self.params[key] = params
                # sleep() replaces per-size lists and workspace references, not their contents.
                for field in ("events", "handles", "attn_params", "workspaces"):
                    self._save_table(params, field)

    def memory(self):
        return _npu_snapshot(self.device, pools=self.cache_policy in ("observe", "preserve"))

    def _remember(self, obj, names):
        for name in names:
            if name not in vars(obj):
                continue
            self.fields.append((obj, name, vars(obj)[name]))

    def _save_table(self, obj, name):
        table = getattr(obj, name)
        saved = table.copy()
        self.fields.append((obj, name, table))
        self.tables.append((table, saved))
        return saved

    def set_pool(self, pool):
        # Do not write an instance attribute that shadows the class singleton.
        type(self.platform)._global_graph_pool = pool
        if self.platform.get_global_graph_pool() != pool:
            raise RuntimeError("global ACL graph pool did not switch")

    def _decode_dispatch(self):
        # Pure v0.32 descriptor lookup, no replay, synchronization or per-step hooks.
        result = {}
        for path, manager in self.managers.items():
            q = getattr(manager, "decode_query_len", None)
            if isinstance(q, int) and q > 0 and callable(getattr(manager, "dispatch", None)):
                result[path] = {}
                for n in (1, 8):
                    desc = manager.dispatch(n, n * q, q, 0, max_query_len=q)
                    result[path][str(n)] = [str(desc.cg_mode), desc.num_tokens, desc.num_reqs]
        return result

    def _check_owners(self):
        for obj, name, expected in self.bindings:
            if getattr(obj, name) is not expected:
                raise RuntimeError(f"ACL graph binding changed: {name}")
        current = dict(_graph_managers(self.runner))
        if current.keys() != self.managers.keys() or any(current[k] is not m for k, m in self.managers.items()):
            raise RuntimeError("ACL graph manager topology changed")
        if {id(w) for w in _wrapper_instances()} != {id(w) for w in self.wrappers}:
            raise RuntimeError("ACL graph wrapper topology changed")
        if any(getattr(self.acl, key) is not p for key, p in self.params.items()):
            raise RuntimeError("ACL graph parameter container replaced")

    def validate(self, pool, *, restored=False):
        self._check_owners()
        if self.platform.get_global_graph_pool() != pool:
            raise RuntimeError("global ACL graph pool mismatch")
        for path, m in self.managers.items():
            old = self.graphs[path]
            if old.keys() != m.graphs.keys() or (old and not m._graphs_captured):
                raise RuntimeError(f"ACL graph descriptor/dispatch mismatch: {path}")
            if any((m.graphs[k] is old[k]) != restored for k in old):
                raise RuntimeError(f"wrong ACL graph generation: {path}")
            if old and m.pool != pool:
                raise RuntimeError(f"ACL graph pool mismatch: {path}")
        for wrapper, key, old in self.wrapper_entries:
            entries = getattr(wrapper, key)
            if not old.keys() <= entries.keys() or any((entries[k] is old[k]) != restored for k in old):
                raise RuntimeError(f"ACL wrapper descriptor/generation mismatch: {key}")
        if self._decode_dispatch() != self.dispatch:
            raise RuntimeError("ACL uniform decode dispatch changed")
        if any(w.graph_pool != pool for w in self.wrappers if hasattr(w, "graph_pool")):
            raise RuntimeError("ACL wrapper pool mismatch")

    def summary(self):
        return {
            "pool": repr(self.platform.get_global_graph_pool()),
            "managers": {path: len(m.graphs) for path, m in self.managers.items()},
            "uniform_decode_probe": self._decode_dispatch(),
            "full_graph_signatures": {path: _full_graph_summary(m) for path, m in self.managers.items()},
            "wrappers": len(self.wrappers),
            "entries": sum(len(getattr(w, key)) for w, key, _ in self.wrapper_entries),
            "params": {name: {key: sum(len(v) for v in getattr(p, key).values())
                              for key in ("events", "handles", "attn_params")}
                       for name, p in self.params.items()},
        }

    def restore(self):
        self.device.synchronize()
        self._check_owners()  # Never install graphs whose static inputs may have moved.
        before = self.memory()
        self.set_pool(self.pool)
        for obj, key, value in self.fields:
            setattr(obj, key, value)
        for table, saved in self.tables:
            table.clear()
            table.update(saved)
        self.validate(self.pool, restored=True)
        self.device.synchronize()
        counts = {k: len(v) for k, v in self.graphs.items()}
        return dict(strategy="restore_accepted_acl_graphs", restored_managers=counts,
                    restored_state=self.summary(), before_restore=before,
                    after_restore=self.memory(),
                    restored_graphs=sum(counts.values()), restored_pool_repr=repr(self.pool))


class RSIWorkerExtension:
    def _vllm_uses_captured_graphs(self) -> bool:
        if bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)):
            return False
        g_mode = str(
            getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "NONE") or "NONE"
        ).upper()
        return g_mode not in ("NONE", "0", "CUDAGRAPHMODE.NONE", "")

    def _has_vllm_graphs(self):
        return (self._vllm_uses_captured_graphs()
                or any(_graph_count(m) for _, m in _graph_managers(getattr(self, "model_runner", None)))
                or any(_graph_count(w) for w in _wrapper_instances()))

    def _clear_and_recapture_vllm_graphs(self, *, retain_accepted=False) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Clear CUDAGraph/ACLGraph/BreakableACLGraph wrappers, renew torch_npu pool, and recapture in-place."""
        diag: Dict[str, Any] = {"strategy": "none", "cleared_wrappers": 0, "pool_renewed": False}
        try:
            return self._recapture_checked(diag, retain_accepted)
        except Exception as exc:
            diag["error"] = f"{type(exc).__name__}: {exc}"
            return False, [], diag

    def _recapture_checked(self, diag, retain_accepted):
        runner = getattr(self, "model_runner", None)
        managers = list(_graph_managers(runner))
        if not self._has_vllm_graphs():
            return False, [], diag
        if not callable(getattr(runner, "capture_model", None)):
            raise RuntimeError("runner.capture_model unavailable")

        torch = sys.modules.get("torch")
        device = getattr(torch, "npu", None)
        if device is None and str(getattr(self, "device", "")).startswith("cuda"):
            device = torch.cuda
        if device is not None:
            device.synchronize()

        t_rec0 = time.monotonic()
        cleared = 0
        graph_manager = getattr(runner, "cudagraph_manager", None)
        vllm_cfg = getattr(runner, "vllm_config", None) or getattr(self, "vllm_config", None)

        plat_mod = sys.modules.get("vllm.platforms")
        cur_plat = getattr(plat_mod, "current_platform", None)
        acg_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
        saved = None
        if retain_accepted:
            diag["accepted_graphs_retained"] = False
            diag["restore_exclusion"] = _acl_restore_exclusion(
                runner, managers, cur_plat, acg_mod, device, vllm_cfg
            )
        if retain_accepted and not diag["restore_exclusion"]:
            saved = _AcceptedAclGraphs(runner, managers, cur_plat, acg_mod, device)
            saved.validate(saved.pool, restored=True)
            diag["accepted_state"] = saved.summary()
            diag["before_clear"] = saved.memory()
            self._orsi_accepted_graphs = saved
            diag["accepted_graphs_retained"] = True

        cfg_ctx = contextlib.nullcontext()
        if vllm_cfg is not None:
            try:
                from vllm.config import set_current_vllm_config
                cfg_ctx = set_current_vllm_config(vllm_cfg)
            except ImportError:
                pass
        inf_ctx = (
            torch.inference_mode()
            if (torch is not None and hasattr(torch, "inference_mode"))
            else contextlib.nullcontext()
        )

        with cfg_ctx, inf_ctx:
            diag.update(strategy="generic_sweep", cleared_managers={}, cleared_main=0, cleared_speculator=0)
            for path, manager in managers:
                count = _graph_count(manager)
                diag["cleared_managers"][path] = count
                auxiliary = any(k in path for k in ("speculator", "drafter", "draft_model_runner"))
                diag["cleared_speculator" if auxiliary else "cleared_main"] += count
                cleared += count
                release = getattr(manager, "release_graphs", None)
                if callable(release):
                    release()
                for key in _GRAPH_MAPS:
                    entries = getattr(manager, key, None)
                    if isinstance(entries, dict):
                        entries.clear()
                if hasattr(manager, "_graphs_captured"):
                    manager._graphs_captured = False
            if vllm_cfg is not None and callable(getattr(graph_manager, "release_graphs", None)):
                try:
                    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
                except ImportError:
                    if saved is not None:
                        raise
                else:
                    AclGraphSleepWakeupManager(vllm_cfg, lambda: runner).sleep()
                    diag["strategy"] = "vllm_ascend_v2_native"

            for module, name in (
                ("vllm.compilation.cuda_graph", "CUDAGraphWrapper"),
                ("vllm.compilation.breakable_cudagraph", "BreakableCUDAGraphWrapper"),
                ("vllm_ascend.compilation.breakable_aclgraph", "BreakableACLGraphWrapper"),
            ):
                cls = getattr(sys.modules.get(module), name, None)
                if callable(getattr(cls, "clear_all_graphs", None)):
                    cls.clear_all_graphs()

            if acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
                for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ()):
                    entries = getattr(w, "concrete_aclgraph_entries", None)
                    if isinstance(entries, dict) and entries:
                        cleared += len(entries)
                        entries.clear()
                    if hasattr(w, "first_run_finished"):
                        w.first_run_finished = False

            gc.collect()
            if device is not None:
                device.synchronize()

            # Renew global graph pool handle (prevents NPUCachingAllocator `use_count > 0` crash)
            old_pool = getattr(graph_manager, "pool", None) if graph_manager is not None else None
            fresh_pool = None
            try:
                if saved is not None:
                    fresh_pool = cur_plat.graph_pool_handle()
                    if fresh_pool is None or fresh_pool == saved.pool:
                        raise RuntimeError("candidate requires a separate ACL graph pool")
                    saved.candidate_pool = fresh_pool
                    saved.set_pool(fresh_pool)
                    diag["pool_reset_method"] = "isolated_candidate"
                elif cur_plat is not None:
                    reset_fn = getattr(cur_plat, "reset_global_graph_pool", None)
                    if callable(reset_fn):
                        reset_fn()
                        diag["pool_reset_method"] = "platform.reset_global_graph_pool"
                    else:
                        for cls in type(cur_plat).__mro__:
                            if "_global_graph_pool" in cls.__dict__:
                                setattr(cls, "_global_graph_pool", None)
                        if hasattr(cur_plat, "_global_graph_pool"):
                            try:
                                cur_plat._global_graph_pool = None
                            except Exception:
                                pass
                        diag["pool_reset_method"] = "mro_clear_global_graph_pool"
                    get_fn = getattr(cur_plat, "get_global_graph_pool", None)
                    if callable(get_fn):
                        fresh_pool = get_fn()
                if (
                    (fresh_pool is None or (old_pool is not None and fresh_pool == old_pool))
                    and torch is not None
                    and hasattr(torch, "npu")
                    and hasattr(torch.npu, "graph_pool_handle")
                ):
                    fresh_pool = torch.npu.graph_pool_handle()
                    if cur_plat is not None:
                        for cls in type(cur_plat).__mro__:
                            if "_global_graph_pool" in cls.__dict__:
                                setattr(cls, "_global_graph_pool", fresh_pool)
                    diag["pool_reset_method"] = "torch.npu.graph_pool_handle"

                if fresh_pool is not None:
                    diag["pool_renewed"] = True
                    diag["old_pool_repr"] = repr(old_pool)
                    diag["new_pool_repr"] = repr(fresh_pool)
                    for w in _wrapper_instances():
                        if hasattr(w, "graph_pool"):
                            w.graph_pool = fresh_pool
                    for _, manager in managers:
                        if hasattr(manager, "pool"):
                            manager.pool = fresh_pool
            except Exception as exc:
                diag["pool_renew_error"] = f"{type(exc).__name__}: {exc}"
                raise

            if graph_manager is not None:
                for alias_attr, reset_val in (
                    ("hidden_states", None),
                    ("aux_hidden_states", []),
                    ("intermediate_tensors", None),
                ):
                    if hasattr(graph_manager, alias_attr):
                        setattr(graph_manager, alias_attr, reset_val)

            if saved is not None:
                diag["before_capture"] = saved.memory()
                with _capture_cache_scope(torch, saved.cache_policy, diag, managers):
                    capture_delta = runner.capture_model()
            else:
                capture_delta = runner.capture_model()
            if type(capture_delta) is int:
                diag["capture_free_memory_delta_bytes"] = capture_delta
            if device is not None:
                device.synchronize()

        if saved is not None:
            saved.validate(fresh_pool)
            diag["candidate_state"] = saved.summary()
            diag["after_capture"] = saved.memory()
        counts = {path: _graph_count(m) for path, m in _graph_managers(runner)}
        recaptured_count = sum(counts.values()) + sum(_graph_count(w) for w in _wrapper_instances())
        diag["recaptured_managers"] = counts
        diag["speculator_recaptured_graphs"] = sum(
            n for path, n in counts.items() if any(s in path for s in ("speculator", "drafter", "draft_model_runner"))
        )
        diag["cleared_wrappers"] = cleared
        diag["recaptured_graphs"] = recaptured_count
        diag["recapture_s"] = round(time.monotonic() - t_rec0, 3)
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "GRAPH"))
        if not recaptured_count or any(n and not counts.get(path) for path, n in diag["cleared_managers"].items()):
            raise RuntimeError("missing recaptured graphs")
        return True, [f"vllm:{g_mode}(cleared={cleared},recaptured={recaptured_count})"], diag

    def _hot_code_vllm(self, command: Dict[str, Any]) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY

        if getattr(self, "_orsi_accepted_graphs", None) is not None:
            return {"ok": False, "error": "commit or revert the pending ACL graph transaction first"}
        _CALL_COUNTS.clear()
        _CAPTURE_CALL_COUNTS.clear()
        _INFER_CALL_COUNTS.clear()
        _EAGER_CALL_COUNTS.clear()
        importlib.invalidate_caches()
        t0 = time.monotonic()
        restorers: List[Callable[[], None]] = []
        rebound_symbols: List[str] = []
        touched_classes: List[str] = []
        rebound_instances = 0
        modules_payload = list(command.get("modules") or [])
        want_recapture = bool(command.get("recapture_decode_graph", True))

        # Make `@CustomOp.register` / `@CustomOp.register_oot` / `@PluggableLayer.register(_oot)`
        # idempotent during hot-rebind across vLLM 0.32-0.35+.
        reg_patches: List[Tuple[Any, str, Any]] = []
        custom_op_mod = sys.modules.get("vllm.model_executor.custom_op")
        if custom_op_mod is not None:
            mod_reg = getattr(custom_op_mod, "op_registry", None)
            mod_reg_oot = getattr(custom_op_mod, "op_registry_oot", None)
            for reg_cls_name in ("CustomOp", "PluggableLayer"):
                reg_cls = getattr(custom_op_mod, reg_cls_name, None)
                if reg_cls is None:
                    continue
                for method_name, fallback_dict in (("register", mod_reg), ("register_oot", mod_reg_oot)):
                    orig_raw = reg_cls.__dict__.get(method_name)
                    reg_dict = getattr(reg_cls, "op_registry" if method_name == "register" else "op_registry_oot", None)
                    if not isinstance(reg_dict, dict):
                        reg_dict = fallback_dict
                    if orig_raw is None or not isinstance(reg_dict, dict):
                        continue

                    def _make_idempotent(_orig_raw=orig_raw, _d=reg_dict, _is_oot=(method_name == "register_oot")):
                        def _fn(cls, *args, **kwargs):
                            if _is_oot:
                                _name = kwargs.get("name") if "name" in kwargs else (args[0] if args else None)
                                if callable(_name):
                                    reg_name = getattr(cls, "name", cls.__name__)
                                    if reg_name in _d:
                                        return _name
                                    return _orig_raw.__func__(cls, *args, **kwargs)
                                reg_name = _name or getattr(cls, "name", cls.__name__)
                                if reg_name in _d:
                                    return lambda subcls: subcls
                                return _orig_raw.__func__(cls, *args, **kwargs)
                            name = kwargs.get("name") if "name" in kwargs else (args[0] if args else None)
                            if name in _d:
                                return lambda subcls: subcls
                            return _orig_raw.__func__(cls, *args, **kwargs)

                        return classmethod(_fn)

                    setattr(reg_cls, method_name, _make_idempotent())
                    reg_patches.append((reg_cls, method_name, orig_raw))

        graph_recaptured = False
        graph_stages: List[str] = []
        graph_diag: Dict[str, Any] = {}

        try:
            for m_entry in modules_payload:
                mod_name = str(m_entry["module_name"])
                new_source = str(m_entry["new_source"])
                mod = sys.modules.get(mod_name)
                if mod is None:
                    mod = importlib.import_module(mod_name)
                cmd_root = pathlib.Path(str(command.get("run_dir") or os.environ.get("OPEN_RSI_V12_CMD_DIR") or "/tmp"))
                hot_src_dir = cmd_root / "hot_sources"
                hot_src_dir.mkdir(parents=True, exist_ok=True)
                hot_file_p = hot_src_dir / f"{mod_name.replace('.', '_')}_{time.time_ns()}.py"
                hot_file_p.write_text(new_source, encoding="utf-8")
                file_path = str(hot_file_p)
                linecache.cache[file_path] = (
                    len(new_source.encode("utf-8")),
                    None,
                    new_source.splitlines(keepends=True),
                    file_path,
                )
                old_mod_dict = dict(mod.__dict__)
                exec_ns = dict(mod.__dict__)
                exec_ns["__hsb_mark__"] = _mark
                _event("compile_started", module=mod_name)
                original_source = m_entry.get("original_source")
                code_obj = (
                    _changed_module_code(original_source, new_source, file_path)
                    if original_source is not None
                    else compile(new_source, file_path, "exec")
                )
                exec(code_obj, exec_ns)

                for name, new_val in exec_ns.items():
                    if name.startswith("__") and name.endswith("__"):
                        continue
                    old_val = old_mod_dict.get(name, inspect.Parameter.empty)
                    if old_val is new_val:
                        continue

                    if inspect.isclass(old_val) and inspect.isclass(new_val):
                        if issubclass(old_val, enum.Enum):
                            continue
                        cls_full = f"{mod_name}.{name}"
                        for attr_k, attr_v in new_val.__dict__.items():
                            if attr_k in (
                                "__dict__",
                                "__weakref__",
                                "__doc__",
                                "__module__",
                                "__annotations__",
                                "__slots__",
                            ):
                                continue
                            had_attr = attr_k in old_val.__dict__
                            prev_attr = old_val.__dict__.get(attr_k)
                            if prev_attr is attr_v:
                                continue
                            sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}.{attr_k}"
                            wrapped_attr = _wrap_callable_with_counter(attr_v, sym_tag)
                            try:
                                setattr(old_val, attr_k, wrapped_attr)
                            except (AttributeError, TypeError):
                                continue
                            rebound_symbols.append(sym_tag)
                            touched_classes.append(cls_full)

                            def _restore_cls(c=old_val, k=attr_k, had=had_attr, pv=prev_attr) -> None:
                                if had:
                                    setattr(c, k, pv)
                                else:
                                    try:
                                        delattr(c, k)
                                    except AttributeError:
                                        pass

                            restorers.append(_restore_cls)

                            # Rebind cached `_forward_method` on live CustomOp / PluggableLayer instances!
                            if attr_k in (
                                "forward_oot",
                                "forward_cuda",
                                "forward_native",
                                "forward_hip",
                                "forward_cpu",
                            ):
                                _runner = getattr(self, "model_runner", None)
                                _live_model = getattr(_runner, "model", None) if _runner is not None else None
                                if _live_model is not None and hasattr(_live_model, "modules"):
                                    for _sub_m in _live_model.modules():
                                        if not isinstance(_sub_m, old_val):
                                            continue
                                        _prev_fm = getattr(_sub_m, "_forward_method", None)
                                        if _prev_fm is None:
                                            continue
                                        _prev_func = getattr(_prev_fm, "__func__", None)
                                        if _prev_func is prev_attr or getattr(_prev_fm, "__name__", None) == attr_k:
                                            setattr(_sub_m, "_forward_method", getattr(_sub_m, attr_k))
                                            rebound_instances += 1

                                            def _restore_inst(m=_sub_m, old_fm=_prev_fm) -> None:
                                                setattr(m, "_forward_method", old_fm)

                                            restorers.append(_restore_inst)
                        continue

                    sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}"
                    bound_val = _wrap_callable_with_counter(new_val, sym_tag)
                    mod.__dict__[name] = bound_val
                    rebound_symbols.append(sym_tag)

                    def _restore_mod(m=mod, k=name, ov=old_val) -> None:
                        if ov is inspect.Parameter.empty:
                            m.__dict__.pop(k, None)
                        else:
                            m.__dict__[k] = ov

                    restorers.append(_restore_mod)

                    # Propagate rebinding to any vllm/vllm_ascend/sglang module holding an imported alias
                    if old_val is not inspect.Parameter.empty and (callable(old_val) or hasattr(old_val, "run")):
                        for sm_name, sm_obj in list(sys.modules.items()):
                            if sm_obj is None or sm_obj is mod or not sm_name.startswith(("vllm", "sglang")):
                                continue
                            sm_dict = getattr(sm_obj, "__dict__", None)
                            if isinstance(sm_dict, dict) and sm_dict.get(name) is old_val:
                                sm_dict[name] = bound_val

                                def _restore_alias(td=sm_dict, k=name, ov=old_val) -> None:
                                    td[k] = ov

                                restorers.append(_restore_alias)

            if want_recapture and self._has_vllm_graphs():
                # Mark dirty BEFORE irreversible graph teardown so partial failure forces safe recovery.
                _VLLM_GRAPH_RECAPTURED_DIRTY = True
                graph_recaptured, graph_stages, graph_diag = self._clear_and_recapture_vllm_graphs(
                    retain_accepted=True
                )
                if not graph_recaptured or not graph_diag.get("recaptured_graphs", 0):
                    raise RuntimeError(graph_diag.get("error", "graph recapture failed"))
        except _ColdImportRequiredError as exc:
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            return {
                "ok": False,
                "server_untouched": True,
                "needs_cold_restart": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
        except Exception as exc:
            if isinstance(exc, SyntaxError):
                _event("compile_error", error=str(exc))
            rollback_errors = []
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception as restore_exc:
                    rollback_errors.append(str(restore_exc))
            saved = getattr(self, "_orsi_accepted_graphs", None)
            if saved is not None:
                try:
                    graph_diag["rollback"] = saved.restore()
                    self._orsi_accepted_graphs = None
                    _VLLM_GRAPH_RECAPTURED_DIRTY = False
                except Exception as restore_exc:
                    rollback_errors.append(str(restore_exc))
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "graph_diag": graph_diag,
                "rollback_errors": rollback_errors,
                "server_untouched": not bool(rollback_errors or _VLLM_GRAPH_RECAPTURED_DIRTY),
                "recovery_required": bool(rollback_errors or _VLLM_GRAPH_RECAPTURED_DIRTY),
            }
        finally:
            for r_cls, r_attr, r_orig in reversed(reg_patches):
                try:
                    setattr(r_cls, r_attr, r_orig)
                except Exception:
                    pass

        if graph_recaptured:
            print(f"[RedRSI][ACL apply rank={getattr(self, 'rank', 0)}] {json.dumps(graph_diag)}",
                  file=sys.stderr, flush=True)
        _VLLM_ACTIVE_RESTORERS = list(_VLLM_ACTIVE_RESTORERS) + restorers
        return {
            "ok": True,
            "pid": os.getpid(),
            "rank": int(getattr(self, "rank", 0)),
            "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
            "rebound_symbols": rebound_symbols[:30],
            "rebound_custom_op_instances": rebound_instances,
            "touched_classes": sorted(set(touched_classes))[:20],
            "graph_recaptured": graph_recaptured,
            "graph_stages_recaptured": graph_stages,
            "graph_diag": graph_diag,
            "call_counts_after_apply": dict(_CALL_COUNTS),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def _revert_vllm(self) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        t0 = time.monotonic()
        _CALL_COUNTS.clear()
        _CAPTURE_CALL_COUNTS.clear()
        _INFER_CALL_COUNTS.clear()
        _EAGER_CALL_COUNTS.clear()
        errs: List[str] = []
        n_restorers = len(_VLLM_ACTIVE_RESTORERS)
        for fn in reversed(_VLLM_ACTIVE_RESTORERS):
            try:
                fn()
            except Exception as exc:
                errs.append(str(exc))
        _VLLM_ACTIVE_RESTORERS = []
        graph_diag: Dict[str, Any] = {}
        if _VLLM_GRAPH_RECAPTURED_DIRTY:
            try:
                saved = getattr(self, "_orsi_accepted_graphs", None)
                if saved is not None:
                    if self.model_runner is not saved.runner:
                        raise RuntimeError("runner replaced during ACL transaction")
                    graph_diag = saved.restore()
                    self._orsi_accepted_graphs = None
                else:
                    restored, _, graph_diag = self._clear_and_recapture_vllm_graphs()
                    if not restored or not graph_diag.get("recaptured_graphs", 0):
                        raise RuntimeError(graph_diag.get("error", "graph revert failed"))
                _VLLM_GRAPH_RECAPTURED_DIRTY = False
            except Exception as exc:
                errs.append(f"graph_revert: {exc}")
            print(f"[RedRSI][ACL revert rank={getattr(self, 'rank', 0)}] {json.dumps(graph_diag)}",
                  file=sys.stderr, flush=True)
        return {
            "ok": not errs,
            "pid": os.getpid(),
            "rank": int(getattr(self, "rank", 0)),
            "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
            "restored_count": n_restorers,
            "recovery_required": bool(errs),
            "graph_diag": graph_diag,
            "errors": errs,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def _inspect_targets(self) -> Dict[str, Any]:
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None) if runner is not None else None
        interesting: Dict[str, Dict[str, Any]] = {}
        if model is not None and hasattr(model, "modules"):
            for m in model.modules():
                cls = type(m)
                key = f"{cls.__module__}.{cls.__qualname__}"
                if key in interesting:
                    continue
                if any(k in key.lower() for k in ("norm", "silu", "act", "mlp", "rotary", "sampler", "qwen", "gdn", "linear")):
                    try:
                        src = inspect.getsourcefile(cls)
                    except Exception:
                        src = None
                    interesting[key] = {
                        "module": cls.__module__,
                        "qualname": cls.__qualname__,
                        "source_file": src,
                        "mro": [f"{b.__module__}.{b.__qualname__}" for b in cls.__mro__[:4]],
                    }
        sampler_mods: Dict[str, str] = {}
        for mname, mobj in list(sys.modules.items()):
            if mobj is not None and any(
                k in mname for k in ("apply_top_k_top_p", "topk_topp", "sample.sampler", "ops.activation", "ops.layernorm", "gdn")
            ):
                sampler_mods[mname] = str(getattr(mobj, "__file__", ""))
        return {
            "ok": True,
            "pid": os.getpid(),
            "rank": int(getattr(self, "rank", 0)),
            "runner_class": f"{type(runner).__module__}.{type(runner).__qualname__}" if runner else "",
            "graph_mode": str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "")),
            "compilation_mode": str(getattr(getattr(self, "compilation_config", None), "mode", "")),
            "enforce_eager": bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)),
            "model_classes": interesting,
            "relevant_modules": sampler_mods,
        }

    def _probe_ipc(self) -> Dict[str, Any]:
        torch = sys.modules.get("torch")
        out: Dict[str, Any] = {"ok": True, "pid": os.getpid(), "device": str(getattr(self, "device", ""))}
        if torch is None:
            out["error"] = "torch not in sys.modules"
            return out
        try:
            t = torch.ones((16,), dtype=torch.bfloat16, device=self.device)
            st = t.untyped_storage()
            ipc_attrs = [a for a in dir(st) if "share" in a.lower() or "ipc" in a.lower()]
            out["storage_ipc_attrs"] = ipc_attrs
            for method_name in ("_share_npu_", "_share_cuda_"):
                if hasattr(st, method_name):
                    try:
                        res = getattr(st, method_name)()
                        out[method_name] = f"SUPPORTED (len={len(res) if hasattr(res, '__len__') else 'n/a'})"
                    except Exception as exc:
                        out[method_name] = f"ERROR: {type(exc).__name__}: {exc}"
                else:
                    out[method_name] = "NOT_PRESENT"
            from torch.multiprocessing import reductions as mp_red
            try:
                fn, _args = mp_red.reduce_tensor(t)
                out["mp_reduce_tensor"] = f"SUPPORTED ({fn.__name__})"
            except Exception as exc:
                out["mp_reduce_tensor"] = f"ERROR: {type(exc).__name__}: {exc}"
        except Exception as exc:
            out["probe_error"] = f"{type(exc).__name__}: {exc}"
        return out

    def orsi_control(self, serialized: str) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        command = json.loads(serialized)
        root = os.environ.get("OPEN_RSI_V12_CMD_DIR", "")
        if not root or command.get("run_dir") != root:
            raise ValueError("Worker belongs to a different experiment generation")
        generation = os.environ.get("OPEN_RSI_ENGINE_GENERATION", "")
        if not generation or command.get("generation") != generation:
            raise ValueError("Worker process generation mismatch")

        action = command.get("action")
        if isinstance(action, str) and action.startswith("mk_"):
            try:
                from mk_hotswap.mk_hot_manager import dispatch
                return dispatch(self, command)
            except Exception as exc:
                return {
                    "ok": False,
                    "pid": os.getpid(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
        if action == "profile_detach":
            self.profiler = None
            return {
                "ok": True,
                "run_dir": root,
                "rank": int(getattr(self, "rank", 0)),
                "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
            }
        if action == "operator_probe":
            from orsi_operator_probe import execute_operator_probe
            result = execute_operator_probe(command["spec"], str(self.device), pathlib.Path(root) / "operator_probe_sources")
            result.update(
                rank=int(getattr(self, "rank", 0)),
                dp_rank=int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
            )
            return result
        if action == "inspect_targets":
            return self._inspect_targets()
        if action == "probe_ipc":
            return self._probe_ipc()
        if action in ("hot_code", "commit", "revert") and getattr(self, "_orsi_step_probe", None):
            # Never take a graph snapshot, commit or revert with measurement hooks installed.
            self._orsi_step_probe.stack.close()
            self._orsi_step_probe = None
        if action == "hot_code":
            fault = command.get("inject_rank_fail")
            if fault is not None and (type(fault) is not int or fault < 0
                                      or os.getenv("OPEN_RSI_ALLOW_FAULT_INJECT") != "1"
                                      or command.get("recapture_decode_graph", True)):
                return {"ok": False, "error": "rank injection disabled or unsafe during collective capture"}
            if fault is not None and fault == self.rank:
                result = {"ok": False, "error": "injected activation failure"}
            else:
                marker = command.get("hsb_marker")
                if marker in ("gb04", "gb07", "gb11") and marker not in _DEVICE_MARKERS:
                    import torch
                    _DEVICE_MARKERS[marker] = torch.zeros(1, dtype=torch.int64, device=self.device)
                result = self._hot_code_vllm(command)
            self._orsi_last_graph_diag = result.get("graph_diag", {})
            _event("activated" if result["ok"] else "activate_failed", error=result.get("error"))
            result.update(pid=os.getpid(), rank=int(getattr(self, "rank", 0)),
                          dp_rank=int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)))
            return result
        if action == "revert":
            counts = dict(_INFER_CALL_COUNTS)
            result = self._revert_vllm()
            if result["ok"]:
                _event("reverted", call_counts_at_revert=counts)
            return result
        if action == "reset_stats":
            for k in list(_EAGER_CALL_COUNTS.keys()):
                _EAGER_CALL_COUNTS[k] = 0
            return {"ok": True, "pid": os.getpid(), "rank": int(self.rank),
                    "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0))}
        if action == "freeze_stats":
            _disable_call_counters()
            return {
                "ok": True,
                "pid": os.getpid(),
                "rank": int(self.rank),
                "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
                "call_counts": dict(_CALL_COUNTS),
                "eager_call_counts": dict(_EAGER_CALL_COUNTS),
            }
        if action == "get_stats":
            torch = sys.modules.get("torch")
            npu = getattr(torch, "npu", None)
            _monitor(self, npu)
            mode = command.get("acl_probe")
            probe_result = None
            if mode is not None:
                probe = getattr(self, "_orsi_step_probe", None)
                try:
                    if mode in ("start", "start_events") and probe is None and npu is not None:
                        self._orsi_step_probe = _AclStepProbe(self.model_runner, npu, mode == "start_events")
                        probe_result = {"active": True, "events": mode == "start_events"}
                    elif mode == "stop" and probe is not None:
                        self._orsi_step_probe = None
                        probe_result = probe.finish()
                    else:
                        raise ValueError("invalid ACL probe mode or state")
                except Exception as exc:
                    return {"ok": False, "error": f"ACL probe: {exc}", "pid": os.getpid(),
                            "rank": int(self.rank), "dp_rank": int(getattr(self.parallel_config, "data_parallel_rank", 0))}
            try:
                device = npu
                if device is None or not getattr(device, "is_available", lambda: True)():
                    cuda = getattr(torch, "cuda", None)
                    device = cuda if cuda is not None and cuda.is_available() else None
                snapshot = _npu_snapshot(device, pools=bool(command.get("acl_pools")))
            except Exception as exc:
                snapshot = {"errors": {"device": str(exc)[:200]}}
            turbo_stats = None
            if os.environ.get("OPEN_RSI_TURBO_SLEEP_SHADOW") == "1":
                try:
                    import turbo_camem
                    turbo_stats = turbo_camem.get_turbo_sleep_stats()
                except Exception:
                    pass
            sc_mod = sys.modules.get("sitecustomize")
            cg_mod = sys.modules.get("vllm.v1.worker.gpu.cudagraph_utils")
            cg_cls = getattr(cg_mod, "CudaGraphManager", None) if cg_mod is not None else None
            return {
                "ok": True,
                "pid": os.getpid(),
                "rank": int(getattr(self, "rank", 0)),
                "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
                "sitecustomize_file": str(getattr(sc_mod, "__file__", "")),
                "cudagraph_candidate_patch_active": bool(getattr(cg_cls, "_orsi_dyn_sd_candidates_patched", False)),
                "call_counts": dict(_CALL_COUNTS),
                "eager_call_counts": dict(_EAGER_CALL_COUNTS),
                **_COUNTERS,
                "capture_call_counts": dict(_CAPTURE_CALL_COUNTS),
                "infer_call_counts": dict(_INFER_CALL_COUNTS),
                "device_markers": {k: int(v.item()) for k, v in _DEVICE_MARKERS.items()},
                "active_restorers": len(_VLLM_ACTIVE_RESTORERS),
                "last_graph_diag": getattr(self, "_orsi_last_graph_diag", {}),
                "tx_events": list(_EVENTS),
                "kv_num_gpu_blocks": getattr(getattr(self, "cache_config", None), "num_gpu_blocks", None)
                    or getattr(getattr(getattr(self, "model_runner", None), "kv_cache_config", None), "num_blocks", None),
                "mem_allocated_gb": round(snapshot["alloc_mb"] / 1024, 3) if "alloc_mb" in snapshot else None,
                "mem_allocated_mb": snapshot.get("alloc_mb"),
                "mem_reserved_mb": snapshot.get("res_mb"),
                "device_used_mb": snapshot.get("dev_used_mb"),
                "alloc_mb": snapshot.get("alloc_mb"),
                "res_mb": snapshot.get("res_mb"),
                "dev_used_mb": snapshot.get("dev_used_mb"),
                "device_total_mb": snapshot.get("device_total_mb"),
                "allocator_snapshot": snapshot,
                "acl_probe": probe_result,
                "turbo_sleep_stats": turbo_stats,
            }
        if action == "verify_weight_content_digest":
            import hashlib
            torch = sys.modules.get("torch")
            runner = getattr(self, "model_runner", None)
            model = getattr(runner, "model", None) if runner is not None else None
            params = list(model.named_parameters()) if (model is not None and hasattr(model, "named_parameters")) else []
            n_params = len(params)
            idxs = sorted({0, 1, n_params // 2, max(0, n_params // 2 - 1), max(0, n_params - 2), max(0, n_params - 1)}) if n_params > 0 else []
            h = hashlib.sha256()
            sampled_names: List[str] = []
            sampled_bytes = 0
            for i in idxs:
                if 0 <= i < n_params:
                    pname, p = params[i]
                    flat = p.detach().reshape(-1)[:65536].to("cpu").contiguous()
                    raw = flat.view(torch.uint8).numpy().tobytes()
                    h.update(pname.encode("utf-8"))
                    h.update(raw)
                    sampled_names.append(pname)
                    sampled_bytes += len(raw)
            return {
                "ok": (n_params > 0 and sampled_bytes > 0),
                "pid": os.getpid(),
                "rank": int(getattr(self, "rank", 0)),
                "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
                "param_count": n_params,
                "sampled_param_names": sampled_names,
                "sampled_content_bytes": sampled_bytes,
                "content_sha256": h.hexdigest() if sampled_bytes > 0 else "",
            }
        if action == "commit":
            saved = getattr(self, "_orsi_accepted_graphs", None)
            if saved is not None:
                try:
                    saved.device.synchronize()
                    saved.validate(saved.candidate_pool)
                except Exception as exc:
                    return {"ok": False, "pid": os.getpid(), "rank": int(self.rank),
                            "dp_rank": int(getattr(self.parallel_config, "data_parallel_rank", 0)),
                            "error": f"graph commit: {exc}", "recovery_required": True}
                self._orsi_accepted_graphs = None
            _event("committed")
            _VLLM_ACTIVE_RESTORERS = []
            _VLLM_GRAPH_RECAPTURED_DIRTY = False
            return {
                "ok": True,
                "pid": os.getpid(),
                "rank": int(getattr(self, "rank", 0)),
                "dp_rank": int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
                "committed": True,
            }
        if action != "ping":
            raise ValueError(f"Unsupported worker control action: {action}")

        pid = os.getpid()
        birth = ""
        try:
            birth = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        except Exception:
            pass
        try:
            pathlib.Path(root, f"hook_install_{pid}.json").write_text(
                json.dumps({"pid": pid, "starttime": birth, "target": "vllm_worker_extension", "patched": True})
            )
        except Exception:
            pass
        parallel = self.parallel_config
        runner = self.model_runner
        cuda_device = None
        if str(self.device).startswith("cuda"):
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                prop = torch.cuda.get_device_properties(self.device)
                cuda_device = {"name": prop.name, "capability": [prop.major, prop.minor], "memory_bytes": prop.total_memory}
        module_types: Dict[str, Dict[str, Any]] = {}
        model = getattr(runner, "model", None)
        if model is not None:
            modules = model.modules() if hasattr(model, "modules") else [model]
            for module in modules:
                cls = type(module)
                name = cls.__module__ + "." + cls.__qualname__
                if name in module_types:
                    continue
                try:
                    source = inspect.getsourcefile(cls)
                except (TypeError, OSError):
                    source = None
                module_types[name] = {"class": name, "source_file": source}
                if len(module_types) >= 128:
                    break
        graph_objects: Dict[str, Any] = {}
        for name, value in vars(runner).items():
            if "graph" in name and not name.startswith("__"):
                entry: Dict[str, Any] = {"type": type(value).__name__}
                if isinstance(value, (dict, list, tuple)):
                    entry["entries"] = len(value)
                elif hasattr(value, "graphs") and isinstance(getattr(value, "graphs"), dict):
                    entry["graphs_len"] = len(value.graphs)
                elif isinstance(value, (str, int, bool, type(None))):
                    entry["value"] = value
                graph_objects[name] = entry
        return {
            "ok": True,
            "run_dir": root,
            "generation": generation,
            "pid": pid,
            "starttime": birth,
            "rank": int(getattr(self, "rank", 0)),
            "local_rank": int(getattr(self, "local_rank", 0)),
            "dp_rank": int(getattr(parallel, "data_parallel_rank", 0)),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "data_parallel_size": int(parallel.data_parallel_size),
            "runner_class": type(runner).__module__ + "." + type(runner).__qualname__,
            "device": str(self.device),
            "graph_objects": graph_objects,
            "cuda_runtime_device": cuda_device,
            "loaded_module_types": list(module_types.values()),
            "graph_mode": str(self.compilation_config.cudagraph_mode),
            "compilation_mode": str(getattr(self.compilation_config, "mode", "")),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "capabilities": {"inspection": True, "hot_update": True, "graph_recapture": True},
        }
