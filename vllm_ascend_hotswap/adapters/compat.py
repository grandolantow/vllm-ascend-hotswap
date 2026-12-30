"""Legacy JSON RPC names for the v2 worker. Eager observation ends on commit/revert."""

from vllm_ascend_hotswap.adapters.attach import setting
import os
import sys
import inspect
import pathlib
import json
import traceback
from typing import Any, Dict
from contextlib import ExitStack
from vllm_ascend_hotswap.adapters.vllm_ascend import HybridRsiVllmExtension, _sample_weights
from vllm_ascend_hotswap.core.binding import stage_module_patch, CallCounters
from vllm_ascend_hotswap.core.types import ModulePatch


class RSIWorkerExtension(HybridRsiVllmExtension):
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
                if any(
                    k in key.lower()
                    for k in ("norm", "silu", "act", "mlp", "rotary", "sampler", "qwen", "gdn", "linear")
                ):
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
                k in mname
                for k in (
                    "apply_top_k_top_p",
                    "topk_topp",
                    "sample.sampler",
                    "ops.activation",
                    "ops.layernorm",
                    "gdn",
                )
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
                        out[method_name] = (
                            f"SUPPORTED (len={len(res) if hasattr(res, '__len__') else 'n/a'})"
                        )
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
        command = json.loads(serialized)
        root = setting("CMD_DIR", "")
        if not root or command.get("run_dir") != root:
            raise ValueError("Worker belongs to a different experiment generation")
        generation = setting("ENGINE_GENERATION", "")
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
            try:
                from orsi_operator_probe import execute_operator_probe
            except ModuleNotFoundError as error:
                if error.name != "orsi_operator_probe":
                    raise
                return dict(ok=False, unsupported="operator_probe", rank=self.rank)

            result = execute_operator_probe(
                command["spec"], str(self.device), pathlib.Path(root) / "operator_probe_sources"
            )
            result.update(
                rank=int(getattr(self, "rank", 0)),
                dp_rank=int(getattr(getattr(self, "parallel_config", None), "data_parallel_rank", 0)),
            )
            return result
        if action == "inspect_targets":
            return self._inspect_targets()
        if action == "probe_ipc":
            return self._probe_ipc()
        if action == "hot_code":
            if not self.model_config.enforce_eager or command.get("recapture_decode_graph", True):
                return {"ok": False, "error": "graph edits require tx_apply with probes"}
            if getattr(self, "_eager_undo", None):
                raise ValueError("pending observation")
            self._eager_stats = CallCounters()
            self._eager_names = {}
            with ExitStack() as stack:
                for item in command["modules"]:
                    name = item["module_name"]
                    patch = ModulePatch(
                        name, item.get("rel_path", name), item["original_source"], item["new_source"]
                    )
                    change = stage_module_patch(sys.modules[name], patch, counters=self._eager_stats)
                    self._eager_names[name + "."] = name + ":"
                    stack.callback(change.activate())
                self._eager_undo = stack.pop_all()
            return {"ok": True, "pending": True}
        if action in ("freeze_stats", "get_stats", "reset_stats", "commit", "revert"):
            counters = getattr(self, "_eager_stats", None)
            live = getattr(self, "_hybridrsi", None)
            if live:
                counters = live.stats
            counts = {}
            if counters:
                if action in ("freeze_stats", "commit", "revert"):
                    counters.freeze_stats()
                if action == "reset_stats":
                    counters.infer_call_counts.clear()
                    counters.capture_call_counts.clear()
                for name, count in counters.infer_call_counts.items():
                    for prefix, alias in getattr(self, "_eager_names", {}).items():
                        if name.startswith(prefix):
                            name = alias + name[len(prefix) :]
                    counts[name] = count
            if action in ("commit", "revert") and getattr(self, "_eager_undo", None):
                if action == "revert":
                    self._eager_undo.close()
                self._eager_undo = None
            return dict(
                ok=True,
                pid=os.getpid(),
                rank=self.rank,
                call_counts=counts,
                infer_call_counts=counts,
                capture_call_counts=dict(counters.capture_call_counts) if counters else {},
                device_markers=live.markers() if live else {},
                graph_replays=live.replays if live else 0,
            )
        if action == "verify_weight_content_digest":
            digest, ptrs = _sample_weights(self.model_runner.get_model(), sys.modules["torch"])
            return dict(
                ok=bool(ptrs),
                rank=self.rank,
                param_count=len(ptrs),
                content_sha256=digest,
                sample_scope="sampled_per_tensor",
            )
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
                json.dumps(
                    {"pid": pid, "starttime": birth, "target": "vllm_worker_extension", "patched": True}
                )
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
                cuda_device = {
                    "name": prop.name,
                    "capability": [prop.major, prop.minor],
                    "memory_bytes": prop.total_memory,
                }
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
