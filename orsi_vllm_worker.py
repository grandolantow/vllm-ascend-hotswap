"""Minimal fixed vLLM-Ascend worker extension for Tier-1B / Tier-2 hot-code + ACLGraph recapture.

Fixes & upgrades over upstream RedRSI-Serve `vllm_worker_extension.py`:
1. Single canonical import from `hot_hook_utils` (fixes P1-1 dual-module counter split).
2. Integrates `vllm-ascend` `main` native graph release + pool renewal flow
   (`graph_manager.release_graphs()` + `AclGraphSleepWakeupManager.sleep()` +
   `current_platform.reset_global_graph_pool()` + `BreakableACLGraphWrapper._all_instances`
   pool rebind + `runner.capture_model()`), avoiding `NPUCachingAllocator use_count > 0`
   crashes during in-place ACLGraph recapture.
3. Adds `inspect_targets` and `probe_ipc` diagnostics for our A5 piercing benchmark.
"""

import enum
import gc
import importlib
import inspect
import json
import linecache
import os
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from hot_hook_utils import (
    _CALL_COUNTS,
    _ColdImportRequiredError,
    _EAGER_CALL_COUNTS,
    _changed_module_code,
    _disable_call_counters,
    _wrap_callable_with_counter,
)

_VLLM_ACTIVE_RESTORERS: List[Callable[[], None]] = []
_VLLM_GRAPH_RECAPTURED_DIRTY: bool = False


class RSIWorkerExtension:
    def _vllm_uses_captured_graphs(self) -> bool:
        if bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)):
            return False
        g_mode = str(
            getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "NONE") or "NONE"
        ).upper()
        return g_mode not in ("NONE", "0", "CUDAGRAPHMODE.NONE", "")

    def _clear_and_recapture_vllm_graphs(self) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Clear ACLGraph/BreakableACLGraph wrappers, renew torch_npu pool, and recapture in-place."""
        diag: Dict[str, Any] = {"strategy": "none", "cleared_wrappers": 0, "pool_renewed": False}
        if not self._vllm_uses_captured_graphs():
            return False, [], diag

        runner = getattr(self, "model_runner", None)
        if runner is None or not hasattr(runner, "capture_model"):
            return False, [], diag

        torch = sys.modules.get("torch")
        if torch is not None and hasattr(torch, "npu"):
            try:
                torch.npu.synchronize()
            except Exception as exc:
                diag["sync_warn"] = str(exc)

        t_rec0 = time.monotonic()
        cleared = 0
        graph_manager = getattr(runner, "cudagraph_manager", None)
        vllm_cfg = getattr(runner, "vllm_config", None) or getattr(self, "vllm_config", None)

        # Enter vLLM config + inference_mode context (mirrors vllm_ascend/worker/sentinel/graph_recovery.py)
        import contextlib
        cfg_ctx = contextlib.nullcontext()
        if vllm_cfg is not None:
            try:
                from vllm.config import set_current_vllm_config
                cfg_ctx = set_current_vllm_config(vllm_cfg)
            except Exception:
                pass
        inf_ctx = torch.inference_mode() if (torch is not None and hasattr(torch, "inference_mode")) else contextlib.nullcontext()

        with cfg_ctx, inf_ctx:
            # Path 1: Native vllm-ascend `main` V2 runner recovery path (mirrors sentinel/graph_recovery.py)
            used_native = False
            if graph_manager is not None and hasattr(graph_manager, "release_graphs"):
                try:
                    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

                    prev_graphs = len(getattr(graph_manager, "graphs", {}) or {})
                    graph_manager.release_graphs()
                    cleared += max(1, prev_graphs)

                    if vllm_cfg is not None:
                        mgr = AclGraphSleepWakeupManager(vllm_cfg, lambda: runner)
                        mgr.sleep()

                    used_native = True
                    diag["strategy"] = "vllm_ascend_v2_native"
                except Exception as exc:
                    diag["native_v2_fallback_reason"] = f"{type(exc).__name__}: {exc}"

            # Also sweep ACLGraphWrapper / BreakableACLGraphWrapper registries (covers V1 and hybrid paths)
            acg_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
            if acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
                for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ()):
                    entries = getattr(w, "concrete_aclgraph_entries", None)
                    if isinstance(entries, dict) and entries:
                        cleared += len(entries)
                        entries.clear()
                    if hasattr(w, "first_run_finished"):
                        w.first_run_finished = False

            brk_mod = sys.modules.get("vllm_ascend.compilation.breakable_aclgraph")
            if brk_mod is not None and hasattr(brk_mod, "BreakableACLGraphWrapper"):
                brk_cls = getattr(brk_mod, "BreakableACLGraphWrapper")
                if hasattr(brk_cls, "clear_all_graphs"):
                    try:
                        brk_cls.clear_all_graphs()
                    except Exception:
                        pass

            if not used_native:
                diag["strategy"] = "generic_sweep"
                for mgr_attr in ("cudagraph_manager", "aclgraph_manager", "graph_manager"):
                    mgr_obj = getattr(runner, mgr_attr, None)
                    if mgr_obj is not None:
                        for g_attr in ("graphs", "concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                            d = getattr(mgr_obj, g_attr, None)
                            if isinstance(d, dict) and d:
                                cleared += len(d)
                                d.clear()
                        if hasattr(mgr_obj, "_graphs_captured"):
                            mgr_obj._graphs_captured = False

            # Release graph references before renewing the global torch_npu graph pool
            gc.collect()
            if torch is not None and hasattr(torch, "npu"):
                try:
                    torch.npu.synchronize()
                except Exception:
                    pass

            # Renew global graph pool handle (prevents NPUCachingAllocator `use_count > 0` crash)
            plat_mod = sys.modules.get("vllm.platforms")
            cur_plat = getattr(plat_mod, "current_platform", None) if plat_mod is not None else None
            old_pool = getattr(graph_manager, "pool", None) if graph_manager is not None else None
            fresh_pool = None
            try:
                if cur_plat is not None:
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
                if (fresh_pool is None or (old_pool is not None and fresh_pool == old_pool)) and torch is not None and hasattr(torch, "npu") and hasattr(torch.npu, "graph_pool_handle"):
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
                    if acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
                        for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ()):
                            if hasattr(w, "graph_pool"):
                                w.graph_pool = fresh_pool
                    if brk_mod is not None and hasattr(brk_mod, "BreakableACLGraphWrapper"):
                        for w in list(getattr(brk_mod.BreakableACLGraphWrapper, "_all_instances", ()) or ()):
                            if hasattr(w, "graph_pool"):
                                w.graph_pool = fresh_pool
                    if graph_manager is not None and hasattr(graph_manager, "pool"):
                        graph_manager.pool = fresh_pool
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

            runner.capture_model()
            if torch is not None and hasattr(torch, "npu"):
                try:
                    torch.npu.synchronize()
                except Exception:
                    pass

        recaptured_count = 0
        if graph_manager is not None and isinstance(getattr(graph_manager, "graphs", None), dict):
            recaptured_count = len(graph_manager.graphs)
        elif acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
            recaptured_count = sum(
                len(getattr(w, "concrete_aclgraph_entries", {}) or {})
                for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ())
            )

        diag["cleared_wrappers"] = cleared
        diag["recaptured_graphs"] = recaptured_count
        diag["recapture_s"] = round(time.monotonic() - t_rec0, 3)
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "GRAPH"))
        return True, [f"vllm:{g_mode}(cleared={cleared},recaptured={recaptured_count})"], diag

    def _hot_code_vllm(self, command: Dict[str, Any]) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY

        _CALL_COUNTS.clear()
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
        # idempotent during hot-rebind. In vLLM 0.34+, `op_registry` and `op_registry_oot` are
        # module-level dicts on `vllm.model_executor.custom_op` and both decorators are @classmethods.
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
                                    # Used as `@Op.register_oot` without parens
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
                # Write hot-swapped source to an isolated file under `run_dir/hot_sources/` and
                # register it in `linecache` so `@triton.jit` (`inspect.getsource`) compiles the
                # NEW kernel source cleanly without ever mutating `/vllm-workspace` on disk!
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
                            # vLLM's `CustomOp.__init__` binds `self._forward_method = self.forward_oot`
                            # once at load time, so class-level setattr alone leaves live instances stale.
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

                    # Propagate rebinding to any vllm/vllm_ascend module holding an imported alias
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

            if want_recapture and self._vllm_uses_captured_graphs():
                graph_recaptured, graph_stages, graph_diag = self._clear_and_recapture_vllm_graphs()
                if graph_recaptured:
                    _VLLM_GRAPH_RECAPTURED_DIRTY = True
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
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "graph_diag": graph_diag,
            }
        finally:
            for r_cls, r_attr, r_orig in reversed(reg_patches):
                try:
                    setattr(r_cls, r_attr, r_orig)
                except Exception:
                    pass

        _VLLM_ACTIVE_RESTORERS = list(_VLLM_ACTIVE_RESTORERS) + restorers
        return {
            "ok": True,
            "pid": os.getpid(),
            "rank": int(self.rank),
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
                _, _, graph_diag = self._clear_and_recapture_vllm_graphs()
                _VLLM_GRAPH_RECAPTURED_DIRTY = False
            except Exception as exc:
                errs.append(f"graph_revert: {exc}")
        return {
            "ok": not errs,
            "pid": os.getpid(),
            "restored_count": n_restorers,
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
                if any(k in key.lower() for k in ("norm", "silu", "act", "mlp", "rotary", "sampler", "qwen")):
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
        # Also report loaded sampler / topk_topp modules
        sampler_mods: Dict[str, str] = {}
        for mname, mobj in list(sys.modules.items()):
            if mobj is not None and any(k in mname for k in ("apply_top_k_top_p", "topk_topp", "sample.sampler", "ops.activation", "ops.layernorm")):
                sampler_mods[mname] = str(getattr(mobj, "__file__", ""))
        return {
            "ok": True,
            "pid": os.getpid(),
            "rank": int(self.rank),
            "runner_class": f"{type(runner).__module__}.{type(runner).__qualname__}" if runner else "",
            "graph_mode": str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "")),
            "compilation_mode": str(getattr(getattr(self, "compilation_config", None), "mode", "")),
            "enforce_eager": bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)),
            "model_classes": interesting,
            "relevant_modules": sampler_mods,
        }

    def _probe_ipc(self) -> Dict[str, Any]:
        torch = sys.modules.get("torch")
        out: Dict[str, Any] = {"ok": True, "pid": os.getpid(), "device": str(self.device)}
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
                fn, args = mp_red.reduce_tensor(t)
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
                return {"ok": False, "pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()}
        if action == "inspect_targets":
            return self._inspect_targets()
        if action == "probe_ipc":
            return self._probe_ipc()
        if action == "hot_code":
            return self._hot_code_vllm(command)
        if action == "revert":
            return self._revert_vllm()
        if action == "reset_stats":
            for k in list(_EAGER_CALL_COUNTS.keys()):
                _EAGER_CALL_COUNTS[k] = 0
            return {"ok": True, "pid": os.getpid()}
        if action == "freeze_stats":
            _disable_call_counters()
            return {
                "ok": True,
                "pid": os.getpid(),
                "call_counts": dict(_CALL_COUNTS),
                "eager_call_counts": dict(_EAGER_CALL_COUNTS),
            }
        if action == "get_stats":
            mem_gb = 0.0
            torch = sys.modules.get("torch")
            try:
                if torch is not None and hasattr(torch, "npu") and torch.npu.is_available():
                    mem_gb = round(float(torch.npu.memory_allocated()) / (1024 ** 3), 2)
            except Exception:
                pass
            return {
                "ok": True,
                "pid": os.getpid(),
                "rank": int(self.rank),
                "call_counts": dict(_CALL_COUNTS),
                "eager_call_counts": dict(_EAGER_CALL_COUNTS),
                "mem_allocated_gb": mem_gb,
            }
        if action == "commit":
            _VLLM_ACTIVE_RESTORERS = []
            _VLLM_GRAPH_RECAPTURED_DIRTY = False
            return {"ok": True, "pid": os.getpid(), "committed": True}
        if action != "ping":
            raise ValueError(f"Unsupported worker control action: {action}")

        pid = os.getpid()
        parallel = self.parallel_config
        runner = self.model_runner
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
            "pid": pid,
            "rank": int(self.rank),
            "local_rank": int(self.local_rank),
            "dp_rank": int(getattr(parallel, "data_parallel_rank", 0)),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "data_parallel_size": int(parallel.data_parallel_size),
            "runner_class": f"{type(runner).__module__}.{type(runner).__qualname__}",
            "device": str(self.device),
            "graph_objects": graph_objects,
            "graph_mode": str(self.compilation_config.cudagraph_mode),
            "compilation_mode": str(getattr(self.compilation_config, "mode", "")),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
        }
