"""One speculative job per rank. No transaction commands run on the build thread."""

import ast
import atexit
from collections.abc import Mapping
import json
import marshal
import hashlib
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
from time import monotonic
from uuid import uuid4

from ..core.binding import patch_tree, _reject_top_level_imperatives, scan_references, compile_slot
from ..core.tiering import plan_patch, analyze_python_ast_diff
from ..core.types import digest, canonical, ConsistencyError, parse_intent, to_wire
from .artifact_store import ArtifactStore
from .compiler_bank import configuration
from .attach import assigned_devices
from .compiler import is_w8a8, validate_w8a8_fusions


def check(condition, reason):
    if not condition:
        raise ConsistencyError(reason, server_untouched=True)


def fusion_edges(tree):
    """Track norm producers along reachable paths within each function."""
    edges = []
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def classify(node, env):
        if isinstance(node, ast.Name):
            return env.get(node.id, "input")
        if (
            isinstance(node, ast.IfExp)
            and ast.unparse(node.test) == "self.hidden_size > 256"
            and classify(node.body, env) == classify(node.orelse, env) == "input"
        ):
            return "input"
        if isinstance(node, ast.BinOp) and isinstance(node.right, ast.Constant):
            return "input" if classify(node.left, env) == "input" else "other"
        if isinstance(node, ast.Subscript):
            return classify(node.value, env)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func).lower()
            if "rmsnorm" in name or "rms_norm" in name:
                return name
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "view",
                "reshape",
                "contiguous",
                "transpose",
            ):
                return classify(node.func.value, env)
        return "other"

    def record(node, env):
        if node is None or isinstance(node, definitions):
            return
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func).lower()
            if any(k in name for k in ("rms_norm", "rmsnorm", "quant", "rope", "rotary")):
                args = (*node.args, *(k.value for k in node.keywords))
                edges.append((fn.name, name, tuple(classify(x, env) for x in args)))
        for child in ast.iter_child_nodes(node):
            record(child, env)

    def bind(target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            for item in target.elts:
                bind(item, value, env)
        elif isinstance(target, ast.Starred):
            bind(target.value, value, env)

    def join(paths):
        # None denotes a terminated path. Keep different reaching producers
        # distinct so a changed edge on just one path still fails preflight.
        live = [path for path in paths if path is not None]
        if not live:
            return None
        result = {}
        for key in set().union(*live):
            values = tuple(dict.fromkeys(path.get(key, "input") for path in live))
            result[key] = values[0] if len(values) == 1 else values
        return result

    def visit_block(stmts, env):
        for stmt in stmts:
            if isinstance(stmt, definitions):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                if stmt.value is not None:
                    record(stmt.value, env)
                    value = classify(stmt.value, env)
                    for target in stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,):
                        bind(target, value, env)
            elif isinstance(stmt, ast.If):
                record(stmt.test, env)
                env = join([visit_block(stmt.body, env.copy()), visit_block(stmt.orelse, env.copy())])
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                normal = visit_block(stmt.body, env.copy())
                paths = []
                for handler in stmt.handlers:
                    record(handler.type, env)
                    paths.append(visit_block(handler.body, env.copy()))
                if normal is not None:
                    paths.append(visit_block(stmt.orelse, normal))
                live = join(paths)
                final = visit_block(stmt.finalbody, live if live is not None else env.copy())
                env = final if live is not None else None
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                body = env.copy()
                if isinstance(stmt, ast.While):
                    record(stmt.test, env)
                else:
                    record(stmt.iter, env)
                    bind(stmt.target, "input", body)
                # The loop may run zero times.
                env = visit_block(stmt.orelse, join([env, visit_block(stmt.body, body)]))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    record(item.context_expr, env)
                env = visit_block(stmt.body, env.copy())
            elif isinstance(stmt, ast.Match):
                record(stmt.subject, env)
                paths = []
                for case in stmt.cases:
                    record(case.guard, env)
                    paths.append(visit_block(case.body, env.copy()))
                    if (
                        case.guard is None
                        and isinstance(case.pattern, ast.MatchAs)
                        and case.pattern.pattern is None
                    ):
                        break
                else:
                    paths.append(env)
                env = join(paths)
            else:
                record(stmt, env)
                if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    return None
                if isinstance(stmt, ast.AugAssign):
                    bind(stmt.target, "other", env)
            if env is None:
                return None
        return env

    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit_block(fn.body, {})
    return edges


def preflight(worker, intent, *, alias_inventory=None):
    plan = plan_patch(intent, worker.caps)
    check(plan.effective_tier <= 3 and not plan.escaped_references, "unsupported shadow tier")
    check(
        intent.expected_ranks
        in (None, frozenset(range(worker.logical.dp_size * worker.logical.tp_size))),
        "wrong participants",
    )
    w8 = is_w8a8(worker.cfg, worker.logical.model_ref)
    for key, source in intent.slots.items():
        check(
            key in {"policy", *(f"attention@{n}" for n in worker.caps.captured_buckets)}, "unknown slot"
        )
        _reject_top_level_imperatives(source)
        for node in ast.parse(source).body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                ast.literal_eval(node.value)
            elif isinstance(node, ast.FunctionDef):
                check(
                    not node.decorator_list and not node.args.defaults and not node.args.kw_defaults,
                    "executable slot declaration",
                )
            else:
                check(
                    isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant),
                    "unsupported slot declaration",
                )
        functions = [
            f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == "build"
        ]
        check(len(functions) == 1 and len(functions[0].args.args) == 1, "invalid build ABI")
    for patch in intent.modules:
        changed, removed, startup = analyze_python_ast_diff(patch.original_source, patch.new_source)
        check(changed and not removed and not startup, "unsupported change")
        patch_tree(patch)
        module = sys.modules.get(patch.module_name)
        check(module is not None, "missing target module")
        old, new = map(ast.parse, (patch.original_source, patch.new_source))
        # Compare statements with multiplicity. A duplicate initializer is a new effect.
        from collections import Counter

        unchanged = Counter(ast.dump(node) for node in old.body)
        modified = []
        for node in new.body:
            key = ast.dump(node)
            if unchanged[key]:
                unchanged[key] -= 1
                continue
            modified.append(node)
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
                isinstance(n, ast.Call) for n in ast.walk(node)
            ):
                raise ConsistencyError("imperative initializer")

        def funcs(node, prefix=""):
            for f in node.body:
                if isinstance(f, ast.ClassDef):
                    yield from funcs(f, prefix + f.name + ".")
                elif isinstance(f, ast.FunctionDef):
                    yield prefix + f.name, f

        before, after = dict(funcs(old)), dict(funcs(new))
        for name in changed:
            *parents, k = name.split(".")
            owner = module
            for p in parents:
                owner = vars(owner).get(p)
                check(owner is not None, "missing target")
            check(k in vars(owner), "missing target")
            if name in before:
                check(
                    name in after
                    and ast.dump(before[name].args) == ast.dump(after[name].args)
                    and [ast.dump(n) for n in before[name].decorator_list]
                    == [ast.dump(n) for n in after[name].decorator_list],
                    "static ABI mismatch",
                )
            aliases, _ = scan_references(
                owner,
                k,
                worker.binding_instances(),
                rebind_module_aliases=True,
                deferred_checks=[] if plan.requires_compiler_invalidation else None,
            )
            if alias_inventory is not None:
                alias_inventory.extend(
                    (patch.module_name, name, mod.__name__, key) for mod, key in aliases
                )
        for node in ast.walk(ast.Module(body=modified, type_ignores=[])):
            if isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                check(
                    not func.startswith("torch.library.")
                    and func.split(".")[-1]
                    not in {
                        "register_kernel",
                        "register_fake",
                        "custom_op",
                        "register_custom_op",
                        "direct_register_custom_op",
                        "register_dispatch",
                    },
                    "dispatcher registration",
                )
        if w8:
            check(fusion_edges(old) == fusion_edges(new), "W8A8 AddRmsNormQuant/QKNormRoPE edge changed")
    for ref in intent.native_artifacts:
        from .native import native_locations

        native_locations(
            worker,
            worker.native_verifier.verify_static(ref),
            deferred_checks=[] if plan.requires_compiler_invalidation else None,
        )
    return plan


TRITON_DEVICE_PROPERTIES = ("_NUM_AICORE", "_NUM_VECTORCORE", "_UB_SIZE_BYTES")


def specification(worker, intent, term, epoch):
    aliases = []
    plan = preflight(worker, intent, alias_inventory=aliases)
    base = worker.old[0] if worker.fence.trial else worker.logical
    check(
        (base.version, worker.fence.epoch, worker.fence.term) == (intent.base_version, epoch, term),
        "shadow CAS failed",
    )
    config = configuration(worker)
    codes = [
        hashlib.sha256(marshal.dumps(compile(src, "<vahs>", "exec", dont_inherit=True))).hexdigest()
        for src in [*intent.slots.values(), *(m.new_source for m in intent.modules)]
    ]
    model = worker.cfg.model_config
    npu = sys.modules.get("torch_npu")
    shapes = {
        k: dict(
            shape=list(v.shape),
            stride=list(v.stride()),
            dtype=str(v.dtype),
            format=int(npu.get_npu_format(v)) if npu else str(v.layout),
        )
        for k, v in worker.model.named_parameters()
    }
    parent = worker.old[2] if worker.fence.trial else worker.bank
    inventory = parent.graph_map if parent else worker.boot_map
    identity = dict(
        graph_inventory=digest(inventory),
        live_alias_inventory=digest(sorted(aliases)),
        base_version=base.version,
        parent_fingerprint=digest(base),
        epoch=epoch,
        term=term,
        code_sha256=digest([codes, intent]),
        config_sha256=digest(config),
        model_identity=digest([base.config_sha256, shapes]),
        rank_compatibility_key=digest([worker.identity, worker.fence.participants]),
        **config["versions"],
        CANN=os.getenv("VAHS_CANN_VERSION", ""),
        arch=os.getenv("VAHS_NPU_ARCH", "dav-3510"),
        backend=str(getattr(worker.cfg.compilation_config, "backend", "")),
        compilation_mode=worker.caps.compilation_mode,
        witness_schema=config["schema"],
        descriptor_inventory=worker.caps.descriptors,
        clean_flag=False,
        factory=os.getenv("VAHS_SHADOW_FACTORY", ""),
    )
    if plan.requires_compiler_invalidation:
        check(not intent.native_artifacts, "SHADOW_COMPILE_UNAVAILABLE: native binding")
        check(
            identity["factory"] and identity["CANN"] and worker.caps.supports_online_shadow_prepare,
            "SHADOW_COMPILE_UNAVAILABLE",
        )
    wire = to_wire(intent)
    for ref in wire["native_artifacts"] + wire["parent_native_artifacts"]:
        ref.pop("path")
    # Reproduce the serving shape limits without copying scheduler state,
    # group handles, model objects or any weight storage into the child.
    limits = {}
    multimodal = getattr(model, "multimodal_config", None)
    language_model_only = getattr(
        multimodal, "language_model_only", getattr(model, "language_model_only", True)
    )
    per_prompt = getattr(multimodal, "limit_per_prompt", None)
    if isinstance(per_prompt, Mapping) and per_prompt:
        limits["limit_mm_per_prompt"] = to_wire(dict(per_prompt))
    for owner, names in (
        (model, ("max_model_len", "tokenizer_mode")),
        (getattr(worker.cfg,"scheduler_config",None), ("max_num_seqs","max_num_batched_tokens")),
        (getattr(worker.cfg,"cache_config",None), ("block_size",)),
    ):
        for key in names:
            value=getattr(owner,key,None)
            if type(value) in (int,str):
                limits[key]=value
    engram = getattr(worker.cfg, "engram_config", None)
    if engram is not None:
        if hasattr(engram, "model_dump"):
            engram = engram.model_dump(mode="json")
        limits["engram_config"] = to_wire(engram)
    speculative=getattr(worker.cfg,"speculative_config",None)
    if getattr(speculative,"method",None)=="ngram":
        limits["speculative_config"]={key:getattr(speculative,key) for key in (
            "method","num_speculative_tokens","prompt_lookup_min","prompt_lookup_max"
        ) if getattr(speculative,key,None) is not None}
    ascend_state = sys.modules.get("vllm_ascend.distributed.parallel_state")
    ascend_groups = {}
    if ascend_state is not None:
        for name, group in vars(ascend_state).items():
            if name.startswith("_") and name.isupper() and hasattr(group, "rank_in_group"):
                ranks = getattr(group, "ranks", None)
                if isinstance(ranks, (tuple, list)) and all(type(r) is int for r in ranks):
                    ascend_groups[name] = list(ranks)
    triton_utils = sys.modules.get("vllm_ascend.ops.triton.triton_utils")
    properties = {}
    for name in TRITON_DEVICE_PROPERTIES:
        value = getattr(triton_utils, name, None)
        if type(value) is int and value > 0:
            properties[name] = value
    return dict(
        triton_device_properties=properties,
        ascend_groups=ascend_groups,
        identity=identity,
        targets=list(plan.executable_targets),
        parallel=dict(tp=getattr(base,"tp_size",1),dp=getattr(base,"dp_size",1),
                      ep=getattr(base,"ep_enabled",False),
                      **{k:getattr(worker.identity,k,0) for k in ("rank","tp_rank","dp_rank","ep_rank")}),
        factory_config=dict(model=base.model_ref, dtype=str(getattr(model,"dtype","bfloat16")).removeprefix("torch."),
            quantization=getattr(model,"quantization",None), tensor_parallel_size=getattr(base,"tp_size",1),
            trust_remote_code=True, enable_expert_parallel=getattr(base,"ep_enabled",False),
            language_model_only=language_model_only, enable_prefix_caching=False,
            **limits,
            compilation_config=dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=list(worker.caps.captured_buckets)),
            additional_config=to_wire(getattr(worker.cfg, "additional_config", {}) or {})),
        model=model.hf_config.to_dict(),
        parameters=shapes,
        config=config,
        intent=wire,
        w8a8=is_w8a8(worker.cfg, base.model_ref),
        aot=plan.requires_compiler_invalidation,
        clean_pair=plan.recapture_clean_graph,
    )


def spawn(spec, path, device, cancel, deadline):
    # posix_spawn starts a clean interpreter even in a serving process with initialized ACL.
    env = {
        **os.environ,
        "ASCEND_RT_VISIBLE_DEVICES": "" if device is None else str(device),
        "ASCEND_VISIBLE_DEVICES": "" if device is None else str(device),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_CACHE_ROOT": str(path),
        "TORCHINDUCTOR_CACHE_DIR": str(path),
        "ASCEND_CACHE_PATH": str(path),
    }
    if device is None:
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    for k in tuple(env):
        if k.startswith(("HCCL_", "OMPI_", "PMI_", "RANK_TABLE_", "VAHS_", "OPEN_RSI_")) and k not in (
            "VAHS_SHADOW_FACTORY",
            "VAHS_CANN_VERSION",
            "VAHS_NPU_ARCH",
        ):
            env.pop(k)
    for k in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "RSI_ALLOWED_CARDS"):
        env.pop(k, None)
    (path / "spec.json").write_text(canonical(spec))
    argv = [
        sys.executable,
        "-m",
        "vllm_ascend_hotswap.adapters.shadow_worker",
        "cpu" if device is None else "device",
        str(path),
    ]
    pid = os.posix_spawn(sys.executable, argv, env, setsid=True)
    while True:
        got, status = os.waitpid(pid, os.WNOHANG)
        if got:
            code = os.waitstatus_to_exitcode(status)
            if code == 42:
                from .shadow_worker import needs_context
                reason = path / "context-required"
                check(reason.is_file() and needs_context(RuntimeError(reason.read_text())),
                      "unexpected compiler exit")
            return code
        if cancel.wait(0.05) or monotonic() >= deadline:
            try:
                os.killpg(pid, signal.SIGKILL)
            finally:
                os.waitpid(pid, 0)
            raise TimeoutError("shadow cancelled or timed out")


def compile_shadow(spec, cancel, deadline, device=None, run=spawn):
    for dev in [None, device] if device is not None else [None]:
        with tempfile.TemporaryDirectory(prefix="vahs-compile-") as tmp:
            path = Path(tmp)
            status = run(spec, path, dev, cancel, deadline)
            if status == 42 and dev is None and not cancel.is_set():
                continue
            check(status == 0, "SHADOW_COMPILE_UNAVAILABLE")
            units = []
            for prefix in ("", "clean-") if spec["clean_pair"] else ("",):
                fx = json.loads((path / (prefix + "fx.json")).read_text())
                if spec["w8a8"]:
                    validate_w8a8_fusions(fx["matches"])
                units.append(((path / (prefix + "unit.aot")).read_bytes(), fx))
            return units, "cpu" if dev is None else "device"
    raise ConsistencyError("SHADOW_COMPILE_UNAVAILABLE")


class ShadowJobs:
    def __init__(self, device=None, compiler=compile_shadow, timeout=300):
        self.store = ArtifactStore()
        self.device, self.compiler, self.timeout = device, compiler, timeout
        self.lock = threading.Lock()
        self.job = self.thread = None
        self.cancelled = threading.Event()
        atexit.register(self.close)

    def submit(self, spec):
        key = digest(spec)
        with self.lock:
            if self.job and self.job["key"] == key and self.job["state"] in ("RUNNING", "READY"):
                return self.job.copy()
            check(not self.thread or not self.thread.is_alive(), "shadow busy")
            self._clear()
            self.cancelled.clear()
            self.job = dict(job_id=uuid4().hex, key=key, state="RUNNING", bundles=[], started=monotonic())
            self.thread = threading.Thread(
                target=self._build, args=(json.loads(canonical(spec)),), daemon=True
            )
            self.thread.start()
            return self.job.copy()

    def _clear(self):
        for key in list(self.store.registry):
            self.store.discard(key)

    def _build(self, spec):
        deadline = monotonic() + self.timeout
        try:
            if not spec["aot"]:
                for src in spec["intent"]["slots"].values():
                    compile_slot(src)
                for patch in spec["intent"]["modules"]:
                    compile(patch["new_source"], patch["rel_path"], "exec", dont_inherit=True)
            else:
                units, path = self.compiler(spec, self.cancelled, deadline, self.device)
                check(len(units) == 1 + int(spec["clean_pair"]), "incomplete compilation")
                check(path in ("cpu", "device"), "unknown shadow backend")
                peaks = [fx.get("peak_reserved_bytes", 0 if path == "cpu" else None) for _,fx in units]
                cap = 2048 * 2**20 if path == "device" else 0
                check(all(type(n) is int and 0 <= n <= cap for n in peaks), "shadow memory budget missing or exceeded")
                for i, (artifact, fx) in enumerate(units):
                    identity = dict(spec["identity"], clean_flag=bool(i))
                    with self.lock:
                        check(not self.cancelled.is_set() and monotonic() < deadline, "cancelled")
                        bundle = self.store.publish(identity, self.job["job_id"], artifact, fx)
                        self.job.update(
                            path=path,
                            fx_digest=digest(fx["regions"]),
                            peak_reserved_bytes=max(peaks),
                            fallback_count=int(path == "device"),
                            shadow_backend="cpu_fake" if path == "cpu" else "npu_context",
                            fallback_reason="device context required" if path == "device" else None,
                            bundles=[*self.job["bundles"], bundle],
                        )
            with self.lock:
                check(not self.cancelled.is_set() and monotonic() < deadline, "cancelled")
                self.job.update(state="READY", finished=monotonic())
        except BaseException as exc:
            with self.lock:
                self._clear()
                self.job.update(
                    state="CANCELLED" if self.cancelled.is_set() else "FAILED",
                    error=f"SHADOW_COMPILE_UNAVAILABLE: {exc}",
                    bundles=[],
                    finished=monotonic(),
                )

    def status(self):
        with self.lock:
            return dict(self.job or {"state": "EMPTY"})

    def cancel(self):
        self.cancelled.set()
        if self.thread:
            self.thread.join()
        with self.lock:
            self._clear()
            if self.job:
                self.job.update(state="CANCELLED", bundles=[])
        return self.status()

    def close(self):
        self.cancel()
        self.store.close()
        atexit.unregister(self.close)

    def seal(self, spec):
        with self.lock:
            check(
                self.job and self.job["state"] == "READY" and self.job["key"] == digest(spec),
                "shadow CAS failed",
            )
            return tuple(
                self.store.open(key, dict(spec["identity"], clean_flag=bool(i)))
                for i, key in enumerate(self.job["bundles"])
            )


def background(worker, action, request):
    row = dict(
        rank=worker.identity.rank,
        incarnation=digest(worker.identity),
        sync_compilations=worker.sync_compilations,
    )
    try:
        return row | _background(worker, action, request)
    except Exception as exc:
        return row | dict(error=str(exc))


def shadow_device(rank):
    raw = os.getenv("VAHS_SHADOW_DEVICE")
    if not raw:
        return None
    devices = assigned_devices(raw)
    check(bool(os.getenv("VAHS_ALLOWED_DEVICES") or os.getenv("RSI_ALLOWED_CARDS"))
          and (len(devices) == 1 or 0 <= rank < len(devices)), "unauthorized shadow rank")
    device = devices[rank] if len(devices)>1 else devices[0]
    check(device in assigned_devices(), "unauthorized shadow device")
    return device


def _background(worker, action, request):
    check(
        worker.fence.term == request["term"] and worker.fence.epoch == request["epoch"],
        "stale job request",
    )
    if action == "preflight":
        preflight(worker, parse_intent(request["intent"]))
        return {"state": "VALID"}
    jobs = getattr(worker, "jobs", None)
    if not jobs:
        device = shadow_device(worker.identity.rank)
        worker.jobs = jobs = ShadowJobs(device)
    if action == "prepare_next":
        intent = parse_intent(request["intent"])
        spec = specification(worker, intent, request["term"], request["epoch"])
        return jobs.submit(spec)
    if action == "cancel_prepare":
        return jobs.cancel()
    return jobs.status()
