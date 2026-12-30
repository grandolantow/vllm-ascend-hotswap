"""Record raw dictionary entries so inherited descriptors never become instance fields."""

import os
import sys
from collections import deque
from contextlib import ExitStack
from types import ModuleType

from ..core.graph_bank import descriptor_key
from ..core.types import ConsistencyError, FencedError, RecoveryRequired
from .quirks import _MISSING, VLLM_ENV_KEYS, is_decode_only

MISSING = object()


def restore(owner, name, value):
    if value is MISSING:
        if name in vars(owner):
            delattr(owner, name)
    else:
        setattr(owner, name, value)


class HookStack(ExitStack):
    def __init__(self):
        super().__init__()
        self.originals = {}

    def patch(self, owner, name, value):
        old = vars(owner).get(name, MISSING)
        self.originals.setdefault((id(owner), name), (owner, name, old))
        self.callback(restore, owner, name, old)
        setattr(owner, name, value)

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            assert_post_tx_clean(self.originals.values())
            self.originals.clear()


def compiler_cleanliness(worker, *, trial=False):
    hook = getattr(worker, "hook", None)
    check = getattr(hook, "aot_policy_clean", None)
    if trial and check and (worker.recompiled or worker.snapshot_restore):
        aot_clean = all(
            getattr(module, "_allow_aot_compile", None) is False for module in hook._last_targets
        )
    else:
        aot_clean = check is None or check(worker.logical.version == "Base")
    return {
        "compiler_policy_restored": getattr(hook, "_policy_undo", None) is None,
        "compiler_aot_restored": aot_clean,
    }


def trial_cleanliness(worker):
    """A trial owns an undo journal and possibly one staged bank until the decision."""
    tx = worker.fence.trial
    if not (
        tx
        and tx == worker._active_tx_id
        and worker.activated
        and worker.trial_hooks is not None
        and worker.manifest["kind"] == "stage"
        and set(worker.banks.staged_banks).issubset({tx})
    ):
        raise RecoveryRequired("invalid trial ownership")
    return dict(
        compiler_cleanliness(worker, trial=True),
        observation_detached=not (worker.verify_stack or worker.stats.bound or worker.stats.instances),
        sampler_restored="policy" in worker.slots or worker.runner.sampler is worker.native_sampler,
    )


def assert_post_tx_clean(entries=(), worker=None):
    for owner, name, old in entries:
        if vars(owner).get(name, MISSING) is not old:
            raise RecoveryRequired(f"leaked override {name}")
    if worker is not None:
        if (
            worker.stats.bound
            or worker.stats.instances
            or worker.banks.staged_banks
            or worker._active_tx_id
            or worker.verify_stack
        ):
            raise RecoveryRequired("unclosed worker transaction")
        if "policy" not in worker.slots and worker.runner.sampler is not worker.native_sampler:
            raise RecoveryRequired("sampler leak")
        flags = compiler_cleanliness(worker)
        if not flags["compiler_policy_restored"]:
            raise RecoveryRequired("unclosed compiler policy")
        if not flags["compiler_aot_restored"]:
            raise RecoveryRequired("leaked compiler _allow_aot_compile override")


def observe(worker):
    with HookStack() as stack:
        if worker.bank:
            manager = worker.bank.manager
            import torch

            run = manager.run_fullgraph
            worker.decode_events = []
            worker.prefill_calls = 0
            if getattr(worker, "snapshot_restore", False) and worker.trial_hooks is None:
                # Decode replay bypasses the model entry point. A successful
                # non-captured model call proves that the restored wrapper ran.
                from importlib import import_module

                from vllm.compilation.backends import VllmBackend

                compile_wrapper = import_module("vllm.compilation.wrapper")

                def unexpected(*args, **kwargs):
                    raise RecoveryRequired("compilation during snapshot restore")

                stack.patch(VllmBackend, "__call__", unexpected)
                stack.patch(compile_wrapper, "reset_compile_wrapper", unexpected)
                stack.patch(torch._dynamo, "reset", unexpected)
                worker.hook.guard_loaders(stack)
                worker.restore_loads = worker.hook._loaded()
                worker.restore_counts = worker.hook._counts()
                model = worker.model

                def prefill(module, inputs, output):
                    if not worker.stats.capturing():
                        worker.prefill_calls += 1

                register = getattr(model, "register_forward_hook", None)
                if not callable(register):
                    raise RecoveryRequired("missing non-captured model observer")
                stack.callback(register(prefill).remove)
            event = (
                getattr(torch.npu, "Event", None)
                if isinstance(torch.npu, ModuleType)
                else vars(torch.npu).get("Event")
            )
            worker.dispatch = deque(maxlen=128)
            worker.decode_shapes = set()
            worker.excluded_probe = worker.decode_descriptor = None
            if getattr(worker.plan, "excluded_descriptors", ()) and callable(
                getattr(manager, "dispatch", None)
            ):
                dispatch = manager.dispatch

                def record(num_reqs, num_tokens, uniform_token_count, *args, **kw):
                    worker.decode_descriptor = None
                    desc = dispatch(num_reqs, num_tokens, uniform_token_count, *args, **kw)
                    if uniform_token_count and num_tokens == num_reqs * uniform_token_count:
                        shape = (num_tokens, num_reqs)
                        worker.decode_shapes.add(shape)
                        key = descriptor_key(desc) if hasattr(desc, "num_tokens") else None
                        inventory = worker.plan.descriptors
                        # Eager dispatch has no capture key. Resolve the original
                        # request only when its exact shape is unambiguous.
                        mode = getattr(desc, "cg_mode", getattr(desc, "cudagraph_mode", None))
                        if desc is None or (
                            key not in inventory and getattr(mode, "name", mode) == "NONE"
                        ):
                            matches = [k for k, v in inventory.items() if tuple(v) == shape]
                            key = matches[0] if len(matches) == 1 else None
                        if key in inventory and tuple(inventory[key]) == shape:
                            worker.decode_descriptor = key
                    return desc

                stack.patch(manager, "dispatch", record)

            def counted(desc, *args, **kw):
                worker.decode_descriptor = None
                if event:
                    start, end = event(enable_timing=True), event(enable_timing=True)
                    start.record()
                result = run(desc, *args, **kw)
                if event:
                    end.record()
                    worker.decode_events.append((start, end))
                worker.replays += 1
                worker.bucket_replays[descriptor_key(desc)] += 1
                worker.dispatch.append(desc.num_tokens)
                return result

            stack.patch(manager, "run_fullgraph", counted)
            owner = worker.attention()
            stack.patch(owner, "forward", worker.wrap(owner.forward))
        # Transfer ownership without losing cleanup assertions.
        saved = stack.originals
        stack.originals = {}
        result = stack.pop_all()
        result.originals = saved
        return result


def facade_hook(name, default):
    """Consult an already loaded compatibility facade without importing it."""
    return getattr(sys.modules.get(__package__ + ".vllm_ascend"), name, default)


class _SilentMarker:
    def add_(self, value):
        return self


class _Policy:
    """Committed policy has no transaction counter and retains sampler attributes."""

    def __init__(self, fn, original):
        self.fn, self.original = fn, original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args, **kw):
        return self.fn(self.original, *args, **kw)


class _Sampler:
    def __init__(self, worker, original):
        self.worker, self.original = worker, original

    def __getattr__(self, key):
        return getattr(self.original, key)

    def __call__(self, *args, **kw):
        self.worker.stats.infer_call_counts["policy"] += 1
        return self.original(*args, **kw)


def hook_state(self):
    # Store identities only: diagnostics must not pin methods or retired managers.
    def field(obj, key):
        return id(vars(obj).get(key, _MISSING)) if obj is not None else None

    manager = getattr(self.runner, "cudagraph_manager", None)
    try:
        attn = self.attention()
    except (StopIteration, AttributeError):
        attn = None
    envs = sys.modules.get("vllm.envs")
    return {
        "run_fullgraph_native": field(manager, "run_fullgraph"),
        "self_attn_native": field(attn, "forward"),
        "gc_utils_restored": tuple(
            field(sys.modules.get(path), "freeze_gc_for_cudagraph_capture")
            for path in ("vllm.utils.gc_utils", "vllm.v1.worker.gpu.model_runner")
        ),
        "vllm_envs_restored": tuple((os.getenv(key), field(envs, key)) for key in VLLM_ENV_KEYS),
    }


def strip(self):
    if self.verify_stack:
        self.verify_stack.close()
        self.verify_stack = None
    self.decode_events = []
    self.excluded_probe = self.decode_descriptor = None
    self.stats.freeze_stats()
    self.native_verifier.buffers.clear()


def set_excluded_probe(self, tx_id, key):
    if (
        tx_id != self._active_tx_id
        or not self.activated
        or not self.verify_stack
        or (key is None) == (self.excluded_probe is None)
    ):
        raise ConsistencyError("invalid excluded probe window")
    if key is not None:
        if isinstance(key, str):
            key = (key,)
        if (
            not isinstance(key, (tuple, list, set, frozenset))
            or not key
            or not all(isinstance(k, str) for k in key)
        ):
            raise ConsistencyError("invalid excluded probe group")
        key = frozenset(key)
        descriptors = self.plan.descriptors
        if (
            not key.issubset(self.plan.excluded_descriptors)
            or not key.issubset(descriptors)
            or len({descriptors[k][1] for k in key}) != 1
        ):
            raise ConsistencyError("invalid excluded probe descriptors")
    self.excluded_probe = key
    self.decode_descriptor = None
    return True


def wrap(self, original):
    def forward(*args, **kw):
        out = original(*args, **kw)
        n = out.shape[0]
        if n not in self.caps.captured_buckets:
            return out
        if not self.capture_window:
            if facade_hook("_decode_only", is_decode_only)():
                key = getattr(self, "decode_descriptor", None)
                if (
                    key is not None
                    and self.excluded_probe
                    and key in self.excluded_probe
                    and self.activated
                    and key in self.plan.excluded_descriptors
                    and self.plan.descriptors[key][0] == n
                ):
                    self.excluded_probe_calls[key] += 1
                else:
                    self.python_calls += 1
            return out
        if self.stats.capturing():
            self.stats.capture_call_counts[f"attention@{n}"] += 1
        fn = self.capturing_slots.get(f"attention@{n}")
        if fn:
            return fn(out, _SilentMarker() if self.clean else self.bucket_markers[self.capture_key])
        if not self.clean and not self.target_marker:
            self.bucket_markers[self.capture_key].add_(1)
        return out

    return forward


def check_cleanliness(self):
    worker = getattr(self, "_hybridrsi", None)
    flags = dict.fromkeys(
        (
            "run_fullgraph_native",
            "self_attn_native",
            "gc_utils_restored",
            "vllm_envs_restored",
        ),
        True,
    )
    trial = getattr(getattr(worker, "fence", None), "trial", None)
    flags.update(trial_cleanliness(worker) if trial else compiler_cleanliness(worker))
    if worker:
        if not trial and all(flags.values()):
            worker.assert_post_tx_clean()
        worker._check_serving_graphs()
        baseline = getattr(worker, "_hook_baseline", None)
        if baseline:
            flags.update({key: value == baseline[key] for key, value in worker._hook_state().items()})
    clean = all(flags.values())
    return {
        "ok": clean,
        "clean": clean,
        "all_restored": clean,
        **flags,
        "installed": worker is not None,
        "rank": getattr(self, "rank", None),
    }


def trial_observation(worker, op):
    """Attach bounded observers, sample, then detach before releasing admission."""
    if op == "trial_start":
        try:
            worker.verify_stack = observe(worker)
            for owner, key, wrapper, original in worker.trial_hooks[0]:
                if vars(owner)[key] is not original:
                    raise FencedError("host binding drift")
                setattr(owner, key, wrapper)
                worker.stats.bound.append((owner, key, wrapper, original))
            for instance, key in worker.trial_hooks[1]:
                instance._forward_method = getattr(instance, key)
                worker.stats.instances.append((instance, key))
            if "policy" in worker.plan.affected_slots:
                worker.observe_policy()
        except BaseException:
            worker.strip()
            raise
    try:
        result = worker.snapshot()
    except BaseException:
        worker.strip()
        raise
    finally:
        if op == "trial_stop":
            worker.strip()
    if op == "trial_open":
        # Complete the last guarded sample before releasing compiler telemetry.
        worker.trial_hooks = (tuple(worker.stats.bound), tuple(worker.stats.instances))
        worker.strip()
        if getattr(worker, "recompiled", False) and hasattr(worker.hook, "close_policy"):
            worker.hook.close_policy()
            worker.hook.authorized = worker.hook.authorized_owner = None
    if op != "trial_check":
        worker.release()
    return result
