"""Record raw dictionary entries so inherited descriptors never become instance fields."""

from contextlib import ExitStack
from collections import deque
from types import ModuleType
from ..core.types import RecoveryRequired
from ..core.graph_bank import descriptor_key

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
            getattr(module, "_allow_aot_compile", None) is False
            for module in hook._last_targets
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
        tx and tx == worker._active_tx_id and worker.activated
        and worker.trial_hooks is not None and worker.manifest["kind"] == "stage"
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
                from vllm.compilation.backends import VllmBackend
                from importlib import import_module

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
            event = getattr(torch.npu, "Event", None) if isinstance(torch.npu, ModuleType) else vars(torch.npu).get("Event")
            worker.dispatch = deque(maxlen=128)
            worker.decode_shapes = set()
            worker.excluded_probe = worker.decode_descriptor = None
            if getattr(worker.plan, "excluded_descriptors", ()) and callable(getattr(manager, "dispatch", None)):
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
                        if desc is None or (key not in inventory and getattr(mode, "name", mode) == "NONE"):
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
