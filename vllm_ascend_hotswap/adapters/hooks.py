"""Record raw dictionary entries so inherited descriptors never become instance fields."""

from contextlib import ExitStack
from collections import deque
from ..core.types import RecoveryRequired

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


def compiler_cleanliness(worker):
    hook = getattr(worker, "hook", None)
    check = getattr(hook, "aot_policy_clean", None)
    return {
        "compiler_policy_restored": getattr(hook, "_policy_undo", None) is None,
        "compiler_aot_restored": check is None or check(worker.logical.version == "Base"),
    }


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
            run = manager.run_fullgraph
            worker.dispatch = deque(maxlen=128)

            def counted(desc, *args, **kw):
                result = run(desc, *args, **kw)
                worker.replays += 1
                worker.bucket_replays[str(desc.num_tokens)] += 1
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
