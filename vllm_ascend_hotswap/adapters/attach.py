"""Stock state is borrowed, never reset by bank retirement."""

from ..core.types import ConsistencyError, RecoveryRequired


def assigned_devices(devices=None):
    import os

    def parse(value):
        if isinstance(value, str):
            items = [s.strip() for s in value.split(",")]
            if not all(i.isascii() and i.isdecimal() for i in items):
                raise ValueError("invalid device list")
            value = tuple(map(int, items))
        try:
            ids = tuple(value)
        except TypeError as exc:
            raise ValueError("invalid device list") from exc
        if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("invalid device list")
        return ids

    ids = parse(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "") if devices is None else devices)
    if "VAHS_ALLOWED_DEVICES" in os.environ and not set(ids) <= set(
        parse(os.environ["VAHS_ALLOWED_DEVICES"])
    ):
        raise ValueError("device outside lease")
    return ids


def rank_identity(pc, rank, devices):
    tp, dp = pc.tensor_parallel_size, pc.data_parallel_size
    d = getattr(pc, "data_parallel_rank", 0)
    if (
        tp * dp != len(devices)
        or not 0 <= d < dp
        or getattr(pc, "pipeline_parallel_size", 1) != 1
        or not 0 <= rank < tp * dp
    ):
        raise ValueError("invalid DP/TP placement")
    return d, rank % tp, d * tp + rank % tp


def managers(runner):
    seen = set()
    for root in (runner, getattr(runner, "speculator", None)):
        if root is None:
            continue
        for key, value in vars(root).items():
            if (
                "graph_manager" in key
                and value is not None
                and hasattr(value, "graphs")
                and id(value) not in seen
            ):
                seen.add(id(value))
                yield root, key, value


def owners(runner):
    return tuple(
        getattr(runner, k, None) for k in ("model", "input_buffers", "block_tables", "kv_caches")
    ) + tuple(getattr(runner.cudagraph_manager, k, None) for k in ("update_stream", "hidden_states"))


def check_owners(runner, expected):
    if any(a is not b for a, b in zip(owners(runner), expected)):
        raise RecoveryRequired("static storage changed")


def adopt_base(worker, boot_pool, captured_digest):
    manager = worker.runner.cudagraph_manager
    if not manager.graphs:
        raise ConsistencyError("empty boot graphs")
    worker.owners = owners(worker.runner)
    worker.boot_pool = boot_pool
    worker.boot_manager = manager
    return worker.banks.adopt_base(
        manager, worker.backend.get_graph_params(), boot_pool, captured_digest=captured_digest
    )
