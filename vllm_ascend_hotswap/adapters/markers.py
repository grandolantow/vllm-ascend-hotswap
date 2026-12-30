"""Capture-only routes. ACL graphs retain the device addresses, never these routes."""

from ..core.types import ConsistencyError
from ..core.graph_bank import descriptor_key

ROUTES = {}


def compiled_touch():
    import torch
    from torch._higher_order_ops import effects

    if not hasattr(compiled_touch, "op"):

        @torch.library.custom_op("vahs_witness::mark_slot", mutates_args=(), schema="(int slot_id) -> ()")
        def mark_slot(slot_id: int) -> None:
            # Prefill and tracing outside capture are deliberately unmarked.
            if slot_id in ROUTES:
                ROUTES[slot_id].add_(1)

        @mark_slot.register_fake
        def fake(slot_id):
            return None

        op = torch.ops.vahs_witness.mark_slot.default
        torch.fx.node.has_side_effect(op)
        compiled_touch.effect = effects._register_effectful_op(op, effects._EffectType.ORDERED)
        compiled_touch.op = mark_slot
    return torch.ops.vahs_witness.mark_slot.default


def validate_storage(*matrices):
    intervals = []
    for matrix, tags in matrices:
        for symbol, cells in matrix.items():
            for key, cell in cells.items():
                width = 32 if key in tags.get(symbol, {}) else 8
                address = cell.data_ptr()
                if (
                    not address
                    or address % width
                    or cell.element_size() != 8
                    or str(cell.dtype) != "torch.int64"
                    or not cell.is_contiguous()
                    or cell.numel() * 8 != width
                ):
                    raise ConsistencyError("invalid marker storage")
                intervals.append((address, address + width))
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ConsistencyError("overlapping marker storage")
    return intervals


class CaptureDescriptors(list):
    """Select the actual descriptor for the duration of each capture iteration."""

    def __init__(self, group, select):
        super().__init__(group)
        self.select = select

    def __reversed__(self):
        for desc in super().__reversed__():
            self.select(descriptor_key(desc))
            yield desc

    def __iter__(self):
        for desc in super().__iter__():
            self.select(descriptor_key(desc))
            yield desc


class KernelLaunch:
    def __init__(self, kernel, mark):
        self.kernel, self.mark = kernel, mark

    def __getattr__(self, key):
        return getattr(self.kernel, key)

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def invoke(*args, **kwargs):
            result = launch(*args, **kwargs)
            if result is None or not getattr(result, "hash", None):
                raise ConsistencyError("unidentified Triton launch")
            # Triton returns the launched CompiledKernel. Its AST source
            # must point back through the autotuner/heuristics to this JIT.
            target = self.kernel
            while type(target).__name__ in ("Autotuner", "Heuristics"):
                target = target.fn
            origin = getattr(getattr(result, "src", None), "fn", None)
            if origin is not target:
                raise ConsistencyError("Triton launch source mismatch")
            self.mark()
            return result

        return invoke
