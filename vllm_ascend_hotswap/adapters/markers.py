"""Capture-only routes. ACL graphs retain the device addresses, never these routes."""

import inspect
from functools import wraps
from ..core.types import ConsistencyError
from ..core.graph_bank import descriptor_key

ROUTES = {}


def compiled_touch():
    import torch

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
        # Register the exact overload seen by FX and AOTAutograd. Using the
        # higher-order with_effects wrapper breaks npugraph_ex serialization.
        torch.fx.node.has_side_effect(op)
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

    @staticmethod
    def bind(stack, manager, select):
        # V2's base capture() constructs a per-descriptor forward. Bind here,
        # after sorting/materialization, including warmups and repeated calls.
        for cls in type(manager).__mro__:
            capture = vars(cls).get("capture")
            if not capture or "create_forward_fn" not in inspect.signature(capture).parameters:
                continue

            @wraps(capture)
            def routed(owner, create_forward_fn, *args, **kwargs):
                if owner is not manager:
                    return capture(owner, create_forward_fn, *args, **kwargs)

                def factory(desc, *a, **kw):
                    forward = create_forward_fn(desc, *a, **kw)
                    def run(*inputs, **options):
                        select(descriptor_key(desc))
                        try:
                            return forward(*inputs, **options)
                        finally:
                            select(None)
                    return run
                return capture(owner, factory, *args, **kwargs)
            stack.patch(cls, "capture", routed)
            return True
        return False

    def __getitem__(self, index):
        desc = super().__getitem__(index)
        if isinstance(index, slice):
            return type(self)(desc, self.select)
        self.select(descriptor_key(desc))
        return desc

    def __reversed__(self):
        for desc in super().__reversed__():
            self.select(descriptor_key(desc))
            yield desc

    def __iter__(self):
        for desc in super().__iter__():
            self.select(descriptor_key(desc))
            yield desc


class KernelLaunch:
    def __init__(self, kernel, mark, compiled=False):
        self.compiled = compiled
        self.kernel, self.mark = kernel, mark

    def __getattr__(self, key):
        return getattr(self.kernel, key)

    def __getitem__(self, grid):
        if self.compiled:
            # Keep the actual JITFunction as the subscript operand in Dynamo.
            kernel, mark = self.kernel, self.mark
            def traced(*args, **kwargs):
                result = kernel[grid](*args, **kwargs)
                mark()
                return result
            return traced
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
