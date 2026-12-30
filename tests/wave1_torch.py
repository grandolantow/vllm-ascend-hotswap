"""Standalone CPU PyTorch check. The engine-free unittest environment needs no torch."""

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from vllm_ascend_hotswap.adapters.markers import ROUTES, compiled_touch
from vllm_ascend_hotswap.adapters.compiler import _analyze_fx_graph, verify_slots
from vllm_ascend_hotswap import CompiledOpBypassError
from vllm_ascend_hotswap.adapters.markers import validate_storage

op = compiled_touch()
matrix = [
    {str(s): {str(b): torch.zeros(1, dtype=torch.int64) for b in range(4)} for s in range(3)}
    for _ in range(2)
]
validate_storage(*[(m, {}) for m in matrix])
cells = [c for m in matrix for r in m.values() for c in r.values()]
for i, c in enumerate(cells):
    ROUTES[0] = c
    op(0)
    assert [x.item() for x in cells] == [int(j <= i) for j in range(24)]
ROUTES.clear()


def inplace(x):
    x.add_(1)


for fn in (lambda x: x + 1, lambda x: (x, x[1:]), lambda x: x.T, inplace, lambda x: {"a": x.T}):

    def marked(x):
        result = fn(x)
        op(0)
        return result

    sample = torch.randn(4, 3)
    def check_identity(value):
        result=fn(value)
        flat=torch.utils._pytree.tree_leaves(result)
        layout=[(id(t),t.stride(),t.storage_offset(),t.untyped_storage()._cdata,t._base is value) for t in flat if isinstance(t,torch.Tensor)]
        op(0)
        assert layout==[(id(t),t.stride(),t.storage_offset(),t.untyped_storage()._cdata,t._base is value)
                        for t in torch.utils._pytree.tree_leaves(result) if isinstance(t,torch.Tensor)]
    check_identity(sample.clone())
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(sample)
        check_identity(fake)
    clean = make_fx(fn, tracing_mode="fake")(sample)
    graph = make_fx(marked, tracing_mode="fake")(sample)
    graph.graph.eliminate_dead_code()
    slots = []
    assert _analyze_fx_graph(clean)[0] == _analyze_fx_graph(graph, slots=slots)[0], graph.code
    assert slots == [0], graph.code
    graph.graph.erase_node(next(n for n in graph.graph.nodes if n.target is op))
    slots = []
    _analyze_fx_graph(graph, slots=slots)
    try:
        verify_slots(slots, {0})
    except CompiledOpBypassError:
        pass
    else:
        raise AssertionError("deleted marker accepted")
    ROUTES[0] = torch.zeros(1, dtype=torch.int64)
    compiled = torch.compile(marked, fullgraph=True, backend="aot_eager")
    compiled(sample)
    count = ROUTES[0].item()
    compiled(sample)
    assert ROUTES[0].item() == count + 1
print("5/5 FX + FakeTensor + AOT, 24/24 isolated cells")
