"""One staging slot outside the committed LRU. Physical ownership follows descriptors."""

import gc
import itertools
import sys
import weakref
from dataclasses import dataclass, field
from typing import Any
from .types import BankState as State, ConsistencyError, digest

_GRAPH_SEQ = itertools.count(1)
_GRAPH_IDS: dict[int, tuple[weakref.ref, int]] = {}


def _evict_graph_uid(ref, addr):
    cur = _GRAPH_IDS.get(addr)
    if cur is not None and cur[0] is ref:
        _GRAPH_IDS.pop(addr, None)


def _graph_uid(graph):
    addr = id(graph)
    cur = _GRAPH_IDS.get(addr)
    if cur is not None and cur[0]() is graph:
        return cur[1]
    uid = next(_GRAPH_SEQ)
    try:
        ref = weakref.ref(graph, lambda r, a=addr: _evict_graph_uid(r, a))
    except TypeError:
        return addr
    _GRAPH_IDS[addr] = (ref, uid)
    return uid


def descriptor_key(desc):
    if isinstance(desc, (str, int)):
        return str(desc)
    fields = dict(getattr(desc, "__dict__", {}))
    for key in (
        *getattr(desc, "__slots__", ()),
        *getattr(desc, "_fields", ()),
        "num_tokens",
        "num_reqs",
        "uniform_query_len",
        "cg_mode",
        "cudagraph_mode",
        "num_ubatches",
        "has_lora",
        "num_active_loras",
    ):
        if hasattr(desc, key):
            fields[key] = getattr(desc, key)
    return str(desc.num_tokens) + ":" + digest({k: getattr(v, "name", v) for k, v in fields.items()})


def graph_identity_map(items):
    """Include every descriptor, even when several query lengths share one bucket."""
    grouped = {}
    for key, graph in items:
        grouped.setdefault(str(getattr(key, "num_tokens", key)), []).append(
            (repr(key), _graph_uid(graph))
        )
    return {
        k: ids[0][1] if len(ids) == 1 else int(digest(sorted(ids))[:15], 16) for k, ids in grouped.items()
    }


@dataclass(frozen=True)
class GraphBankKey:
    cg_mode: str
    num_tokens: int
    num_reqs: int = 0
    uniform_query_len: int = 1
    num_ubatches: int = 1
    has_lora: bool = False


@dataclass
class PoolLease:
    pool: Any
    refs: int = 0


@dataclass
class GraphDescriptorLease:
    graph: Any
    pool: PoolLease
    artifact: Any = None
    refs: int = 0
    borrowed: bool = False


@dataclass
class Bank:
    version: str
    state: State = State.BUILDING
    descriptors: dict = field(default_factory=dict)
    borrowed: bool = False
    aux: list = field(default_factory=list)
    native_tag: int | None = None
    symbol_bucket_markers: dict = field(default_factory=dict)
    symbol_bucket_tags: dict = field(default_factory=dict)
    compiler_snapshot: Any = None
    binding_symbols: tuple = ()
    candidate_key: str = ""

    @property
    def descriptor_graphs(self):
        return {descriptor_key(d): _graph_uid(lease.graph) for d, lease in self.descriptors.items()}

    manager: Any = None
    params: Any = None
    artifact: Any = None
    captured_digest: str | None = None
    release_hooks: list = field(default_factory=list, repr=False, compare=False)

    @property
    def graph_map(self):
        return graph_identity_map((k, v.graph) for k, v in self.descriptors.items())


_LIBC = None
if sys.platform == "linux":
    try:
        import ctypes

        _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim.argtypes = [ctypes.c_size_t]
        _LIBC.malloc_trim.restype = ctypes.c_int
    except (ImportError, OSError, AttributeError):
        _LIBC = None


def _malloc_trim():
    """Best-effort return of free glibc arenas to the OS."""
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


def reclaim_memory(device=None):
    gc.collect()
    try:
        if device is not None:
            device.empty_cache()
    finally:
        _malloc_trim()


def reset_graph(graph):
    """Retire a last-owner UpdatableGraph without resetting shared descriptors."""
    inner = getattr(graph, "graph", None)
    owners = (graph,) if inner is None or inner is graph else (graph, inner)
    for owner in owners:
        for attr in ("tasks", "capture_resources", "provider_sizes", "_update_tasks", "workspaces"):
            resources = getattr(owner, attr, None)
            if isinstance(resources, (dict, list, set)):
                resources.clear()
    for owner in owners:
        reset = getattr(owner, "reset", None)
        if not callable(reset):
            reset = getattr(owner, "release_graphs", None)
        if callable(reset):
            reset()
    for attr in ("graph", "update_stream", "pool"):
        if attr in getattr(graph, "__dict__", {}):
            setattr(graph, attr, None)


def pool_key(pool):
    try:
        hash(pool)
    except TypeError:
        return ("unhashable", id(pool))
    return pool


def _param_tables(params):
    # GraphParams may use slots rather than an instance dictionary.
    names = set(getattr(params, "__dict__", ())) | {"events", "workspaces", "handles", "attn_params"}
    for name in names:
        table = getattr(params, name, None)
        if isinstance(table, (dict, list)):
            yield table


class GraphBankPool:
    def __init__(self, baseline, max_banks=2, device=None, *, on_retire_graph=None):
        if type(max_banks) is not int or max_banks not in (2, 3):
            raise ValueError("max_banks must be 2 or 3")
        self.max_banks, self.device = max_banks, device
        self.on_retire_graph = on_retire_graph
        self.baseline = self.active = baseline
        self.committed_banks, self.staged_banks = {}, {}
        self.pools, self.graphs = {}, {}

        self.suspended_for_sleep = False

    def adopt_base(self, manager, params, pool, *, captured_digest=None):
        if not manager.graphs or pool is None or self.committed_banks:
            raise ConsistencyError("missing or already attached boot graphs")
        self.begin("boot", self.baseline)
        bank = self.validate("boot", manager.graphs, pool, manager=manager, params=params)
        bank.borrowed = True
        for lease in bank.descriptors.values():
            lease.borrowed = True
        bank.captured_digest = captured_digest
        self.commit("boot", self.baseline)
        return bank

    def suspend_all_for_sleep(self):
        if self.staged_banks or self.suspended_for_sleep:
            raise ConsistencyError("cannot suspend pending or suspended banks")
        self.suspended_for_sleep = True
        for version in sorted(self.committed_banks, key=lambda k: k == self.baseline):
            self.release_bank(self.committed_banks.pop(version))

    def resume_from_sleep(self):
        """Reopen an empty pool only after the caller has verified the wake capture."""
        if not self.suspended_for_sleep or self.staged_banks or self.committed_banks:
            raise ConsistencyError("cannot resume unsuspended or occupied banks")
        self.suspended_for_sleep = False

    def inventory(self):
        return {k: b.state.value for k, b in self.committed_banks.items()}

    def begin(self, tx, version, *, replace_prewarm=False):
        if self.suspended_for_sleep or self.staged_banks or (version in self.committed_banks and not (replace_prewarm and self.committed_banks[version].state == State.PREWARMED)):
            raise ConsistencyError("busy or already resident")
        bank = self.staged_banks[tx] = Bank(version)
        return bank

    def validate(self, tx, graphs, pool, *, share_from=None, manager=None, params=None, artifact=None):
        bank = self.staged_banks[tx]
        if bank.state != State.BUILDING or not graphs:
            raise ConsistencyError("invalid capture")
        bank.manager, bank.params, bank.artifact = manager, params, artifact
        shared = self.committed_banks[share_from].descriptors if share_from is not None else {}
        for key in shared.keys() | graphs.keys():
            if key in graphs:
                graph = graphs[key]
                lease = self.graphs.get((key, id(graph)))
                if lease is None:
                    owner = self.pools.setdefault(pool_key(pool), PoolLease(pool))
                    lease = self.graphs[key, id(graph)] = GraphDescriptorLease(graph, owner, artifact)
            else:
                lease = shared[key]
            bank.descriptors[key] = lease
            lease.refs += 1
            lease.pool.refs += 1
        bank.state = State.VALIDATED
        return bank

    def select(self, tx, version):
        bank = self.staged_banks.get(tx) or self.committed_banks.get(version)
        if (
            not bank
            or bank.version != version
            or bank.state not in (State.ACTIVE, State.PREWARMED, State.VALIDATED)
        ):
            raise ConsistencyError("bank not reusable")
        return bank

    def eviction_candidate(self, version, *, prewarm=False):
        """Plan against the next active key without touching the committed LRU."""
        if version in self.committed_banks or len(self.committed_banks) < self.max_banks:
            return None
        active = self.active if prewarm else version
        candidates = [key for key in self.committed_banks if key not in (self.baseline, active)]
        if not candidates:
            raise ConsistencyError("no unpinned bank for prewarm", server_untouched=True)
        if any(b.compiler_snapshot for b in self.committed_banks.values()):
            if self.active in candidates and len(candidates) > 1:
                candidates.remove(self.active)
            return candidates[0]
        # Dict order breaks ties by last commit. Retain full banks over partial ones.
        return min(
            candidates,
            key=lambda k: sum(lease.refs == 1 for lease in self.committed_banks[k].descriptors.values()),
        )

    def commit(self, tx, version, *, prewarm=False, evict_version=None):
        bank = self.select(tx, version)
        if (
            not prewarm
            and evict_version is not None
            and evict_version not in (self.baseline, version)
            and evict_version in self.committed_banks
            and self.committed_banks[evict_version].state != State.PREWARMED
        ):
            victim = evict_version
        else:
            victim = self.eviction_candidate(version, prewarm=prewarm)
        self.staged_banks.pop(tx, None)
        if not prewarm:
            if self.active in self.committed_banks:
                self.committed_banks[self.active].state = State.VALIDATED
            bank.state = State.ACTIVE
            self.active = version
        elif version not in self.committed_banks:
            bank.state = State.PREWARMED
        replaced = self.committed_banks.pop(version, None)
        if replaced is not None and replaced is not bank:
            self.release_bank(replaced)
        old = self.committed_banks.pop(victim) if victim is not None else None
        self.committed_banks[version] = bank
        if old is not None:
            old.state = State.RETIRED
            self.release_bank(old)
        return victim

    def abort(self, tx, *, preserve_prewarm=False):
        if tx not in self.staged_banks:
            return
        if preserve_prewarm:
            return self.commit(tx, self.staged_banks[tx].version, prewarm=True)
        bank = self.staged_banks.pop(tx)
        bank.state = State.ABORTED
        self.release_bank(bank)

    def release_bank(self, bank):
        if self.device:
            self.device.synchronize()
        manager = bank.manager
        if not bank.borrowed and manager is not None and "run_fullgraph" in vars(manager):
            del manager.run_fullgraph
        retiring = False
        retired = {}
        for key, lease in bank.descriptors.items():
            lease.refs -= 1
            lease.pool.refs -= 1
            if not lease.refs:
                self.graphs.pop((key, id(lease.graph)))
                if not bank.borrowed:
                    retired[id(lease.graph)] = (lease.graph, lease.borrowed)
            if not lease.pool.refs:
                self.pools.pop(pool_key(lease.pool.pool))
                retiring = True
        unshared = all(lease.refs == 0 for lease in bank.descriptors.values())
        bank.descriptors.clear()
        if not bank.borrowed:
            for _, _, other in bank.aux:
                for graph in other.graphs.values():
                    retired.setdefault(id(graph), (graph, False))
            # A graph may also be reachable under another descriptor or draft manager.
            live = {id(item.graph) for item in self.graphs.values()}
            live.update(
                id(g)
                for banks in (self.committed_banks, self.staged_banks)
                for resident in banks.values() if resident is not bank
                for _, _, aux in resident.aux
                for g in aux.graphs.values()
            )
            for identity, (graph, borrowed) in retired.items():
                if identity in live:
                    unshared = False
                    continue
                if self.on_retire_graph is not None and not borrowed:
                    self.on_retire_graph(graph)
                reset_graph(graph)
            retired.clear()
            for _, _, other in bank.aux:
                other.graphs = {}
                other.pool = other.hidden_states = other.intermediate_tensors = None
                other.aux_hidden_states = []
            if unshared:
                release = getattr(manager, "release_graphs", None)
                if callable(release):
                    release()
            shared = {
                id(table)
                for banks in (self.committed_banks, self.staged_banks)
                for other_bank in banks.values()
                if other_bank is not bank
                for table in _param_tables(other_bank.params)
            }
            for table in _param_tables(bank.params):
                if id(table) not in shared:
                    table.clear()
            if manager is not None:
                manager.graphs = {}
                manager.hidden_states = manager.pool = manager.intermediate_tensors = None
                manager.aux_hidden_states = []
        bank.compiler_snapshot = None
        while bank.release_hooks:
            bank.release_hooks.pop()()
        bank.symbol_bucket_markers.clear()
        bank.symbol_bucket_tags.clear()
        bank.aux.clear()
        bank.manager = bank.params = bank.artifact = None
        # Drop the bound release method and the last auxiliary graph before GC.
        release = lease = manager = table = graph = other = None
        reclaim_memory(self.device if retiring else None)
