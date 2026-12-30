"""Synchronous, admission-fenced vLLM collective transport and client probes."""

import os
from time import monotonic_ns

from ..core.protocol import WITNESS_OPS
from ..core.types import ProbeOutcome, RankReceipt, RankWitness, RecoveryRequired, digest, strict_rpc_ok
from ..core.wire import _unpack_row, to_wire
from .attach import assigned_devices
from .numeric import excluded_window, numeric, spec_totals, speculation, with_spec
from .runtime import allow_nz2
from .worker import SerialAdapter


class VllmAscendHotSwapAdapter(SerialAdapter):
    fuse_witness = True

    def __init__(
        self,
        llm,
        ranks,
        *,
        generate,
        probes=(),
        route="hybridrsi_control",
        max_banks=2,
        preserve_boot_freeze: bool = True,
    ):
        if type(max_banks) is not int or max_banks not in (2, 3):
            raise ValueError("max_banks must be 2 or 3")
        self.max_banks = max_banks
        self.preserve_boot_freeze = preserve_boot_freeze
        self.llm, self._ranks, self.generate, self.route = llm, frozenset(ranks), generate, route
        self.probes = probes
        self.last = {}
        self._tx_paused = self.fenced = self.sleeping = False
        self._admission_guard = None
        import threading

        self.admission = threading.Lock()

    def _collect(self, method, *args, **kwargs):
        try:
            timeout = (
                180 if method == self.route and args and args[0] in ("install", "materialize") else 60
            )
            rows = self.llm.collective_rpc(
                method, args=tuple(to_wire(args)), kwargs=to_wire(kwargs), timeout=timeout
            )
        except Exception as exc:
            raise RecoveryRequired("uncertain collective delivery") from exc
        if not isinstance(rows, (list, tuple)) or len(rows) != len(self.ranks):
            raise RecoveryRequired("incomplete collective")
        return rows

    def hotswap_control(self, op, *args, **kwargs):
        return self._collect(self.route, op, *args, **kwargs)

    hybridrsi_control = hotswap_control

    def check_cleanliness(self):
        return self.hotswap_control("check_cleanliness")

    def rss_anatomy(self):
        return self.hotswap_control("rss_anatomy")

    def utility(self, method, *args, **kwargs):
        self._acks(self._collect(method, *args, **kwargs))

    def flush_cache(self):
        self.utility("orsi_flush_cache")

    def _sleep_transition(self, op, expected, **kw):
        native = getattr(self.llm, op, None)
        rows = [native(**kw)] if callable(native) else self._collect(op, **kw)
        if any(r is not None and not strict_rpc_ok(r) for r in rows):
            raise RecoveryRequired("sleep/wake failed")
        engine = getattr(self.llm, "llm_engine", None)
        readback = next(
            (
                fn
                for owner in (self.llm, engine, getattr(engine, "engine_core", None))
                if callable(fn := getattr(owner, "is_sleeping", None))
            ),
            None,
        )
        states = [readback()] if readback is not None else self._collect("is_sleeping")
        if any(state is not expected for state in states):
            raise RecoveryRequired("sleep state mismatch")

    def sleep(self, **kw):
        with self.admission:
            self.utility("vahs_sleep_preflight", kw.get("level", 1))
            self.sleeping = True
            self.utility("vahs_suspend")
            self._sleep_transition("sleep", True, **kw)

    def wake_up(self, **kw):
        with self.admission:
            bypass = allow_nz2()
            try:
                if bypass:
                    self.utility("vahs_wake_begin")
                self._sleep_transition("wake_up", False, **kw)
            finally:
                if bypass:
                    self.utility("vahs_wake_end")
            self.utility("vahs_wake_verify")
            self.sleeping = False

    def freeze_stats(self):
        self.utility(self.route, "freeze_stats")

    def install(self, **kw):
        if len(assigned_devices()) != len(self.ranks):
            raise ValueError("one assigned card per rank required")
        kw.setdefault("max_banks", self.max_banks)
        kw.setdefault("preserve_boot_freeze", self.preserve_boot_freeze)
        self.utility(self.route, "install", **kw)

    def inject_once(self, op, rank):
        if (
            os.getenv("VAHS_ALLOW_FAULT_INJECT", os.getenv("HYBRIDRSI_ALLOW_FAULT_INJECT")) != "1"
            or op not in ("prepare", "activate")
            or rank not in self.ranks
        ):
            raise ValueError("invalid or disabled injection")
        self.utility(self.route, "inject_once", op, rank)

    def rpc(self, envelope, op, *args, **kwargs):
        if op in ("pause", "resume", "trial_open", "trial_start", "trial_stop"):
            with self.admission:
                self._tx_paused = True
        if op == "active":
            kwargs["flush_after"] = True
        rows = self._collect(self.route, op, envelope, *args, **kwargs)
        if op not in ("pause", "resume"):
            cls = RankWitness if op in WITNESS_OPS else RankReceipt
            try:
                rows = [_unpack_row(r, cls) for r in rows]
            except (TypeError, KeyError, ValueError) as exc:
                raise RecoveryRequired("malformed worker reply") from exc
        if op in ("pause", "resume"):
            self._acks(rows)
        self.last[op] = rows
        return rows

    @property
    def paused(self):
        """Preserve the aggregate pause readback for existing clients."""
        return self._tx_paused or self.sleeping or self.fenced

    @paused.setter
    def paused(self, value):
        with self.admission:
            self._tx_paused = value

    def set_admission_guard(self, guard):
        with self.admission:
            self._admission_guard = guard

    def fence_admission(self):
        with self.admission:
            self.fenced = True

    def release_trial_admission(self):
        with self.admission:
            self._tx_paused = False

    def release_admission(self):
        with self.admission:
            self._tx_paused = self.fenced = False

    async def discard_shadow(self, tx_id):
        self.utility(self.route, "discard_shadow", tx_id)

    def snapshots(self, *, include_memory=False):
        return [
            (_unpack_row(r, RankWitness), dispatch, version)
            for r, dispatch, version in self._collect(
                self.route, "snapshot", include_memory=include_memory
            )
        ]

    def memory(self):
        return self._collect("hsb_memory")

    def infer(self, request):
        with self.admission:
            if self.paused:
                raise RecoveryRequired("admission fenced")
            guard = self._admission_guard
        # The SQLite owner may need the admission lock to fence a stale term.
        if guard is not None:
            try:
                guard()
            except RecoveryRequired as exc:
                raise RecoveryRequired("admission fenced") from exc
        with self.admission:
            if self.paused or guard is not self._admission_guard:
                raise RecoveryRequired("admission fenced")
            return self.generate(request)

    def probe(self, stage, probes, *, record_dispatch=False):
        self.last["dispatch_" + stage] = []
        probes = tuple(probes or self.probes)
        record_dispatch = stage == "active" and (
            record_dispatch or any(p.get("record_dispatch") for p in probes)
        )
        if record_dispatch:
            before = {r.rank: r.post_apply_witness for r in self.last["activate"]}
            if any(row is None for row in before.values()):
                before = {row.rank: row for row, _, _ in self.snapshots()}
        samples = []
        initial = spec_totals(speculation(self.llm, probes))
        for p in probes:
            start = monotonic_ns()
            outputs = ()
            excluded = stage == "active" and (p.get("excluded_descriptor") or p.get("excluded_probe"))
            if excluded:
                tx_id = self.last["activate"][0].tx_id
                self.utility(self.route, "excluded_probe", tx_id, excluded_window(p))
            try:
                if "expected_top20" in p:
                    outputs = self.generate(dict(p["request"], logprobs=20))
                    tokens = [list(o.token_ids) for o in outputs]
                else:
                    tokens = self.generate(p["request"])
            finally:
                if excluded:
                    self.utility(self.route, "excluded_probe", tx_id, None)
            if record_dispatch:
                dispatch = {}
                for r, buckets, _ in self.snapshots():
                    count = r.graph_replays - before[r.rank].graph_replays
                    if 0 < count <= len(buckets):
                        dispatch[r.rank] = buckets[-count:]
                    before[r.rank] = r
                self.last["dispatch_" + stage].append((p["request"].get("batch", 1), dispatch))
            expected = p.get("expected_digest") or digest(p["expected"])
            if "first_token" in p:
                valid = len(tokens) == len(p["expected"]) and all(
                    len(t) == p["request"]["max_tokens"] and t[0] == p["first_token"] for t in tokens
                )
                expected = None if valid else expected
            else:
                valid = digest(tokens) == expected
            row = ProbeOutcome(
                p.get("id", "canary"),
                len(tokens),
                tuple(map(tuple, tokens)),
                digest(tokens),
                expected,
                valid,
                (monotonic_ns() - start) / 1e6,
                excluded_descriptor=p.get("excluded_descriptor", ""),
            )
            samples.append(
                numeric(
                    row,
                    p,
                    outputs,
                    strict=stage == "restored"
                    or getattr(self, "strict_probe", False)
                    or p.get("strict", False),
                )
            )
        yield from with_spec(samples, initial, spec_totals(speculation(self.llm, probes)))


VllmAscendAdapter = VllmAscendHotSwapAdapter
