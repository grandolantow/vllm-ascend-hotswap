"""Pure restoration checks. Only a unanimous untouched vote permits skipping probes."""

from dataclasses import dataclass
from enum import Enum

from .types import RecoveryRequired, Verdict
from .witness import fresh, index_ranks, parity, recovery_coverage


@dataclass(frozen=True)
class RestorationMismatch:
    field: str
    message: str
    rank: int | None = None
    probe_id: str | None = None


class RestorationMode(str, Enum):
    UNTOUCHED = "untouched"
    ABORT = "abort"
    TRIAL_ABORT = "trial_abort"
    RESTART = "restart"


def abort_mode(ctx, ranks):
    votes = ctx.votes
    if (
        not ctx.materialized
        and not ctx.shadow
        and len(votes) == len(ranks)
        and {r.rank for r in votes} == set(ranks)
        and any(r.error for r in votes)
        and all(
            r.server_untouched is True
            and r.op == "prepare"
            and r.tx_id == ctx.env.tx_id
            and r.controller_term == ctx.env.controller_term
            and r.version == ctx.base
            for r in votes
        )
    ):
        return RestorationMode.UNTOUCHED
    return RestorationMode.ABORT


def verify_restart_identity(saved, current):
    if current.keys() != saved.keys():
        raise RecoveryRequired("restart rank set changed")
    fresh(saved.values(), current.values())
    if any(p.incarnation_epoch != saved[k].incarnation_epoch + 1 for k, p in current.items()):
        raise RecoveryRequired("incarnation epoch not incremented")


def verify_restoration(before, report, mode, *, probes=(), numeric=False, saved=None):
    """Return all mismatches against arm rows (or freshly inspected restart rows)."""
    mode = RestorationMode(mode)
    ranks = {r.rank for r in before}
    old = index_ranks(before, ranks)
    index_ranks(report.ranks, ranks)
    reasons = []

    def mismatch(field, message, *, rank=None, probe_id=None):
        reasons.append(RestorationMismatch(field, message, rank, probe_id))

    fields = ("incarnation", "logical_state")
    if mode == RestorationMode.RESTART:
        verify_restart_identity(saved, {k: r.incarnation for k, r in old.items()})
        if not parity(report.probes):
            mismatch("parity", "restart parity")
        if probes and len(report.probes) != len(probes):
            mismatch("probe_count", "restart probe count")
        for request, result in zip(probes, report.probes):
            if isinstance(request, dict) and (
                request.get("id", result.probe_id) != result.probe_id
                or (request.get("expected_digest") and request["expected_digest"] != result.output_digest)
            ):
                mismatch("probe", f"restart probe mismatch {result.probe_id}", probe_id=result.probe_id)
    else:
        fields += ("bank_states", "graph_map")
    if mode == RestorationMode.TRIAL_ABORT:
        fields += ("descriptor_graphs", "compiler_witness")
        if report.restore_accuracy_passed is not True:
            mismatch("restore_accuracy_passed", "restore_accuracy_passed=False")
        if report.verdict not in (Verdict.UNVERIFIED, Verdict.RESTORE_VERIFIED):
            mismatch("verdict", "invalid verdict")
        if not report.production_compatible or report.rejection_reasons:
            mismatch("production_compatible", "incompatible restore report")
        if not recovery_coverage(probes, report.probes, numeric=numeric):
            mismatch("recovery_coverage", "restore coverage")
    elif mode == RestorationMode.ABORT:
        if not report.probes:
            mismatch("probes", "missing restore probes")
        for p in report.probes:
            if not parity((p,)):
                mismatch(
                    "parity",
                    f"probe {p.probe_id} actual={p.output_digest} expected={p.expected_digest}",
                    probe_id=p.probe_id,
                )
        if not report.restore_accuracy_passed:
            mismatch("restore_accuracy_passed", "restore_accuracy_passed=False")
    for r in report.ranks:
        if mode == RestorationMode.TRIAL_ABORT and r.stream_state_unknown:
            mismatch("stream_state_unknown", f"rank {r.rank} unknown stream state", rank=r.rank)
        for field in fields:
            actual, expected = getattr(r, field), getattr(old[r.rank], field)
            if actual != expected:
                mismatch(
                    field, f"rank {r.rank} {field} actual={actual!r} expected={expected!r}", rank=r.rank
                )
        if r.pending_tx is not None:
            mismatch(
                "pending_tx", f"rank {r.rank} pending_tx={r.pending_tx!r} expected=None", rank=r.rank
            )
    return tuple(reasons)
