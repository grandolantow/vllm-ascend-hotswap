"""Evaluate baseline, post-capture and inference windows independently on every rank."""

from dataclasses import replace
from .cold_verify import greedy_matches, top20_metrics
import math
import re
from .types import (
    HotSwapTier,
    Verdict,
    WitnessRejectedError,
    CompiledOpBypassError,
    IdentityNotRefreshedError,
    ExecutionUnitWitness,
    digest,
)


def valid_aot(w):
    counts = (
        w.boot_aot_loaded_delta,
        w.verified_shadow_aot_loaded_delta,
        w.unattributed_aot_loaded_delta,
    )
    if any(
        type(n) is not int or n < 0
        for n in (*counts, w.aot_artifacts_loaded_delta, w.expected_shadow_units)
    ):
        return False
    if counts[0] or counts[2] or sum(counts) != w.aot_artifacts_loaded_delta:
        return False
    if w.compiler_source == "verified_shadow":
        return bool(
            counts[1] == w.expected_shadow_units > 0
            and not w.backend_compilations_delta
            and not w.dynamo_unique_graphs_delta
            and not w.compile_cache_hit
            and w.before_domain == w.region_domain == "fx_ir"
            and re.fullmatch("[a-f0-9]{64}", w.shadow_artifact_sha256)
        )
    return not counts[1] and not w.expected_shadow_units and not w.shadow_artifact_sha256


def index_ranks(rows, expected):
    indexed = {r.rank: r for r in rows}
    if not expected or len(rows) != len(indexed) or indexed.keys() != set(expected):
        raise WitnessRejectedError("rank set mismatch")
    for row in rows:
        p = row.incarnation
        if (p.rank, p.dp_rank, p.global_rank) != (row.rank, row.dp_rank, row.rank) or not all(
            (p.node_uuid, p.container_ns, p.pid, p.proc_start_time, p.worker_uuid, p.device_uuid)
        ):
            raise IdentityNotRefreshedError("invalid worker identity")
    if any(r.logical_state.dp_size > 1 for r in rows):
        layout = {(r.incarnation.dp_rank, r.incarnation.tp_rank) for r in rows}
        state = rows[0].logical_state
        if layout != {(d, t) for d in range(state.dp_size) for t in range(state.tp_size)}:
            raise IdentityNotRefreshedError("DP/TP participant mismatch")
    for key in (lambda p: p.process_key(), lambda p: p.worker_uuid, lambda p: p.device_uuid):
        if len({key(row.incarnation) for row in rows}) != len(rows):
            raise IdentityNotRefreshedError("duplicate worker identity")
    return indexed


def fresh(old, new):
    if {p.worker_uuid for p in old} & {p.worker_uuid for p in new} or {p.process_key() for p in old} & {
        p.process_key() for p in new
    }:
        raise IdentityNotRefreshedError("partial or fake restart")


def numeric_coverage(probes, strict=False):
    samples = [p for p in probes if p.top20]
    if not samples:
        return False
    for p in samples:
        if (
            p.expected_digest is None
            or p.mean_kl is None
            or p.p99_abs_logprob_diff is None
            or len(p.token_ids) != p.batch_size
            or not greedy_matches(p.token_ids, p.top20)
            or len(p.top20) != p.batch_size
            or any(len(t) != len(v) for t, v in zip(p.token_ids, p.top20))
            or strict
            and (p.mean_kl != 0 or p.p99_abs_logprob_diff != 0 or p.max_abs_logit_diff not in (None, 0))
        ):
            return False
        try:
            observed = top20_metrics(p.expected_top20, p.top20, strict=strict)
            if (
                any(getattr(p, k) != v for k, v in observed.items())
                or digest(p.token_ids) != p.output_digest
            ):
                return False
        except (ValueError, TypeError, OverflowError):
            return False
    return True


def parity(probes):
    return bool(probes) and all(
        p.parity_ok is True
        and p.output_digest
        and p.nonfinite_count == 0
        and p.topk_mismatch == 0
        and (p.expected_digest is None or p.output_digest == p.expected_digest)
        and (
            p.max_abs_logit_diff is None
            or math.isfinite(p.max_abs_logit_diff)
            and 0 <= p.max_abs_logit_diff <= (1e-3 if p.top20 else 0)
        )
        and (p.p99_abs_logprob_diff is None or 0 <= p.p99_abs_logprob_diff <= 0.02)
        and (p.mean_kl is None or 0 <= p.mean_kl <= 1e-4)
        for p in probes
    )


def recovery_coverage(requests, probes, *, numeric):
    """Bind every requested recovery canary to its frozen reference, allowing extra observations."""
    if not parity(probes):
        return False
    if (numeric or any(p.top20 for p in probes)) and not numeric_coverage(probes, strict=True):
        return False
    remaining = iter(probes)
    for request in requests:
        if not isinstance(request, dict):
            return False
        key = request.get("id", "canary")
        result = next((p for p in remaining if p.probe_id == key), None)
        if result is None:
            return False
        expected = request.get("expected_digest")
        if "expected" in request:
            if expected is not None and expected != digest(request["expected"]):
                return False
            expected = digest(request["expected"])
        if expected is not None and (result.output_digest != expected or digest(result.token_ids) != expected):
            return False
        if "expected_top20" in request and (
            not result.top20 or digest(result.expected_top20) != digest(request["expected_top20"])
        ):
            return False
    return True


def _failed_probes(probes):
    return [
        dict(
            probe_id=p.probe_id,
            batch_size=p.batch_size,
            token_ids=p.token_ids,
            output_digest=(p.output_digest or "")[:12],
            expected_digest=(p.expected_digest or "")[:12],
            nonfinite_count=p.nonfinite_count,
        )
        for p in probes
        if not parity((p,))
    ]


def execution_unit(
    before,
    after,
    installed,
    expected,
    graph_artifact,
    *,
    request_id=None,
    batch_id=None,
    batch=None,
    buckets=(),
    candidate=None,
):
    for key in (installed, expected, graph_artifact):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise WitnessRejectedError("invalid artifact digest")

    def delta(name):
        a, b = getattr(before, name), getattr(after, name)
        return sum(v - a.get(k, 0) for k, v in b.items())

    hits = after.device_markers.get(installed, 0) - before.device_markers.get(installed, 0)
    other = delta("device_markers") - hits
    replays = after.graph_replays - before.graph_replays
    return ExecutionUnitWitness(
        after.rank,
        after.dp_rank,
        after.incarnation.to_hsb_worker(),
        installed,
        expected,
        graph_artifact,
        digest([after.graph_map, getattr(after.compiler_witness, "compiler_epoch", 0)]),
        request_id,
        delta("capture_call_counts"),
        hits,
        after.device_markers.get(candidate, 0) - before.device_markers.get(candidate, 0)
        if candidate
        else 0,
        replays,
        replays,
        after.decode_python_calls - before.decode_python_calls,
        hits,
        other,
        tuple(buckets),
        batch_id,
        batch,
    )


HOST_SLOTS = {"policy", "sampler", "logits_processor"}


def required_replay_buckets(plan, probes=()):
    return (
        {
            k
            for k, v in plan.descriptors.items()
            if v[0] in (plan.affected_buckets or ()) and k not in plan.excluded_descriptors
        }
        if plan.descriptors
        else set(map(str, plan.affected_buckets or ()))
    )


def bucket_proof(plan, before, after, probes):
    minimum = max(2, plan.min_replays)
    required = required_replay_buckets(plan)
    excluded = set(plan.excluded_descriptors)

    def delta(x, y, k):
        a, b = x.get(k, 0), y.get(k, 0)
        if type(a) is not int or type(b) is not int or not 0 <= a <= b:
            raise WitnessRejectedError("invalid bucket counter")
        return b - a

    if getattr(after, "decode_python_calls", 0) != getattr(before, "decode_python_calls", 0):
        return False
    old_calls = getattr(before, "excluded_probe_calls", {})
    new_calls = getattr(after, "excluded_probe_calls", {})
    if any(delta(old_calls, new_calls, k) and k not in excluded for k in old_calls.keys() | new_calls.keys()):
        return False
    if not required or before.descriptor_graphs != after.descriptor_graphs:
        return False
    if not all(after.descriptor_graphs.get(k) for k in required | excluded):
        return False
    if before.symbol_bucket_tags != after.symbol_bucket_tags or before.markerless != after.markerless:
        return False
    if before.symbol_bucket_markers.keys() != after.symbol_bucket_markers.keys():
        return False
    if after.markerless and after.symbol_bucket_markers:
        return False
    if len({p.probe_id for p in probes if p.excluded_descriptor}) != sum(
        bool(p.excluded_descriptor) for p in probes
    ):
        return False
    if (
        sum(
            delta(before.bucket_replays, after.bucket_replays, k)
            for k in before.bucket_replays.keys() | after.bucket_replays.keys()
        )
        != after.graph_replays - before.graph_replays
    ):
        return False
    for key in required | excluded:
        count = delta(before.bucket_replays, after.bucket_replays, key)
        if key in excluded:
            if count or not any(
                p.excluded_descriptor == key
                and p.parity_ok
                and p.token_ids
                and key in plan.descriptors
                and len(p.token_ids) == plan.descriptors[key][1] * getattr(getattr(after,"logical_state",None),"dp_size",1)
                and all(len(seq) >= 2 for seq in p.token_ids)
                and (plan.descriptors[key][0] == plan.descriptors[key][1]
                     or tuple(plan.descriptors[key]) in getattr(after, "decode_shapes", ())
                     or getattr(p, "decode_shape", ()) == tuple(plan.descriptors[key]))
                for p in probes
            ):
                return False
        elif count < minimum:
            return False
        if after.markerless:
            continue
        symbols = set(plan.executable_targets or ("attention",))
        symbols.update(getattr(plan, "draft_targets", ()))
        symbols.update(s for s in after.symbol_bucket_markers if s.startswith("draft:"))
        if key in excluded:
            symbols.update(after.symbol_bucket_markers)
        if (
            plan.executable_targets
            and "attention@" + str(plan.descriptors.get(key, (key,))[0]) in plan.affected_slots
        ):
            symbols = {*symbols, "attention"}
        for symbol in symbols:
            a, b = (
                before.symbol_bucket_markers.get(symbol, {}),
                after.symbol_bucket_markers.get(symbol, {}),
            )
            if key not in a or key not in b:
                return False
            value = delta(a, b, key)
            if key in excluded:
                if value:
                    return False
            elif value < minimum:
                return False
    return True


def first_difference(rank, left, right):
    for region in sorted(left.keys() | right.keys()):
        a, b = left.get(region, []), right.get(region, [])
        for index in range(max(len(a), len(b))):
            x = a[index] if index < len(a) else None
            y = b[index] if index < len(b) else None
            if x != y:
                return f"rank={rank} region={region} node={index} lengths={len(a)},{len(b)} left={x!r} right={y!r}"
    return ""


class WitnessGate:
    def __init__(self, expected_ranks=None):
        self.expected_ranks = expected_ranks

    def evaluate(self, plan, arm, post, active):
        expected = self.expected_ranks if self.expected_ranks is not None else {r.rank for r in arm.ranks}
        old, before, current = [index_ranks(w.ranks, expected) for w in (arm, post, active)]
        if (
            (arm.stage, post.stage, active.stage) != ("arm", "post_apply", "active")
            or not arm.tx_id == post.tx_id == active.tx_id
            or post.expected_version != active.expected_version
        ):
            raise WitnessRejectedError("stage or transaction mismatch")
        generation = plan.effective_tier == HotSwapTier.L4_GENERATION_SWAP
        if generation:
            fresh([r.incarnation for r in old.values()], [r.incarnation for r in current.values()])
        zero, fallback, errors = [], [], []
        compatible = active.production_compatible and post.production_compatible
        for rank in sorted(expected):
            a, b, c = old[rank], before[rank], current[rank]
            if (
                a.pending_tx is not None
                or b.pending_tx != active.tx_id
                or c.pending_tx != active.tx_id
                or a.version != arm.expected_version
                or b.version != active.expected_version
                or c.version != b.version
                or b.incarnation != c.incarnation
                or b.logical_state != c.logical_state
                or (not generation and a.incarnation != b.incarnation)
                or any(r.stream_state_unknown for r in (a, b, c))
            ):
                errors.append("identity or stream mismatch")
            if not generation and any(
                getattr(a.logical_state, key) != getattr(c.logical_state, key)
                for key in (
                    "model_ref",
                    "dtype",
                    "config_sha256",
                    "weight_content_digest",
                    "nparam",
                    "tp_size",
                    "dp_size",
                    "pp_size",
                    "ep_enabled",
                )
            ):
                errors.append("resident weight or model drift")
            if plan.recapture_decode_graph and (
                c.active_bank_count != 1 or not c.graph_map or b.graph_map != c.graph_map
            ):
                errors.append("lost active graph")
            for row in (b, c):
                cw = row.compiler_witness
                if row.dynamo_graph_breaks_delta or (cw and cw.dynamo_graph_breaks_delta):
                    errors.append("Dynamo graph break")
                if cw and (
                    not cw.production_compatible
                    or cw.compilation_mode_before != cw.compilation_mode_after
                ):
                    compatible = False
            if plan.requires_compiler_invalidation:
                cw = c.compiler_witness
                if any(row.compiler_witness and not valid_aot(row.compiler_witness) for row in (b, c)):
                    errors.append("AOT_TIER2_STALE_RELOAD")
                if (
                    not cw
                    or not cw.compiler_artifact_digest_after
                    or not cw.compiler_artifact_digest_before
                    or cw.compiler_artifact_digest_after == cw.compiler_artifact_digest_before
                    or cw != b.compiler_witness
                    or cw.compiler_source not in ("fresh_compile", "snapshot_restore", "verified_shadow")
                    or (
                        cw.compiler_source == "snapshot_restore"
                        and (
                            cw.backend_compilations_delta
                            or cw.wrappers_reset_count
                            or c.prefill_calls <= b.prefill_calls
                            or not cw.executable_sha256
                        )
                    )
                    or (
                        cw.compiler_source == "fresh_compile"
                        and (
                            cw.backend_compilations_delta < 1
                            or cw.compile_cache_hit
                            or cw.before_domain != "fx_ir"
                            or cw.region_domain != "fx_ir"
                        )
                    )
                    or str(cw.compilation_mode_after).upper() in ("0", "NONE", "")
                ):
                    errors.append("unchanged or missing compiler artifact")
            evidence = []
            if plan.launch_updates and not generation:
                requested = plan.launch_updates
                scheduled, batched = "max_num_scheduled_tokens", "max_num_batched_tokens"
                # The only implicit write allowed is a clamp to the requested batch
                # limit. Rollback restores the prior pair, which may have differed.
                if (
                    batched in requested
                    and scheduled not in requested
                    and scheduled in (c.runtime_readback or {})
                ):
                    requested = {**requested, scheduled: requested[batched]}
                if (
                    not c.runtime_readback
                    or b.runtime_readback != c.runtime_readback
                    or c.runtime_readback.keys() != requested.keys()
                    or (not plan.rollback and c.runtime_readback != requested)
                ):
                    errors.append("missing or inconsistent runtime read-back")
                else:
                    evidence.append(1)
            if plan.rollback and plan.deleted_members:
                if b.removed_symbols != plan.deleted_members or c.removed_symbols != plan.deleted_members:
                    errors.append("rollback member still present")
                else:
                    evidence.append(1)
            if plan.recapture_decode_graph:
                if c.markerless:
                    if not (
                        plan.rollback
                        and b.markerless
                        and c.graph_map == c.base_graph_map == b.base_graph_map
                        and all(
                            c.graph_map.get(str(n)) and c.graph_map[str(n)] != a.graph_map.get(str(n))
                            for n in plan.affected_buckets
                        )
                        and b.device_markers == c.device_markers
                    ):
                        errors.append("unproved markerless rollback")
                    evidence.append(1)
                for symbol in () if c.markerless else plan.executable_targets:
                    evidence.append(c.device_markers.get(symbol, 0) - b.device_markers.get(symbol, 0))
                for slot in () if c.markerless else plan.affected_slots:
                    if "@" in slot:
                        bucket = slot.rsplit("@", 1)[1]
                        if int(bucket) in plan.excluded_buckets:
                            continue
                        evidence.append(c.bucket_markers.get(bucket, 0) - b.bucket_markers.get(bucket, 0))
                    elif slot in ("policy", "sampler", "logits_processor"):
                        evidence.append(
                            c.infer_call_counts.get(slot, 0) - b.infer_call_counts.get(slot, 0)
                        )
                    else:
                        key = slot if slot in c.device_markers else c.version
                        evidence.append(c.device_markers.get(key, 0) - b.device_markers.get(key, 0))
                if (
                    not bucket_proof(plan, b, c, active.probes)
                    or type(c.graph_replays) is not int
                    or type(b.graph_replays) is not int
                    or c.graph_replays - b.graph_replays < max(2, plan.min_replays)
                    or c.decode_python_calls != b.decode_python_calls
                    or any(not c.graph_map.get(str(n)) for n in plan.affected_buckets)
                    or any(
                        c.bucket_replays.get(n, 0) - b.bucket_replays.get(n, 0) < max(2, plan.min_replays)
                        for n in required_replay_buckets(plan, active.probes)
                    )
                ):
                    fallback.append(rank)
                if c.execution_unit and (
                    c.execution_unit.other_markers_delta
                    or c.execution_unit.graph_artifact != c.execution_unit.installed_artifact
                ):
                    errors.append("graph artifact or marker mismatch")
            elif generation:
                evidence.append(
                    sum(v - b.infer_call_counts.get(k, 0) for k, v in c.infer_call_counts.items())
                )
            else:
                for key in (*plan.affected_slots, *plan.affected_symbols):
                    evidence.append(c.infer_call_counts.get(key, 0) - b.infer_call_counts.get(key, 0))
            if min(evidence, default=0) <= 0:
                zero.append(rank)
        if not compatible:
            errors.append("COMPILATION_DOWNGRADE_DETECTED")
        if zero:
            errors.append(
                "X01_IN_GRAPH_SILENT_MISS"
                if plan.requires_compiler_invalidation
                else "capture_only_no_infer_hits"
            )
        if fallback:
            errors.append("GRAPH_DISCONTINUITY")
        accurate = parity(active.probes)
        if plan.recapture_decode_graph or plan.requires_compiler_invalidation or any(p.top20 for p in active.probes):
            accurate &= numeric_coverage(active.probes, plan.rollback or plan.recapture_clean_graph)
        if not accurate:
            errors.append(f"candidate parity missing or failed: {_failed_probes(active.probes)}")
        compiled = plan.requires_compiler_invalidation
        verdict = (
            Verdict.RECOMPILED_VERIFIED
            if compiled
            else Verdict.GENERATION_VERIFIED
            if generation
            else Verdict.HOT_VERIFIED
        )
        report = replace(
            active,
            ok=not errors,
            verdict=Verdict.REJECTED if errors else verdict,
            dispatch_verified=not errors,
            device_execution_verified=plan.recapture_decode_graph and not errors,
            semantic_effect_verified=accurate,
            candidate_accuracy_passed=accurate,
            restore_accuracy_passed=False,
            zero_infer_ranks=tuple(zero),
            eager_fallback_ranks=tuple(fallback),
            production_compatible=compatible,
            compiled_bypass_detected=not compatible
            or compiled
            and (bool(zero) or "AOT_TIER2_STALE_RELOAD" in errors),
            rejection_reasons=tuple(errors),
        )
        if errors:
            error = CompiledOpBypassError if compiled or not compatible else WitnessRejectedError
            raise error(", ".join(errors), report=report)
        return report

    def evaluate_clean(self, plan, arm, verified, post, active):
        """Only the clean graph survives. Never infer target execution from output alone."""
        if not plan.recapture_clean_graph or not verified.ok:
            raise WitnessRejectedError("missing stage one")
        expected = self.expected_ranks or {r.rank for r in arm.ranks}
        roots, first, before, last = [
            index_ranks(w.ranks, expected) for w in (arm, verified, post, active)
        ]

        def outputs(report):
            return [
                (p.probe_id, p.batch_size, p.token_ids, p.output_digest, p.top20) for p in report.probes
            ]

        if not (
            arm.tx_id == verified.tx_id == post.tx_id == active.tx_id
            and post.stage == "post_apply"
            and active.stage == "active"
            and verified.expected_version == post.expected_version == active.expected_version
            and active.production_compatible
            and parity(active.probes)
            and numeric_coverage(active.probes)
            and outputs(active) == outputs(verified)
            and all(
                a.max_abs_logit_diff == b.max_abs_logit_diff
                for a, b in zip(active.probes, verified.probes, strict=True)
            )
            and all(p.nonfinite_count == 0 for p in active.probes)
        ):
            raise WitnessRejectedError(
                f"clean probe or transaction drift: {_failed_probes(active.probes)}", report=active
            )
        for rank, v in first.items():
            a, b, c = roots[rank], before[rank], last[rank]
            if not (
                b.incarnation == c.incarnation == v.incarnation
                and b.pending_tx == c.pending_tx == active.tx_id
                and b.logical_state == c.logical_state == v.logical_state
                and b.version == c.version == v.version
                and b.graph_map == c.graph_map
                and b.markerless
                and c.markerless
                and not b.symbol_bucket_markers
                and not c.symbol_bucket_markers
                and bucket_proof(plan, b, c, active.probes)
                and all(
                    c.descriptor_graphs.get(k)
                    not in (a.descriptor_graphs.get(k), v.descriptor_graphs.get(k))
                    for k in required_replay_buckets(plan)
                )
                and not b.bucket_markers
                and not c.bucket_markers
                and c.graph_replays - b.graph_replays >= max(2, plan.min_replays)
                and b.device_markers == c.device_markers
                and c.active_bank_count == 1
                and not c.stream_state_unknown
                and c.decode_python_calls == b.decode_python_calls
                and c.code_fingerprint
                and v.code_fingerprint == b.code_fingerprint == c.code_fingerprint
                and (plan.requires_compiler_invalidation or not c.dynamo_graph_breaks_delta)
            ):
                raise WitnessRejectedError("clean identity, code or marker drift")
            for bucket in map(str, plan.affected_buckets):
                if (
                    not c.graph_map.get(bucket)
                    or c.graph_map[bucket] in (a.graph_map.get(bucket), v.graph_map.get(bucket))
                    or (
                        bucket in required_replay_buckets(plan, active.probes)
                        and c.bucket_replays.get(bucket, 0) - b.bucket_replays.get(bucket, 0)
                        < max(2, plan.min_replays)
                    )
                ):
                    raise WitnessRejectedError("clean bucket identity or replay failure")
            if any(
                c.infer_call_counts.get(k, 0) <= b.infer_call_counts.get(k, 0)
                for k in HOST_SLOTS.intersection(plan.affected_slots)
            ):
                raise WitnessRejectedError("clean host policy bypass")
            if plan.requires_compiler_invalidation:
                x, y = v.compiler_witness, c.compiler_witness
                reasons = []
                if not x:
                    reasons.append("missing marked witness x")
                if not y:
                    reasons.append("missing clean witness y")
                if y != b.compiler_witness:
                    changed = [
                        name
                        for name, value in vars(y or b.compiler_witness).items()
                        if getattr(b.compiler_witness, name, None) != getattr(y, name, None)
                    ]
                    reasons.append("b!=y " + ",".join(changed))
                if c.dynamo_graph_breaks_delta:
                    reasons.append(f"rank_breaks={c.dynamo_graph_breaks_delta}")
                if y:
                    if x and (
                        x.fx_fusion_pass_matches != y.fx_fusion_pass_matches
                        or x.region_nodes != y.region_nodes
                    ):
                        reasons.append(
                            "fusion or IR changed "
                            + first_difference(rank, x.region_nodes, y.region_nodes)
                        )
                    if (
                        y.marker_slots
                        or y.compiler_source not in ("fresh_compile", "verified_shadow")
                        or y.compilation_mode_before != y.compilation_mode_after
                        or (x and x.compilation_mode_after != y.compilation_mode_after)
                    ):
                        reasons.append("clean compiler identity or marker drift")
                    if not y.production_compatible:
                        reasons.append("production_compatible=False")
                    if not valid_aot(y):
                        reasons.append(f"aot={y.aot_artifacts_loaded_delta}")
                    if y.dynamo_graph_breaks_delta:
                        reasons.append(f"breaks={y.dynamo_graph_breaks_delta}")
                    if y.compile_cache_hit:
                        reasons.append("compile_cache_hit=True")
                    if y.compiler_source == "fresh_compile" and y.backend_compilations_delta < 1:
                        reasons.append(f"compilations={y.backend_compilations_delta}")
                    if x and (
                        not y.compiler_artifact_digest_after
                        or y.compiler_artifact_digest_after != x.compiler_artifact_digest_after
                    ):
                        reasons.append(
                            f"digest_after x={x.compiler_artifact_digest_after} "
                            f"y={y.compiler_artifact_digest_after} "
                            f"compilations(x,y)=({x.backend_compilations_delta},{y.backend_compilations_delta})"
                        )
                if reasons:
                    raise CompiledOpBypassError(
                        f"clean IR mismatch: rank={rank} " + "; ".join(reasons), report=active
                    )
            elif not all(
                c.capture_hits.get(s, 0) > 0
                for s in (*plan.executable_targets, *plan.affected_slots)
                if s not in HOST_SLOTS
            ):
                raise WitnessRejectedError("clean capture bypass")
        return replace(
            active,
            ok=True,
            verdict=verified.verdict,
            dispatch_verified=True,
            semantic_effect_verified=True,
            candidate_accuracy_passed=True,
            clean_graph_verified=True,
            plan_b_ir_equivalent=True if plan.requires_compiler_invalidation else None,
        )
