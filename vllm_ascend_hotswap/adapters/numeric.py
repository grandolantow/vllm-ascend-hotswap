"""Keep raw ranked positions separate from logits and from client latency."""

import math
from dataclasses import replace
from inspect import getattr_static
from ..core.cold_verify import greedy_matches, top20_metrics
from ..core.types import ConsistencyError


def ranked(outputs):
    result = []
    for output in outputs:
        positions = []
        for row in output.logprobs:
            entries = list(row.items()) if hasattr(row, "items") else []
            ranks = [getattr(v, "rank", None) for _, v in entries]
            if (
                len(entries) not in (20, 21)
                or any(type(r) is not int or r < 1 for r in ranks)
                or any(type(token) is not int or token < 0 for token, _ in entries)
                or len({token for token, _ in entries}) != len(entries)
                or any(
                    type(getattr(v, "logprob", None)) not in (float, int)
                    or v.logprob > 0
                    or (type(v.logprob) is float and not math.isfinite(v.logprob))
                    for _, v in entries
                )
            ):
                raise ConsistencyError(f"missing or duplicate Top-20 ranks: {ranks}")
            # vLLM inserts the sampled token first, even when outside topk.
            items = sorted(entries[-20:], key=lambda pair: pair[1].rank)
            if [v.rank for _, v in items] != list(range(1, 21)):
                raise ConsistencyError(f"missing or duplicate Top-20 ranks: {ranks}")
            if any(left.logprob < right.logprob for (_, left), (_, right) in zip(items, items[1:])):
                raise ConsistencyError("Top-20 support or order mismatch")
            if len(entries) == 21:
                sampled = entries[0]
                if sampled[1].rank == 1 and sampled[1].logprob == items[0][1].logprob:
                    items = [sampled, *items[:19]]
                elif sampled[1].rank <= 20:
                    raise ConsistencyError(f"missing or duplicate Top-20 ranks: {ranks}")
            positions.append(tuple((token, v.logprob) for token, v in items))
        result.append(tuple(positions))
    return tuple(result)


def numeric(probe, request, outputs, strict=False):
    if "expected_top20" not in request:
        return probe
    actual = ranked(outputs)
    if not greedy_matches(probe.token_ids, actual):
        raise ConsistencyError("incomplete numeric probe")
    try:
        metrics = top20_metrics(request["expected_top20"], actual, strict=strict)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConsistencyError(str(exc)) from exc
    return replace(probe, top20=actual, expected_top20=tuple(request["expected_top20"]), **metrics)


def with_steps(probes, ranks):
    if not probes or not any(r.step_ms for r in ranks):
        return probes
    if any(
        type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for r in ranks for t in r.step_ms
    ):
        raise ConsistencyError("invalid device event")
    if len({len(r.step_ms) for r in ranks}) != 1:
        raise ConsistencyError("unaligned rank event windows")
    times = tuple(map(max, zip(*(r.step_ms for r in ranks), strict=True)))
    # The transaction owns one contiguous window, not a per-request TPOT.
    return (
        replace(probes[0], step_ms=times, step_count=len(times), timing_source="device_event"),
        *probes[1:],
    )


def speculation(engine, requests):
    """Read independent engine counters only for speculative workloads."""
    config = getattr(engine, "vllm_config", None)
    if not getattr(config, "speculative_config", None) and not any(
        p.get("speculative") for p in requests
    ):
        return None
    read = getattr(engine, "get_metrics", None)
    if not callable(read) and (
        type(engine).__module__.startswith("vllm.")
        or getattr_static(engine, "engine_core", None) is not None
    ):
        # AsyncLLM publishes to the serving process's Prometheus registry.
        try:
            from vllm.v1.metrics.reader import get_metrics_snapshot as read
        except ImportError as exc:
            raise ConsistencyError("missing speculation telemetry") from exc
    if not callable(read):
        raise ConsistencyError("missing speculation telemetry")
    metrics = read()
    if metrics is None:
        raise ConsistencyError("missing speculation telemetry")
    return metrics


def spec_totals(metrics):
    if metrics is None:
        return None
    names = ("vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
    values = {}
    for item in metrics:
        name = item.name.removesuffix("_total")
        if name in names:
            if (
                type(item.value) not in (int, float)
                or item.value < 0
                or not float(item.value).is_integer()
            ):
                raise ConsistencyError("invalid speculation counters")
            values[name] = values.get(name, 0) + int(item.value)
    if set(values) != set(names):
        raise ConsistencyError("incomplete speculation counters")
    return tuple(values[k] for k in names)


def with_spec(probes, before, after):
    if before is None and after is None:
        return probes
    if not probes or before is None or after is None:
        raise ConsistencyError("missing speculation window")
    proposed, accepted = (b - a for a, b in zip(before, after, strict=True))
    if not proposed or not 0 <= accepted <= proposed:
        raise ConsistencyError("invalid speculation window")
    return (
        replace(
            probes[0],
            spec_proposed_tokens=proposed,
            spec_accepted_tokens=accepted,
            spec_accept_rate=accepted / proposed,
        ),
        *probes[1:],
    )


def excluded_window(probe):
    target = probe.get("excluded_descriptor")
    group = probe.get("excluded_probe", (target,))
    # A staggered numeric batch can visit an excluded shape without being
    # the exact-size negative proof required by the witness gate.
    if target is None and "expected_top20" not in probe:
        raise ConsistencyError("missing excluded descriptor")
    if not isinstance(group, (list, tuple, set, frozenset)) or not group or (
        target is not None and target not in group
    ):
        raise ConsistencyError("excluded probe group missing target")
    return tuple(group)
