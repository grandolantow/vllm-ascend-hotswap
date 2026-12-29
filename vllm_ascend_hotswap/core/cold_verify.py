"""Resident measurements cannot promote. Cold controls use the existing experiment gates."""

import math
from statistics import mean, stdev
from hashlib import sha256
import json
import random
from statistics import median


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _number(row, key, *, positive=True):
    value = row[key]
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid metric {key}")
    return value


def load_metrics(value):
    """Reject absent or duplicate cases. Do not infer quality from throughput."""
    if not value.get("model") or not value.get("device"):
        raise ValueError("missing model or device")
    if value["passed"] is not True or _number(value, "accuracy") != 1:
        raise ValueError("run failed quality check")
    result = {}
    for row in value["results"]:
        if row["passed"] is not True or _number(row, "accuracy") != 1:
            raise ValueError("case failed quality check")
        key = (row["case"], row["length"], row["batch_size"])
        if key in result:
            raise ValueError(f"duplicate case {key}")
        if not isinstance(key[0], str) or not key[0]:
            raise ValueError("missing workload name")
        for k in ("length", "batch_size", "tokens"):
            if type(row[k]) is not int or row[k] < 1:
                raise ValueError(f"invalid count {k}")
        for k in ("tpot_ms", "p95_ms"):
            _number(row, k)
        if not 0 <= _number(row, "prefix_hit_rate", positive=False) <= 1:
            raise ValueError("invalid prefix_hit_rate")
        if not isinstance(row["output_digest"], str) or not row["output_digest"]:
            raise ValueError("missing committed output digest")
        result[key] = row
    if not result:
        raise ValueError("no measurements")
    return result


def _identity(report, rows):
    # Input fingerprint, precision and topology may be supplied by the runner.
    fields = (
        "model",
        "device",
        "dtype",
        "topology",
        "seed",
        "torch_version",
        "decode_tokens",
        "decode_block",
        "warmup",
        "reps",
    )
    ranks = (
        "tokens",
        "output_digest",
        "prefix_hit_rate",
        "input_digest",
        "timing_scope",
        "input_lengths",
        "prefix_hits",
        "checked_tokens",
    )
    return _digest(
        [
            [report.get(k) for k in fields],
            [[key, [r.get(k) for k in ranks]] for key, r in sorted(rows.items())],
        ]
    )


def _interval(base, trial):
    rng = random.Random(41)
    n = len(base)
    changes = []
    for _ in range(2000):
        ix = rng.choices(range(n), k=n)
        changes.append(1 - sum(trial[i] for i in ix) / sum(base[i] for i in ix))
    changes.sort()
    return [changes[50], changes[1949]]


def evaluate(pairs, gates):
    """Each record is (baseline_report, candidate_report). Lower TPOT wins."""
    if len(pairs) < 3:
        raise ValueError("at least three independent pairs are required")
    metrics = []
    reference = None
    for pair in pairs:
        ab = []
        for report in pair:
            rows = load_metrics(report)
            current = _identity(report, rows)
            reference = reference or current
            if current != reference:
                raise ValueError("model, device, outputs, tokens, cache hit or workload changed")
            ab.append(rows)
        metrics.append(ab)
    if gates.get("required"):
        required = {tuple(v) for v in gates["required"]}
        if set(metrics[0][0]) != required:
            raise ValueError("workload differs from required case matrix")
    gain = float(gates.get("min_gain", 0))
    tail = float(gates.get("max_p95_growth", 0.05))
    floor = float(gates.get("min_prefix_hit", 0))
    cap = float(gates.get("max_p95_ms", math.inf))
    tpot_slo = float(gates.get("max_tpot_ms", math.inf))
    if not (
        0 <= gain <= 1
        and 0 <= floor <= 1
        and math.isfinite(tail)
        and tail >= 0
        and cap > 0
        and tpot_slo > 0
    ):
        raise ValueError("invalid gates")
    cases = []
    for key in sorted(metrics[0][0]):
        base = [a[key]["tpot_ms"] for a, b in metrics]
        trial = [b[key]["tpot_ms"] for a, b in metrics]
        tail_a = median(a[key]["p95_ms"] for a, b in metrics)
        tails = [b[key]["p95_ms"] for a, b in metrics]
        change = 1 - sum(trial) / sum(base)
        interval = _interval(base, trial)
        tests = {
            "min_gain": interval[0] > gain,
            "max_p95_growth": median(tails) <= tail_a * (1 + tail),
            "max_p95_ms": max(tails) <= cap,
            "max_tpot_ms": max(trial) <= tpot_slo,
            "min_prefix_hit": metrics[0][0][key]["prefix_hit_rate"] >= floor,
        }
        cases.append(
            {
                "case": list(key),
                "gain": change,
                "paired_ci95": interval,
                "baseline_ms": sum(base) / len(base),
                "candidate_ms": sum(trial) / len(trial),
                "p95_growth": median(tails) / tail_a - 1,
                "rejections": [k for k, ok in tests.items() if not ok],
                "passed": all(tests.values()),
            }
        )
    return {
        "accepted": all(c["passed"] for c in cases),
        "cases": cases,
        "identity": reference,
        "worst_case_gain": min(c["gain"] for c in cases),
    }


def evaluate_replays(pairs, gates):
    """Screen alternating A/B replays of an already loaded model.

    A repeat is the experimental unit. Its interval estimates variation in
    the current process only. Never promote a candidate or mutate the cold
    start experiment history using this measurement.
    """
    pairs = list(pairs)
    for i, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("expected two reports per resident trial")
        for j, report in enumerate(pair):
            if report.get("rep") != i or report.get("order") != (i + j) % 2:
                raise ValueError("expected consecutive alternating replay pairs")
            for row in report["results"]:
                if (
                    not row.get("input_digest")
                    or not row.get("timing_scope")
                    or row.get("checked_tokens", 0) < row["tokens"]
                ):
                    raise ValueError("missing replay evidence")
    result = evaluate(pairs, gates)
    result["screen_passed"] = result.pop("accepted")
    return dict(result, scope="resident", pairs=len(pairs))


def screen(pairs, gates=None):
    return evaluate_replays(pairs, gates or {})


def controls(a, a_prime, b, a_restore, b_prime):
    rows = [load_metrics(r) for r in (a, a_prime, b, a_restore, b_prime)]
    identities = [_identity(r, m) for r, m in zip((a, a_prime, b, a_restore, b_prime), rows)]
    if len(set(identities)) != 1:
        raise ValueError("control output or workload drift")
    cases = []
    for key in rows[0]:
        base, null, hot, restored, cold = [r[key]["tpot_ms"] for r in rows]
        cases.append(
            dict(
                case=key,
                null_tax=null / base - 1,
                baseline_polluted=abs(restored / base - 1) > 0.02 + 1e-12,
                cold_parity=abs(hot / cold - 1) <= 0.02 + 1e-12,
            )
        )
    return dict(
        identity=identities[0],
        cases=cases,
        baseline_polluted=any(c["baseline_polluted"] for c in cases),
        cold_parity=all(c["cold_parity"] for c in cases),
    )


def _critical(df):
    """Invert the central t probability after t = sqrt(df) tan(theta)."""

    def area(angle):
        a, b = angle, math.sin(angle)
        c = math.cos(angle)
        for power in range(2, df):
            a, b = b, ((power - 1) * a + math.sin(angle) * c ** (power - 1)) / power
        return b if df > 1 else angle

    lo, hi = 0.0, math.pi / 2
    target = 0.95 * area(hi)
    for _ in range(55):
        mid = (lo + hi) / 2
        if area(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan(hi)


def cold_verify(pairs, control, gates=None):
    pairs = list(pairs)
    if any(
        r.get("rep") != i or r.get("order") != (i + j) % 2
        for i, p in enumerate(pairs)
        for j, r in enumerate(p)
    ):
        raise ValueError("alternating cold AB/BA pairs required")
    result = evaluate(pairs, {"max_p95_growth": 0.10, **(gates or {})})
    rows = [(load_metrics(a), load_metrics(b)) for a, b in pairs]
    critical = _critical(len(pairs) - 1)
    for case in result["cases"]:
        key = tuple(case["case"])
        samples = [(a[key], b[key]) for a, b in rows]
        logs = [math.log(b["tpot_ms"] / a["tpot_ms"]) for a, b in samples]
        radius = critical * stdev(logs) / math.sqrt(len(logs))
        case["ratio_ci95"] = [math.exp(mean(logs) + s * radius) for s in (-1, 1)]
        case["pareto"] = all(
            b["tput"] >= 0.98 * a["tput"] > 0
            and b["tpot_ms"] <= 1.05 * a["tpot_ms"]
            and b["p95_ms"] <= 1.10 * a["p95_ms"]
            for a, b in samples
        )
        result["accepted"] &= case["pareto"] and case["ratio_ci95"][1] < 1
    result["accepted"] &= (
        control["identity"] == result["identity"]
        and control["cold_parity"]
        and not control["baseline_polluted"]
    )
    return result


def check_zero_tax(baseline, repeat, phases, *, w8a8=False):
    """Check one workload against an independent A/A repeat, never extrapolate missing phases."""
    if set(phases) != {"unattached", "committed", "rolled_back"}:
        raise ValueError("all three steady states required")
    reference = _number(baseline, "tpot_ms")
    tokens = tuple(baseline["token_ids"])
    if len(tokens) != 256 or not baseline.get("workload_digest"):
        raise ValueError("need a fixed workload and 256 greedy token IDs")
    noise = abs(_number(repeat, "tpot_ms") - reference) / reference
    limit = max(0.01, noise)
    failures = []
    for label, row in {"repeat": repeat, **phases}.items():
        if not baseline.get("trace_digest") or not row.get("trace_digest"):
            raise ValueError("missing kernel trace")
        if row["workload_digest"] != baseline["workload_digest"]:
            raise ValueError("workload mismatch")
        for sample in (baseline, row):
            if (
                type(sample["kernels"]) is not int
                or sample["kernels"] <= 0
                or any(type(t) is not int or t < 0 for t in sample["token_ids"])
            ):
                raise ValueError("invalid trace count or token ID")
        if (
            tuple(row["token_ids"]) != tokens
            or row["kernels"] != baseline["kernels"]
            or abs(_number(row, "tpot_ms") - reference) / reference > limit
            or (
                w8a8
                and (
                    _number(row, "qt01_kl", positive=False) != 0
                    or type(row["qt01_mismatches"]) is not int
                    or row["qt01_mismatches"] != 0
                )
            )
        ):
            failures.append(label)
    return dict(accepted=not failures, failed_phases=failures, aa_noise=noise, tpot_limit=limit)
