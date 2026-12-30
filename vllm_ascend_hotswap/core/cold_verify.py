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
    if len(pairs) < 6 or any(len(p) != 2 for p in pairs):
        raise ValueError("six independent cold pairs required")
    processes = [r.get("process_key") for pair in pairs for r in pair]
    if not all(processes) or len(set(processes)) != len(processes):
        raise ValueError("missing or repeated cold process")
    result = evaluate(pairs, {"max_p95_growth": 0.10, **(gates or {})})
    rows = [(load_metrics(a), load_metrics(b)) for a, b in pairs]
    critical = _critical(len(pairs) - 1)
    for case in result["cases"]:
        key = tuple(case["case"])
        samples = [(a[key], b[key]) for a, b in rows]
        logs = [math.log(b["tpot_ms"] / a["tpot_ms"]) for a, b in samples]
        radius = critical * stdev(logs) / math.sqrt(len(logs))
        case["ratio_ci95"] = [math.exp(mean(logs) + s * radius) for s in (-1, 1)]
        steps = [step_pair(a, b) for a, b in samples]
        spread = critical * stdev(steps) / math.sqrt(len(steps))
        case["step_ratio_ci95"] = [math.exp(mean(steps) + s * spread) for s in (-1, 1)]
        case["pareto"] = all(
            b["tput"] >= 0.98 * a["tput"] > 0
            and b["tpot_ms"] <= 1.05 * a["tpot_ms"]
            and b["p95_ms"] <= 1.10 * a["p95_ms"]
            for a, b in samples
        )
        for name, ok in (
            ("pareto", case["pareto"]),
            ("tpot_ci", case["ratio_ci95"][1] < 1),
            ("device_step_ci", case["step_ratio_ci95"][1] <= 1),
        ):
            if not ok:
                case["rejections"].append(name)
        case["passed"] = not case["rejections"]
        result["accepted"] &= case["passed"]
    result["accepted"] &= (
        control["identity"] == result["identity"]
        and control["cold_parity"]
        and not control["baseline_polluted"]
    )
    return result


def check_zero_tax(baseline, repeat, phases, *, w8a8=False, plan="plan_b"):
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
            or not tax_ok(
                row["kernels"] - baseline["kernels"],
                _number(row, "tpot_ms") / reference,
                noise,
                plan if label == "committed" else "lazy",
            )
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


def greedy_matches(tokens, top20):
    try:
        return all(
            any(t == token and lp == max(value for _, value in row) for t, lp in row)
            for seq, rows in zip(tokens, top20, strict=True)
            for token, row in zip(seq, rows, strict=True)
        )
    except (IndexError, TypeError, KeyError, ValueError):
        return False


def top20_metrics(reference, actual, *, strict=False, minimum=16):
    """Ordered (token id, logprob) pairs preserve duplicate IDs across the wire."""
    if len(reference) != len(actual) or len(actual) < minimum:
        raise ValueError("missing prompt coverage")
    errors, kls = [], []
    for left, right in zip(reference, actual, strict=True):
        if len(left) != len(right) or len(left) < minimum:
            raise ValueError("missing decode positions")
        for a, b in zip(left, right, strict=True):
            for row in (a, b):
                if (
                    len(row) != 20
                    or len({k for k, _ in row}) != 20
                    or any(
                        type(k) is not int
                        or k < 0
                        or type(v) not in (float, int)
                        or not math.isfinite(v)
                        or v > 0
                        for k, v in row
                    )
                    or not any(v < 0 for _, v in row)
                ):
                    raise ValueError("invalid Top-20")
            mismatch = "Top-20 support or order mismatch"
            if a[0][0] != b[0][0] or any(
                row[i][1] < row[i + 1][1] for row in (a, b) for i in range(19)
            ):
                raise ValueError(mismatch)
            # Parallel topk may permute exact ties, including across the cutoff.
            a, b = (sorted(row, key=lambda kv: (-kv[1], kv[0])) for row in (a, b))
            if [k for k, _ in a] != [k for k, _ in b]:
                cutoff = a[-1][1]
                strict_a = [k for k, v in a if v > cutoff]
                strict_b = [k for k, v in b if v > cutoff]
                if (
                    strict
                    or b[-1][1] != cutoff
                    or not strict_a
                    or strict_a != strict_b
                    or a[-2][1] != cutoff
                    or b[-2][1] != cutoff
                ):
                    raise ValueError(mismatch)
            x, y = [[v for _, v in row] for row in (a, b)]
            errors.extend(abs(p - q) for p, q in zip(x, y))

            def normalize(values):
                peak = max(values)
                z = math.log(math.fsum(math.exp(v - peak) for v in values))
                return [v - peak - z for v in values]

            kl = math.fsum(math.exp(p) * (p - q) for p, q in zip(normalize(x), normalize(y)))
            if not math.isfinite(kl):
                raise ValueError("nonfinite KL")
            kls.append(max(0.0, kl))
    p99 = sorted(errors)[math.ceil(0.99 * len(errors)) - 1]
    avg = mean(kls)
    if (strict and max(errors) != 0) or avg > 1e-4 or p99 > 0.02:
        raise ValueError(f"Top-20 drift KL={avg} p99={p99}")
    return dict(mean_kl=avg, p99_abs_logprob_diff=p99, topk_mismatch=0)


def step_metrics(row):
    values = row["step_ms"]
    if (
        row["timing_source"] != "device_event"
        or not values
        or type(row["step_count"]) is not int
        or row["step_count"] != len(values)
        or any(type(x) not in (int, float) or x <= 0 or not math.isfinite(x) for x in values)
    ):
        raise ValueError("missing device events")
    proposed, accepted = row.get("spec_proposed_tokens"), row.get("spec_accepted_tokens")
    rate = row.get("spec_accept_rate")
    if any(x is not None for x in (proposed, accepted, rate)):
        if (
            type(proposed) is not int
            or type(accepted) is not int
            or not 0 <= accepted <= proposed
            or not proposed
            or type(rate) not in (int, float)
            or not math.isclose(rate, accepted / proposed, abs_tol=1e-12)
        ):
            raise ValueError("invalid acceptance counters")
    return mean(values), rate


def step_pair(a, b):
    x, p = step_metrics(a)
    y, q = step_metrics(b)
    if (p is None) != (q is None) or p is not None and abs(p - q) > 0.02 + 1e-12:
        raise ValueError("incomparable speculation")
    if (
        a["token_ids"] != b["token_ids"]
        or len(a["token_ids"]) < 16
        or any(len(row) < 16 or any(type(t) is not int or t < 0 for t in row) for row in a["token_ids"])
    ):
        raise ValueError("greedy drift or missing samples")
    for row in (a, b):
        if (
            type(row["nonfinite_count"]) is not int
            or row["nonfinite_count"] != 0
            or (
                row.get("spec_accept_rate") is None
                and row["step_count"] < max(map(len, row["token_ids"])) - 1
            )
            or not greedy_matches(row["token_ids"], row["top20"])
            or any(len(t) != len(v) for t, v in zip(row["token_ids"], row["top20"]))
        ):
            raise ValueError("invalid numeric coverage")
        if (
            "max_abs_logit_diff" in row
            and not 0 <= _number(row, "max_abs_logit_diff", positive=False) <= 1e-3
        ):
            raise ValueError("logit drift")
    top20_metrics(a["top20"], b["top20"])
    return math.log(y / x)


def tax_ok(dk, ratio, noise, phase="lazy"):
    if phase not in {"native", "lazy", "plan_a", "plan_b", "rollback", "ascendc"}:
        raise ValueError("unknown steady state")
    return (
        type(dk) in (float, int)
        and dk in ((0, 1) if phase == "plan_a" else (0,))
        and 0 <= noise <= 0.03 + 1e-12
        and abs(ratio - 1) <= max(0.01, noise) + 1e-12
    )
