"""Consumer-side policy. All engine workspace operations are supplied by the isolated run."""

import math
from uuid import uuid4
from pathlib import Path
from ..core.types import RecoveryRequired, PatchIntent, StateCompatibility


def patch(parent, *, modules=(), slots=None, launch_updates=None, native_artifacts=()):
    return PatchIntent(
        parent,
        modules=tuple(modules),
        slots=slots or {},
        launch_updates=launch_updates or {},
        native_artifacts=tuple(native_artifacts),
        state_compatibility=StateCompatibility.IDENTICAL,
    )


def launch(client, python_bin, flags, env, run_dir, token, *, backend="vllm", custom=False, enabled=True):
    if backend != "vllm" or custom or not enabled:
        return None  # caller retains the original launch path
    return client.launch_command(python_bin, flags), client.launch_env(env, run_dir, token)


class Rejected(RuntimeError):
    pass


def require(ok, stage):
    if ok is not True:
        raise Rejected(stage)


def latency(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "invalid timing")
    return value


def evaluate(client, run, intent, *, probes, restore_probes, ttl_s=600):
    """Run callbacks retain the consumer's golden, error-rate, SLO and benchmark policies."""
    root = Path(run.run_dir).resolve()
    engine = Path(run.engine_dir).resolve()
    if (
        root not in engine.parents
        or not engine.is_dir()
        or Path(__file__).resolve().is_relative_to(engine)
    ):
        raise ValueError("isolated engine workspace required")
    client.diagnostic("ping")
    client.inspect()
    tx = None
    try:
        run.prepare(intent)
        require(run.unit_tests(), "unit tests")
        request_id = uuid4().hex
        try:
            receipt = client.stage_trial(
                intent, probes=probes, restore_probes=restore_probes, ttl_s=ttl_s, tx_id=request_id
            )
        except BaseException:
            try:
                status = client.status(request_id)
            except Exception as exc:
                raise RecoveryRequired("stage reconciliation unavailable") from exc
            if status["recovery_required"]:
                raise RecoveryRequired("stage outcome unresolved")
            if status["trial_open"] and status["record"].get("state") == "VERIFIED_TRIAL":
                tx = request_id
            raise
        tx = receipt["tx_id"]
        require(run.golden_accuracy(), "Golden Accuracy")
        run.untimed_jit_warmup()
        client.observe_start(tx)
        try:
            fast = run.fast_probe()
        finally:
            evidence = client.observe_stop(tx)
        require(fast is not False and fast is not None, "FastProbe")
        require(run.dead_code_slo(fast, evidence), "Dead-code / SLO")
        if run.matched_wave_applicable():
            require(latency(run.matched_wave()) <= latency(run.best_wave_ms) * 1.012, "MatchedWave")
        cand = latency(run.full_benchmark())
        gains = (run.requested_min_gain_pct, run.baseline_gain_floor(run.run_dir))
        require(all(math.isfinite(v) and v >= 0 for v in gains), "invalid gain")
        threshold = latency(run.current_best_ms) / (1 + max(gains) / 100)
        require(cand <= threshold, "Full Benchmark")
        ref = run.external_acceptance(cand, evidence)
        require(isinstance(ref, str) and bool(ref.strip()), "External Acceptance")
        require(run.commit_sources(engine), "git commit")
    except BaseException as exc:
        if isinstance(exc, RecoveryRequired):
            raise
        if tx:
            client.abort_trial(tx)
        run.restore_sources()
        require(run.confirm_parent(intent.base_version), "accepted state drift")
        raise
    try:
        result = client.commit_trial(tx, evidence_ref=ref)
    except BaseException as exc:
        try:
            status = client.status(tx)
            record = status["record"]
        except Exception as unavailable:
            raise RecoveryRequired("commit acknowledgement and status unavailable") from unavailable
        saved = record.get("receipt") or {}
        expired = saved.get("reason") == "TTL_EXPIRED"
        if (
            status["recovery_required"]
            or status["pending"]
            or record.get("decision") != ("abort" if expired else "commit")
            or record.get("evidence_ref") != (None if expired else ref)
            or record.get("state") != ("RESTORED" if expired else "COMMITTED")
            or status["committed_version"] != saved.get("committed_version")
            or status["serving_version"] != status["committed_version"]
        ):
            raise RecoveryRequired("reconcile durable commit before any rollback") from exc
        result = client.validate_decision(saved, tx, True, ref)
    if result.get("reason") == "TTL_EXPIRED":
        run.restore_sources()
        require(run.confirm_parent(intent.base_version), "accepted state drift")
        raise Rejected("TTL_EXPIRED")
    require(result["committed_version"] == receipt["serving_version"], "commit mismatch")
    require(run.independent_cold_verify(), "cold verification")
    run.accept_metrics(cand, ref)
    return result
