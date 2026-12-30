"""Single-rank Wave 0 cases. Each cold engine lives in its own interpreter."""

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from urllib.error import HTTPError
from contextlib import contextmanager
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import re
import secrets
import struct
from statistics import linear_regression
import subprocess
import sys
import time
from types import CellType

from vllm_ascend_hotswap import (
    ConsistencyError,
    HotSwapTransactionController,
    ModulePatch,
    NativeArtifactRef,
    Verdict,
)
from vllm_ascend_hotswap.adapters.compiler import validate_w8a8_fusions
from vllm_ascend_hotswap.adapters.vllm_ascend import VllmAscendHotSwapAdapter
from vllm_ascend_hotswap.core.types import digest, to_wire
from . import live, metrics, online, probes, suites
from .common import ROOT, SUITE, atomic, require
from .live import intent, read

MODULE = "tools.v2_950dt_verify.generalized_cases"


def reduced_config(config, ds=False):
    """Keep the checkpoint prefix. Never relabel dense weights as experts."""
    cfg = json.loads(json.dumps(config))
    text = cfg.get("text_config") or cfg
    depth = text["num_hidden_layers"]
    layers = 3 if ds else 2
    if ds:

        def retained(index):
            require(type(index) is int and index >= 0, "invalid DeepSeek layer ID")
            return index < layers

        ids = text.get("engram_layer_ids", [])
        require(all(type(i) is int and 0 <= i < depth for i in ids), "invalid engram layer ID")
        if ids and min(ids) == layers and depth >= layers + 1:
            layers += 1
        for key in ("kv_source_layer_ids", "index_source_layer_ids", "dspark_target_layer_ids"):
            if key in text:
                text[key] = [i for i in text[key] if retained(i)]
        if "candidate_source_layer_id" in text and not retained(text["candidate_source_layer_id"]):
            ratios = text.get("compress_ratios", [])
            # Only an unfolded KV source can supply the candidate index. An
            # out-of-prefix sentinel disables filtering on every retained layer.
            text["candidate_source_layer_id"] = max(
                (i for i in text.get("kv_source_layer_ids", []) if i < len(ratios) and ratios[i] == 1),
                default=layers,
            )
        if "engram_layer_ids" in text or "engram_num_embeddings" in text:
            sizes = text.get("engram_num_embeddings", [])
            require(len(ids) == len(sizes), "unpaired engram layer metadata")
            pairs = [(i, n) for i, n in zip(ids, sizes, strict=True) if retained(i)]
            text["engram_layer_ids"] = [i for i, _ in pairs]
            text["engram_num_embeddings"] = [n for _, n in pairs]
        text["num_nextn_predict_layers"] = 0
        dense = text.get("first_k_dense_replace", 0)
        require(type(dense) is int and 0 <= dense < layers, "no MoE in retained checkpoint layers")
        require(
            text.get("n_routed_experts", text.get("num_local_experts", 0)) > 0, "missing routed experts"
        )
        require(text.get("moe_layer_freq", 1) == 1, "unsupported sparse MoE schedule")
    else:
        kinds = text.get("layer_types", [])
        if "full_attention" in kinds:
            layers = max(layers, kinds.index("full_attention") + 1)
        elif text.get("full_attention_interval"):
            layers = max(layers, text["full_attention_interval"])
    require(2 <= layers <= 4 and depth >= layers, "no supported attention prefix")
    for key in ("layer_types", "compress_ratios", "compression_ratios"):
        if isinstance(text.get(key), list):
            require(len(text[key]) >= layers, "short " + key)
            text[key] = text[key][:layers]
    if ds and any(r > 0 for r in text.get("compress_ratios", [])):
        require(text.get("kv_source_layer_ids"), "compressed layers require a retained KV source")
    if "max_window_layers" in text:
        text["max_window_layers"] = min(text["max_window_layers"], layers)
    if "mtp_num_hidden_layers" in text:
        text["mtp_num_hidden_layers"] = 0
    text["num_hidden_layers"] = layers
    return cfg, layers


_LAYER = re.compile(r"^(?:(?:model|language_model)\.)*layers\.(\d+)\.")


def _keep(name, layers, drop_mtp):
    if drop_mtp and name.startswith(("mtp.", "model.mtp.")):
        return False
    layer = _LAYER.match(name)
    return layer is None or int(layer[1]) < layers


def _filter_shard(source, dest, layers, drop_mtp, indexed=None):
    """Return retained names and payload size. Only mixed or unindexed files need copying."""
    with source.open("rb") as src:
        (size,) = struct.unpack("<Q", src.read(8))
        require(0 < size <= 100_000_000, f"invalid safetensors header: {source}")
        header = json.loads(src.read(size))
        start = 8 + size
        output = {}
        if "__metadata__" in header:
            output["__metadata__"] = header.pop("__metadata__")
        if indexed is not None:
            require(header.keys() == indexed, f"weight map mismatch: {source}")
        ranges = []
        end = total = 0
        kept = []
        for name, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
            a, b = spec["data_offsets"]
            require(
                type(a) is int and type(b) is int and a == end and a <= b,
                f"invalid safetensors offsets: {name}",
            )
            end = b
            if _keep(name, layers, drop_mtp):
                kept.append(name)
                output[name] = dict(spec, data_offsets=[total, total + b - a])
                total += b - a
                if ranges and ranges[-1][1] == a:
                    ranges[-1] = (ranges[-1][0], b)
                else:
                    ranges.append((a, b))
        require(start + end == os.fstat(src.fileno()).st_size, f"invalid shard length: {source}")
        if not kept:
            return [], 0
        if indexed is not None and len(kept) == len(header):
            dest.symlink_to(source)
            return kept, total
        raw = json.dumps(output, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with dest.open("xb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            for a, b in ranges:
                src.seek(start + a)
                remaining = b - a
                while remaining:
                    chunk = src.read(min(remaining, 8 << 20))
                    require(chunk, f"truncated shard: {source}")
                    out.write(chunk)
                    remaining -= len(chunk)
        return kept, total


def _weights(src, target, layers, drop_mtp):
    indices = sorted(src.glob("*.safetensors.index.json"))
    require(len(indices) <= 1, "multiple safetensors index files")
    if not indices:
        files = sorted(src.glob("*.safetensors"))
        require(len(files) == 1, "expected single safetensors file without index")
        kept, _ = _filter_shard(files[0], target / files[0].name, layers, drop_mtp)
        require(kept, "no retained model tensors")
        return
    index_path = indices[0]
    index = json.loads(index_path.read_text())
    shards = {}
    for tensor, name in index["weight_map"].items():
        require(Path(name).name == name and name.endswith(".safetensors"), "invalid shard path")
        shards.setdefault(name, set()).add(tensor)
    weights = {}
    total = 0
    for name, tensors in shards.items():
        if not any(_keep(t, layers, drop_mtp) for t in tensors):
            continue
        kept, size = _filter_shard(src / name, target / name, layers, drop_mtp, tensors)
        weights.update(dict.fromkeys(kept, name))
        total += size
    require(weights, "no retained model tensors")
    index["weight_map"] = weights
    index.setdefault("metadata", {})["total_size"] = total
    atomic(target / index_path.name, index)


def checkpoint(path, card):
    # A local config overlay also reaches independently spawned FakeTensor
    # factories, which reconstruct EngineArgs from model_ref.
    src = Path(path).resolve()
    cfg, n = reduced_config(json.loads((src / "config.json").read_text()), card == 7)
    target = Path.cwd() / "cache" / "model" / src.name
    target.mkdir(parents=True)
    text = cfg.get("text_config") or cfg
    mtp_layers = text.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers"))
    _weights(src, target, n, mtp_layers == 0)
    for f in src.iterdir():
        if f.name != "config.json" and not f.name.endswith((".safetensors", ".safetensors.index.json")):
            (target / f.name).symlink_to(f)
    atomic(target / "config.json", cfg)
    atomic("reduced.json", dict(source=str(src), layers=n, config=cfg))
    return str(target)


def overrides():
    meta = read("reduced")
    # Nested text configs have already been truncated in the overlay. Do
    # not replace a full nested config with a one-key mapping.
    return {} if meta["config"].get("text_config") else {"num_hidden_layers": meta["layers"]}


def multi(n):
    require(n in (2, 4, 8, 16), "invalid symbol count")
    base = suites.equivalent()
    chain = ""
    expr = "x"
    for i in range(n - 1):
        chain += f"def _wave{i}(x):\n    return {expr} * 1.0\n"
        expr = f"_wave{i}(x)"
    key = "torch_npu.npu_swiglu(x)"
    require(base.original_source.count(key) == 1, "ambiguous launcher")
    return replace(
        base, new_source=chain + base.original_source.replace(key, f"torch_npu.npu_swiglu({expr})")
    )


def grouped(base, descriptors, max_seqs=None):
    sizes = sorted({v[1] for v in descriptors.values()})
    require(len(sizes) > 1 and min(sizes) > 0, "cannot shrink descriptors")
    keys = [k for k, v in descriptors.items() if v[1] == sizes[-1]]
    ref = next(p for p in base if p["id"] == f"bs{sizes[-1]}")
    # Staggered batches can decay through an excluded size. Only exact
    # probes claim descriptor proof, and workers check each dispatch identity.
    rows = []
    for p in base:
        batch = p.get("request", {}).get("batch", 0)
        if (
            (p.get("speculative") or any(t != n for t, n in descriptors.values()))
            and "expected_top20" in p
            and batch > sizes[-1]
        ):
            p = dict(p, excluded_probe=keys)
        elif p is ref or min(batch, max_seqs or batch) == sizes[-1]:
            p = dict(p, excluded_descriptor=keys[0], excluded_probe=keys)
        rows.append(p)
    rows.extend(
        dict(ref, id=f"{k}-{i}", excluded_descriptor=k, excluded_probe=keys)
        for k in keys
        for i in range(3)
    )
    return sizes[:-1], rows


def moe_patch(model):
    for path, layer in model.named_modules():
        cls = type(layer)
        if (
            "moe" not in cls.__name__.lower()
            or "forward" not in vars(cls)
            or "mtp" in path.lower()
            or not cls.__module__.startswith(("vllm.", "vllm_ascend."))
        ):
            continue
        src = inspect.getsource(cls)
        method = next(
            n
            for n in ast.parse(src).body[0].body
            if isinstance(n, ast.FunctionDef) and n.name == "forward"
        )
        if len(method.args.args) < 2 or method.args.args[1].arg not in ("hidden_states", "x"):
            continue
        arg = method.args.args[1].arg
        lines = src.splitlines(True)
        first = method.body[0]
        lines.insert(first.lineno - 1, " " * first.col_offset + f"{arg} = ({arg} * 2.0) / 2.0\n")
        return to_wire(
            ModulePatch(cls.__module__, cls.__module__.replace(".", "/") + ".py", src, "".join(lines))
        )
    raise RuntimeError("no live patchable MoE.forward in reduced checkpoint")


def snapshot_drift(w):
    from copy import copy
    from vllm_ascend_hotswap.adapters.compiler_bank import CompilerSnapshotBank, executable

    bank = copy(w.bank)
    snap = bank.compiler_snapshot
    validator = CompilerSnapshotBank(w.banks)
    scale = 1

    def candidate():
        return scale + _wave_bias

    from types import FunctionType

    scope = {"_wave_bias": 1}
    fn = FunctionType(candidate.__code__, scope, closure=candidate.__closure__)
    rows = (*snap.attributes, {"candidate": fn})
    trial = replace(snap, attributes=rows, artifact_sha256=executable(rows))
    bank.compiler_snapshot = replace(trial, seal=trial.checksum())

    def validate():
        validator.validate(w, bank, snap.code_sha256)

    validate()
    errors = {}
    for key in ("closure", "global"):
        scale = 5 if key == "closure" else 1
        scope["_wave_bias"] = 5 if key == "global" else 1
        try:
            validate()
        except ConsistencyError as exc:
            require("snapshot mismatch" in str(exc), str(exc))
            errors[key] = str(exc)
    require(len(errors) == 2, "accepted snapshot drift")
    return errors


_wave_bias = 1


class WaveWorker(probes.Measured):
    def vahs_measure(self, op, value=None):
        if op == "cell":
            from vllm_ascend.ops.activation import AscendSiluAndMul

            if value:
                self.wave_cell = CellType(AscendSiluAndMul.forward_oot)
            else:
                del self.wave_cell
            return True
        if op == "moe":
            return moe_patch(self.model_runner.get_model())
        if op == "snapshot":
            return snapshot_drift(self._hybridrsi)
        if op == "fallback":
            self.force_eager = True
            return True
        if op == "shadow_negative":
            from vllm_ascend_hotswap.adapters.shadow_compiler import specification
            from vllm_ascend_hotswap.core.types import parse_intent

            w = self._hybridrsi
            spec = specification(w, parse_intent(value), w.fence.term, w.fence.epoch)
            jobs = w.jobs
            jobs.seal(spec)
            try:
                jobs.seal(dict(spec, identity=dict(spec["identity"], base_version="stale")))
            except ConsistencyError as exc:
                require("shadow CAS failed" in str(exc), str(exc))
            else:
                raise RuntimeError("stale version sealed")
            path = jobs.store.root / jobs.status()["bundles"][0] / "unit.aot"
            temp = path.with_suffix(".bad")
            temp.write_bytes(path.read_bytes() + b"corrupt")
            temp.chmod(0o444)
            temp.replace(path)
            return dict(stale_version_rejected=True, corrupt_bytes=path.stat().st_size)
        return probes.probe(self, op, value)

    def hybridrsi_control(self, op, *args, **kw):
        result = super().hybridrsi_control(op, *args, **kw)
        if op == "activate" and getattr(self, "force_eager", False):
            self.force_eager = False
            w = self._hybridrsi
            keys = [key for key, shape in w.plan.descriptors.items() if tuple(shape) == (1, 1)]
            require(
                keys and not set(keys).intersection(w.plan.excluded_descriptors), "missing active BS1"
            )
            self.eager_before = w.python_calls, {key: w.bucket_replays.get(key, 0) for key in keys}
            self.forced_dispatches = 0
            manager = w.bank.manager
            dispatch = manager.dispatch

            def eager(num_reqs, num_tokens, uniform_token_count, *a, **k):
                desc = dispatch(num_reqs, num_tokens, uniform_token_count, *a, **k)
                if num_tokens == num_reqs == uniform_token_count == 1:
                    self.forced_dispatches += 1
                    # Request the manager's own uncaptured dispatch result.
                    return dispatch(num_reqs, num_tokens, None, *a, **k)
                return desc

            w.verify_stack.patch(manager, "dispatch", eager)
        if op == "active" and hasattr(self, "eager_before"):
            before, replays = self.eager_before
            calls = result["decode_python_calls"] - before
            delta = sum(result["bucket_replays"].get(key, 0) - count for key, count in replays.items())
            del self.eager_before
            atomic(
                "eager-counts.json",
                dict(decode_python_calls=calls, bucket_replays=delta, forced=self.forced_dispatches),
            )
        return result


async def soak(s, count):
    rows = []
    for i in range(count):
        change = (
            intent(modules=(suites.equivalent(i),))
            if count == 10
            else intent(slots={"attention@1": live.MARKER}, target_buckets=(1, 2))
        )
        pair = await suites.pair(s, change)
        require(metrics.difference(s.logits("restored"), s.original) == 0, "rollback logits")
        pids = s.rpc("trim")
        ack = s.llm.llm_engine.engine_core.call_utility("orsi_reclaim_host_memory")
        require(ack["ok"], "reclaim failed")
        live.reclaim_memory()
        worker, parent = pids[0]
        core = ack.get("pid", worker if parent == os.getpid() else parent)
        require(core in (worker, parent) and core > 1, "unexpected EngineCore")
        procs = [metrics.proc(pid) for pid in dict.fromkeys((os.getpid(), core, worker))]
        row = dict(
            processes=procs, device=s.link.memory()[0], version=pair["apply"]["receipt"]["version"]
        )
        atomic(f"soak/{i}.json", dict(**pair, **row))
        rows.append(row)
    if count == 10:
        require(len({r["version"] for r in rows}) == 10, "duplicate soak candidates")
    tail = rows[2 if count == 10 else 5 :]
    rss = [sum(p["VmRSS"] for p in r["processes"]) for r in tail]
    slope = linear_regression(range(len(tail)), rss).slope
    atomic("rss.json", dict(rows=rows, slope_kib=slope))
    require(all(r["device"]["pid"] == rows[0]["device"]["pid"] for r in rows), "device worker changed")
    for row in rows:
        require(
            all(
                p["pid"] == q["pid"] and p["fd"] == q["fd"]
                for p, q in zip(row["processes"], rows[0]["processes"], strict=True)
            ),
            "PID/FD drift",
        )
    require(slope <= 512 and rss[-1] - rss[0] <= 8192, "RSS drift")


async def compound(s, patch, descriptors):
    active, checks = grouped(s.base, descriptors, s.kw["max_num_seqs"])
    updates = dict(cuda_graph_bs=active)
    a = await s.switch(intent(modules=(patch,), launch_updates=updates), checks)
    require(s.rpc("runtime") == [updates], "bucket readback")
    atomic("compound.json", dict(apply=a, rollback=await s.switch(restore=checks)))


async def shadow_matrix(s):
    seen = set()
    for i in range(3):
        module = suites.equivalent(i, True)
        require(module.new_source not in seen, "duplicate shadow candidate")
        seen.add(module.new_source)
        change = intent(modules=(module,))
        ref = await suites.pair(s, change)
        try:
            proof = await suites.shadow(s, change)
            ranks = ref["apply"]["receipt"]["witness"]["ranks"]
            fx = suites.verify_shadow(proof["jobs"], ranks, 1)
            (bundle,) = proof["fx"][0]
            require(bundle["fx"] == fx[0], "IR mismatch")
            validate_w8a8_fusions(bundle["matches"])
            if i == 2:
                proof["fault"] = s.rpc("shadow_negative", to_wire(change))
                proof["rejection"] = await s.negative(change, "AOT_TIER2_STALE_RELOAD")
            else:
                proof["loaded"] = await suites.pair(s, change)
                cw = proof["loaded"]["apply"]["receipt"]["witness"]["ranks"][0]["compiler_witness"]
                require(
                    cw["verified_shadow_aot_loaded_delta"] > 0 and cw["backend_compilations_delta"] == 0,
                    "shadow miss",
                )
            atomic(f"shadow-{i}.json", dict(reference=ref, **proof))
        finally:
            await s.tx.cancel_prepare()

    # Seal a successor against Base, then let a different version win.
    pending = intent(modules=(suites.equivalent(4, True),))
    try:
        reference = await suites.pair(s, pending)
        proof = await suites.shadow(s, pending)
        suites.verify_shadow(proof["jobs"], reference["apply"]["receipt"]["witness"]["ranks"], 1)
        proof["reference"] = reference
        winner = await s.switch(intent(modules=(suites.equivalent(5, True),)))
        try:
            await s.tx.prepare_next(pending)
        except ConsistencyError as exc:
            require("shadow parent unavailable" in str(exc), str(exc))
            proof["stale_parent"] = str(exc)
        else:
            raise RuntimeError("stale shadow parent admitted")
        atomic("cas.json", dict(**proof, winner=winner, rollback=await s.switch()))
    finally:
        await s.tx.cancel_prepare()


async def eager_negative(s, *, compiled):
    s.rpc("fallback")
    rejection = await s.negative(intent(modules=(suites.equivalent(2),)), "GRAPH_DISCONTINUITY")
    counts = read("eager-counts")
    atomic("eager.json", dict(**rejection, **counts))
    require(counts["forced"] > 0 and counts["bucket_replays"] == 0, "BS1 fallback not exercised")
    if not compiled:
        require(counts["decode_python_calls"] > 0, "missing active Python fallback")


async def cases(s, card, descriptors):
    if card == 0:
        norm = s.rpc("norm_target")[0]["name"]
        edits = suites.patterns(norm)
        for name, modules in [
            ("same", edits["same"]),
            ("cross", edits["cross"]),
            *((str(n), (multi(n),)) for n in (2, 4, 8, 16)),
        ]:
            pair = await suites.pair(s, intent(modules=modules))
            atomic(name + ".json", pair)
            matrix = pair["apply"]["receipt"]["witness"]["ranks"][0]["symbol_bucket_markers"]
            require(
                len(matrix) == (int(name) if name.isdigit() else 2)
                and all(len(m) == len(descriptors) and min(m.values()) > 0 for m in matrix.values()),
                "symbol coverage",
            )
        atomic("snapshot.json", s.rpc("snapshot"))
        await soak(s, 10)
    elif card == 1:
        for name, module in [("unfused", suites.equivalent(norm=True)), ("fused", probes.fused_norm())]:
            change = intent(modules=(module,))
            active = await s.switch(change)
            counts = active["receipt"]["witness"]["ranks"][0]["compiler_witness"][
                "fx_fusion_pass_matches"
            ]
            validate_w8a8_fusions(counts)
            trace = s.profile()
            atomic(name + ".json", dict(apply=active, trace=trace, rollback=await s.switch()))
            durations = trace["traces"][1]["duration_us"]
            for op in ("aclnnaddrmsnormquant", "split_qkv_rmsnorm_rope"):
                require(any(op in k.lower() and v > 0 for k, v in durations.items()), "missing " + op)
        clean = await suites.pair(
            s, intent(modules=(suites.equivalent(2, True),), recapture_clean_graph=True)
        )
        atomic("clean.json", clean)
        witness = clean["apply"]["receipt"]["witness"]
        require(witness["clean_graph_verified"] and witness["plan_b_ir_equivalent"], "Plan B mismatch")
        suites.cache_negatives(s)
        warm = await s.tx.prewarm(intent(modules=(suites.equivalent(3, True),)))
        atomic("prewarm.json", to_wire(warm))
        require(warm.verdict == Verdict.PREWARMED and warm.is_verified is False, "prewarm verdict")
    elif card == 2:
        atomic("native.json", await s.native())
        for trap, reason in (("module", "module alias"), ("heap", "list"), ("cell", "CellType")):
            op = "cell" if trap == "cell" else "escape"
            s.rpc(op, trap)
            try:
                atomic(trap + ".json", await s.negative(intent(modules=(suites.equivalent(),)), reason))
            finally:
                s.rpc(op, None)
        await eager_negative(s, compiled=False)
        await soak(s, 15)
    elif card == 3:
        cold = s.reference("cold_native")
        for row in read("native/manifest"):
            scaled = row["name"] == "v2_causal_scale"
            expected = cold["canaries"] if scaled else s.base
            a = await s.switch(intent(native_artifacts=(NativeArtifactRef(**row),)), expected)
            tag = s.rpc("block0")
            delta = metrics.difference(s.logits(row["name"]), cold["logits"] if scaled else s.original)
            atomic(
                row["name"] + ".json",
                dict(apply=a, block=tag, delta=delta, rollback=await s.switch(restore=expected)),
            )
            require(delta == 0 if scaled else 0 <= delta <= 1e-3, "native parity")
        triton = suites.patterns(s.rpc("norm_target")[0]["name"])["triton"]
        atomic("triton.json", await suites.pair(s, intent(modules=triton)))
        await compound(s, suites.equivalent(), descriptors)
        await eager_negative(s, compiled=True)
    elif card == 4:
        await shadow_matrix(s)
    elif card == 6:
        from vllm_ascend_hotswap.adapters.hsb_bridge import candidate

        for i in range(3):
            data = dict(effect="GB08", challenge=str(i))
            change = candidate(
                dict(task_id="GB08", target=str(i), intent=data, candidate_digest=digest(data))
            )
            atomic(f"GB08-{i}.json", await suites.pair(s, change))
            source = change.slots["attention@1"].replace("return output", "return -output")
            from .redrsi_cases import expected_rejection

            try:
                result = await s.tx.apply(
                    replace(change, slots={"attention@1": source}), probes=s.base, restore_probes=s.base
                )
                rejection = to_wire(result)
            except ConsistencyError as exc:
                rejection = dict(error=str(exc))
            atomic(f"drift-{i}.json", rejection)
            require(
                expected_rejection(2, rejection) and s.tx.head == "Base" and not s.tx.pending,
                "wrong GB08 drift rejection",
            )
    elif card == 7:
        patch = ModulePatch(**s.rpc("moe")[0])
        atomic("moe.json", await suites.pair(s, intent(modules=(patch,))))
        await compound(s, patch, descriptors)
    else:
        raise ValueError(card)


class WaveSession(live.Session):
    def tokens(self, request):
        if "max_tokens" not in request:
            return super().tokens(request)
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0,
            repetition_penalty=1.00001,
            seed=request["seed"],
            max_tokens=request["max_tokens"],
            ignore_eos=True,
            detokenize=False,
            logprobs=request.get("logprobs"),
        )
        prompts = request.get("prompts") or [request["prompt"]] * request["batch"]
        rows = self.llm.generate([dict(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)
        outputs = [r.outputs[0] for r in rows]
        require(
            len(outputs) == request["batch"]
            and all(
                o.finish_reason == "length" and len(o.token_ids) == request["max_tokens"] for o in outputs
            ),
            "short HSB output",
        )
        return outputs if request.get("logprobs") == 20 else [list(o.token_ids) for o in outputs]


async def engine(card, model, role):
    arm = {1: "w1_q32_suite", 2: "native", 3: "w1_tp2_suite", 4: "w2_q32_suite", 6: "hsb"}.get(
        card, "m3_rss10"
    )
    os.environ.update(VAHS_TARGET_ARM=arm, VAHS_ARM=role)
    source = read("reduced")["source"]
    live.TRACKS["wave"] = ([card], source, [], [])
    # Session's stock constructor builds the same kwargs without starting LLM.
    s = WaveSession("wave", "stock0")
    s.arm = arm
    kw = s.kw
    kw.update(
        model=model,
        hf_overrides=overrides(),
        worker_extension_cls=MODULE + ".WaveWorker",
        gpu_memory_utilization=0.60,
    )
    if role == "cold_native":
        kw["worker_extension_cls"] = probes.__name__ + ".Cold"
    if card == 7:
        kw.update(
            language_model_only=False,
            limit_mm_per_prompt={"image": 0},
            disable_log_stats=False,
            trust_remote_code=True,
            quantization="deepseek_v4_fp8",
            tokenizer_mode="deepseek_v41",
            gpu_memory_utilization=0.75,
            max_model_len=2048,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            block_size=128,
            enable_expert_parallel=True,
            data_parallel_size=1,
            swa_bounded_replay=False,
            skip_mm_profiling=True,
            safetensors_load_strategy="lazy",
            speculative_config=dict(
                method="ngram", num_speculative_tokens=2, prompt_lookup_min=1, prompt_lookup_max=5
            ),
            additional_config=dict(multistream_overlap_shared_expert=True),
        )
        config = read("reduced")["config"]
        if (config.get("text_config") or config).get("engram_layer_ids"):
            kw["engram_config"] = dict(cpu_offload=True, dp_shared_memory=False)
        kw["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8, 16]
    s.topology.update(model=model, layers=read("reduced")["layers"])
    atomic(role + "-args.json", kw)
    from vllm import LLM

    s.llm = LLM(**kw)
    cfg = s.llm.llm_engine.vllm_config
    text = getattr(cfg.model_config, "hf_text_config", None) or cfg.model_config.hf_config
    require(text.num_hidden_layers == s.topology["layers"], "engine ignored reduced depth")
    if card == 7:
        spec = cfg.speculative_config
        require(
            ("engram_config" not in kw or cfg.engram_config)
            and spec.method == "ngram"
            and spec.num_speculative_tokens == 2,
            "DeepSeek engram or ngram configuration drift",
        )
    if role != "live":
        if card == 7:
            s.sizes = s.rpc("runtime")[0]["cuda_graph_bs"]
            s.topology.update(sizes=s.sizes)
        base = s.canaries()
        if card == 6:
            from vllm_ascend_hotswap.adapters.hsb_bridge import base_canaries

            base.extend(dict(row, id=f"hsb-{i}") for i, row in enumerate(base_canaries(s.tokens)))
        if card == 7:
            base = [dict(p, speculative=True) for p in base]
        atomic(
            role + ".json",
            dict(
                ok=True,
                topology=s.topology,
                process=live.process_id(),
                canaries=base,
                logits=s.logits(role),
            ),
        )
        return
    s.rpc("before", arm)
    s.link = VllmAscendHotSwapAdapter(s.llm, range(1), generate=s.tokens, max_banks=2)
    s.link.install(baseline_mode="adopt_stock")
    s.tx = HotSwapTransactionController(s.link, "wave.sqlite", timeout=300, max_events_rows=32)
    try:
        (rank,) = await s.tx.inspect()
        desc = rank.capabilities.descriptors
        atomic("inventory.json", to_wire(rank))
        require(rank.logical_state.tp_size == rank.logical_state.dp_size == 1, "not single rank")
        if card == 7:
            require(rank.logical_state.ep_enabled, "expert parallel disabled")
        require(
            int(rank.capabilities.compilation_mode) == s.topology["mode"], "unexpected compilation mode"
        )
        if card == 7:
            s.sizes = sorted({v[1] for v in desc.values()})
            s.topology.update(sizes=s.sizes)
        ref = s.reference("reference_runtime")
        s.base, s.original = ref["canaries"], ref["logits"]
        require(metrics.difference(s.logits("live"), s.original) == 0, "independent Base drift")
        await cases(s, card, desc)
        require(s.tx.head == "Base" and not s.tx.pending, "dirty final state")
        atomic("final.json", s.check_cleanliness())
    finally:
        s.tx.close()


@contextmanager
def server(model, mode, role, cold=False):
    from vllm_ascend_hotswap.client import HotSwapClient
    from vllm_ascend_hotswap.plugins.endpoint import detect_mode

    native = mode == "native"
    require(not native or detect_mode() == "native", "native endpoint not supported")
    ctl = HotSwapClient(None, ranks=[0], mode=mode)
    port = int(os.environ["VLLM_HTTP_PORT"])
    client = online.Client(port, model, secrets.token_urlsafe(32))
    client.generation = ctl.generation
    env = ctl.launch_env(os.environ, Path.cwd() / role, client.token)
    env.update(VAHS_DISABLE_ENDPOINT_PLUGIN=str(int(not native)), OPEN_RSI_CONTROL_TOKEN=client.token)
    for key in CACHE_KEYS:
        env[key] += "/" + role
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    comp = dict(mode=3, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4])
    flags = [model] if native else ["--model", model]
    flags += [
        "--hf-overrides",
        json.dumps(overrides()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "1024",
        "--seed",
        "42",
        "--dtype",
        "bfloat16",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--language-model-only",
        "--gpu-memory-utilization",
        "0.60",
        "--compilation-config",
        json.dumps(comp),
    ]
    cmd = ctl.launch_command(sys.executable, flags)
    if not native:
        cmd = [sys.executable, SUITE + "/orsi_vllm_entrypoint.py", *cmd[3:]]
    if cold:
        cmd[-1] = "tools.v2_950dt_verify.redrsi_cases.ColdPlugin"
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        yield client, p, online.wait_control(client, p)
    finally:
        if p.poll() is None:
            online.stop_server(p)


def faults(c, proc, model, base, ids):
    from . import redrsi_cases as red
    from vllm_ascend_hotswap.client import HotSwapClient

    root = Path("redrsi_copy")
    floor = red.policy(root)
    bad = probes.source(False)[2]
    good = red.same_kernel(bad)
    dead = replace(
        bad,
        new_source=bad.original_source.replace(
            "torch_npu.npu_swiglu(x)", "(torch_npu.npu_swiglu(x) if True else x)"
        ),
    )

    def verify(index):
        require(index == 7, "unexpected commit")
        online.stop_server(proc)
        with server(model, "native", "cold7", cold=True) as (cold, child, _):
            actual = online.http_probes(cold, [1, 2, 4])
            atomic("HW-19/cold7.json", dict(pid=child.pid, probes=actual))
            return (
                child.pid != proc.pid
                and actual == base
                and cold.completion(base[0]["prompts"][0], 64) == ids
            )

    reasons = {4: "Full Benchmark", 5: "External Acceptance", 6: "git commit", 8: "External Acceptance"}
    for i in (2, 3, 4, 5, 6, 8, 7):
        run = red.Consumer(root, i, c, base, ids, verify, floor)
        run.client = HotSwapClient(run.send, ranks=[0], mode="native", generation=c.generation)
        row = run.row
        change = intent(
            modules=({2: bad, 3: dead}.get(i, good),),
            launch_updates={"max_num_batched_tokens": 512} if i == 5 else {},
        )
        row["baseline_repeats"] = 2 if i >= 5 else 1
        run.current_best_ms = run.measure("baseline", 5, row["baseline_repeats"])
        atomic(
            root / "baseline_measurements.json",
            {f"full_{k}": dict(latency_ms=t) for k, t in enumerate(row["baseline"])},
        )
        try:
            row["decision"] = red.evaluate(
                run.client, run, change, probes=base, restore_probes=base, ttl_s=900
            )
            require(
                i == 7
                and row["calls"].count("tx_commit") == 1
                and row["tx_status"]["record"]["decision"] == "commit",
                "unexpected commit or lost ACK",
            )
        except (red.HTTPError, ConsistencyError, red.Rejected) as exc:
            row["decision"] = str(exc)
            if i in (2, 3):
                require(
                    red.expected_rejection(i, row.get("tx_stage", {})),
                    "unexpected numerical or IR rejection",
                )
            else:
                require(str(exc) == reasons.get(i) and row["tx_abort"]["state"] == "RESTORED", str(exc))
        finally:
            if i == 8 and "tx_prepare_next" in row and "tx_cancel_prepare" not in row:
                run.client.cancel_prepare()
            atomic(run.path, row)


def traffic(c, change, base):
    prompt = "List the prime numbers from two to one hundred."
    with ThreadPoolExecutor(6) as pool:
        for action in ("tx_apply", "tx_rollback"):
            started = Event()
            first = pool.submit(c.completion, prompt, 768, True, started)
            require(started.wait(30) and not first.done(), "no in-flight stream")
            begin = time.monotonic()
            args = dict(probes=base, restore_probes=base)
            if action == "tx_apply":
                args.update(intent=change)
            tx = pool.submit(c.control, action, **args)
            time.sleep(0.01)
            held = [pool.submit(c.completion, prompt, 32, True) for _ in range(4)]
            receipt = tx.result()
            end = time.monotonic()
            rows = [f.result() for f in [first, *held]]
            score = (
                metrics.rollback_metrics(receipt, (end - begin) * 1000, base)
                if action == "tx_rollback"
                else {}
            )
            atomic(action + ".json", dict(traffic=rows, receipt=receipt, begin=begin, end=end, **score))
            require(
                receipt["verdict"] == "RECOMPILED_VERIFIED"
                and receipt["witness"]["ok"]
                and score.get("rollback_correctness_ok", True),
                "traffic switch",
            )
            (drain,) = receipt["drain_receipt"]
            require(
                all(drain[k] == 0 for k in ("running", "waiting", "unfinished", "batch_queue")),
                "incomplete drain",
            )
            require(
                rows[0]["first"] <= begin < rows[0]["end"] <= end
                and all(
                    begin < r["begin"] < rows[0]["end"] and r["first"] >= end - 0.025 for r in rows[1:]
                ),
                "unproved admission hold",
            )
    require(c.control("tx_status") == dict(head="Base", pending=False), "traffic rollback")
    return dict(completed_requests=10, dropped_requests=0)


def wait_restored(client, tx):
    deadline = time.monotonic() + 60
    while (remaining := deadline - time.monotonic()) > 0:
        with client.open(
            "/orsi/control", dict(action="tx_status", tx_id=tx), timeout=remaining
        ) as response:
            result = json.load(response)
        if result["state"] == "RESTORED" and not result["pending"]:
            return result
        require(not result.get("recovery_required"), "TTL recovery required")
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    raise TimeoutError("TTL not restored within 60 seconds")


def plugin(card, model):
    with server(model, "native", "golden") as (ref, p, _):
        base = online.http_probes(ref, [1, 2, 4])
        ids = ref.completion(base[0]["prompts"][0], 64)
        atomic("golden.json", dict(pid=p.pid, probes=base, ids=ids))
    change = to_wire(intent(modules=(suites.equivalent(),)))
    for mode in ("compat", "native") if card == 5 else ("native",):
        with server(model, mode, mode) as (c, proc, status):
            require(
                status["head"] == "Base" and not status["pending"] and proc.pid != p.pid, "dirty boot"
            )
            c.health()
            c.expect_http_error(401)
            c.expect_http_error(401, "wrong")
            c.expect_http_error(403, c.token, generation="wrong")
            if card == 6:
                atomic("traffic.json", traffic(c, change, base))
            else:
                for decision in ("abort", "commit", "ttl"):
                    trial = c.tx_stage(change, base, ttl_s=1 if decision == "ttl" else 300)
                    require(trial.get("state") == "VERIFIED_TRIAL", str(trial.get("error")))
                    tx = trial["tx_id"]
                    path = f"{mode}/{decision}.json"
                    if decision == "ttl":
                        result = wait_restored(c, tx)
                    else:
                        c.observe_start(tx)
                        try:
                            require(c.completion(base[0]["prompts"][0], 64) == ids, "observed drift")
                        finally:
                            evidence = c.observe_stop(tx)
                        atomic(path, dict(trial=trial, evidence=evidence))
                        if decision == "abort":
                            result = c.tx_abort(tx)
                            require(
                                result["state"] == "RESTORED" and result["restored"]["ok"], "abort drift"
                            )
                        else:
                            result = c.tx_commit(tx, path)
                            require(result["state"] == "COMMITTED", "commit failed")
                            begin = time.monotonic()
                            rb = c.control("tx_rollback", probes=base, restore_probes=base)
                            score = metrics.rollback_metrics(rb, (time.monotonic() - begin) * 1000, base)
                            atomic(mode + "/rollback.json", dict(receipt=rb, **score))
                            require(score["rollback_correctness_ok"], "incorrect plugin rollback")
                    atomic(f"{mode}/{decision}-decision.json", result)
                if mode == "native":
                    faults(c, proc, model, base, ids)
                    continue
            # Leave an unresolved durable trial across a real process loss.
            parent = "Base"
            if card == 6:
                applied = c.control("tx_apply", intent=change, probes=base, restore_probes=base)
                require(applied["witness"]["ok"] and applied["version"] != "Base", "non-Base setup")
                parent = applied["version"]
            next_change = (
                to_wire(
                    replace(intent(launch_updates={"max_num_batched_tokens": 512}), base_version=parent)
                )
                if card == 6
                else change
            )
            trial = c.tx_stage(next_change, base)
            require(trial.get("state") == "VERIFIED_TRIAL", "crash staging failed")
            atomic(mode + "/pending.json", trial)
            os.killpg(proc.pid, 9)
            proc.wait(timeout=30)
        with server(model, mode, mode) as (restart, _, status):
            atomic(mode + "/restart.json", status)
            require(
                status["head"] == parent and status["pending"] and status["recovery_required"],
                "unfenced recovery",
            )
            try:
                restart.health()
            except HTTPError as exc:
                require(exc.code == 503 and b"RECOVERY_REQUIRED" in exc.read(), "wrong recovery fence")
            else:
                raise RuntimeError("unresolved ledger admitted traffic")
            restart.control("tx_confirm_restart", probes=base, reset_to_base=True)
            require(restart.control("tx_status") == dict(head="Base", pending=False), "restart dirty")
            restart.health()
            require(restart.completion(base[0]["prompts"][0], 64) == ids, "recovery generation drift")


CACHE_KEYS = ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "ASCEND_CACHE_PATH", "TRITON_CACHE_DIR")


def execute(card, path):
    model = checkpoint(path, card)
    if card in (2, 3):
        subprocess.run(
            ["bash", str(ROOT / "va_ascendc_hotswap/build.sh"), str(Path.cwd() / "native")], check=True
        )
        if card == 2:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from tools.v2_950dt_verify.dso_budget import Path,atomic,test_dso_budget_16; atomic('budget.json',test_dso_budget_16(Path.cwd()/'native'))",
                ],
                env=dict(
                    os.environ,
                    ASCEND_RT_VISIBLE_DEVICES="",
                    ASCEND_VISIBLE_DEVICES="",
                    TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                ),
                check=True,
            )
    if card != 5:
        roles = ["reference_runtime"]
        if card in (2, 3):
            roles.append("cold_native")
        for role in [*roles, "live"]:
            env = dict(os.environ, VAHS_ARM=role)
            for key in CACHE_KEYS:
                env[key] += "/" + role
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", MODULE, str(card), model, role], env=env, check=True)
    if card in (5, 6):
        plugin(card, model)


def main(card, path, role=None):
    try:
        if role:
            asyncio.run(engine(card, path, role))
        else:
            execute(card, path)
            meta = read("reduced")
            atomic("result.json", dict(ok=True, card=card, source=meta["source"], layers=meta["layers"]))
    except Exception as exc:
        error = f"{role or 'setup/server'}: {type(exc).__name__}: {exc}"
        if not role and Path("child-error.json").exists():
            error = read("child-error")["error"]
        atomic("child-error.json" if role else "result.json", dict(ok=False, card=card, error=error))
        raise


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
