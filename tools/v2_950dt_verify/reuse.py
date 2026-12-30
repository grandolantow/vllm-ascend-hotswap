"""Closed inventory for explicitly requested cross-run evidence reuse."""

import json
from pathlib import Path
import re
import shutil

from .common import file_sha, require, atomic

# Required even if a truncated slot still contains a success summary.
REQUIRED = {
    "runtime": ["restart.json", "restart_canaries.json", "HW-03/restart.json"],
    "w1_q32_suite": [
        "HW-09/norm.json",
        "HW-09/fused.json",
        "HW-11/receipts.json",
        "HW-13/cache.json",
        "HW-13/contamination.json",
        "qt_base.json",
        "qt_restored.json",
    ],
    "w2_q32_suite": ["HW-16/metrics.json", "HW-17/trials.json", "HW-17/ttl.json"],
    "w1_tp2_suite": ["HW-06/norm-targets.json", "HW-11/receipts.json", "HW-10/chain.json"],
    "w2_redrsi_plugin": [
        "HW-19/golden.json",
        "HW-19/accepted.json",
        "HW-19/cold-7.json",
        "HW-19/cold-1.json",
        "HW-19/cold.json",
        *[f"HW-19/R{i}.json" for i in range(1, 9)],
    ],
    "m3_rss10": [f"HW-12A/cycle-{i}.json" for i in range(1, 14)],
    "soak": ["rss15.json", *[f"cycle_{i}.json" for i in range(1, 16)]],
    "lazy_q27": ["plan_ab_samples.json", "stock0.json", "stock1.json"],
    "lazy_q32": ["plan_ab_samples.json", "stock0.json", "stock1.json"],
}
for arm in ("w1_tp2_suite", "w2_q32_suite"):
    REQUIRED[arm].extend(f"HW-14/shadow-{i}.json" for i in range(3))


for arm in ("runtime", "w2_redrsi_plugin"):
    REQUIRED[arm].extend(f"HW-18/{i}.json" for i in range(6))
REQUIRED["w1_q32_suite"].extend(
    [
        *[f"HW-08/clean-{i}.json" for i in range(4)],
        "HW-08/negatives.json",
        "HW-03/compiled-0.json",
        "HW-03/compiled-1.json",
    ]
)
REQUIRED["w1_tp2_suite"].extend(
    [
        "HW-13/cache.json",
        "HW-13/contamination.json",
        *[f"HW-10/{name}.json" for name in ("v1_exact", "v2_causal_scale", "v3_retiled_exact")],
        *[
            f"HW-06/{name}-{i}.json"
            for name in ("independent", "same", "cross", "triton")
            for i in range(5)
        ],
        *[f"HW-07/compound-{i}.json" for i in range(5)],
    ]
)
REQUIRED["w2_q32_suite"].extend(
    [*[f"HW-15/pair-{i}.json" for i in range(5)], *[f"HW-17/window-{i}.json" for i in range(10)]]
)


def reusable(path):
    return path.name not in ("SHA256SUMS", "worker_tail.log") and not (
        {"cache", ".git", "pkg"} & set(path.parts)
        or re.search(r"\.(?:sqlite\d*|db)(?:-.*)?$|\.token$", path.name)
    )


def dependencies(row):
    if isinstance(row, dict):
        for key, value in row.items():
            if key in ("trace", "logits", "score") and isinstance(value, (str, list)):
                for name in value if isinstance(value, list) else [value]:
                    if isinstance(name, str):
                        yield name
            elif isinstance(value, (dict, list)):
                yield from dependencies(value)
    elif isinstance(row, list):
        for item in row:
            if isinstance(item, (dict, list)):
                yield from dependencies(item)


def inventory(work, arm, slot):
    paths = sorted(
        str(p.relative_to(work))
        for p in work.rglob("*")
        if p.is_file() and p != work / "artifacts.json" and reusable(p.relative_to(work))
    )
    summary = json.loads((work / f"{arm}.json").read_text())
    require(summary["model_id"] == slot["model"], "wrong slot model")
    required = [f"{arm}.json", *REQUIRED.get(arm, ())]
    if arm.startswith("cold_"):
        required.append(summary["logits"])
        require(summary["canaries"] and summary["logits"] == arm + ".bin", "missing cold reference")
    elif arm not in ("bench", "w2_redrsi_plugin"):
        required.extend(("base_reference.json", "base_reference.bin"))
        if arm in ("w1_q32_suite", "soak"):
            required.extend(("aa_reference.json", "aa_reference.bin"))
    if arm in ("w1_q32_suite", "native", "lazy_q27", "lazy_q32"):
        require(
            any(Path(p).name in ("kernel_details.csv", "trace_view.json") for p in paths),
            "missing profile",
        )
    if arm == "bench":
        require(
            len(summary["runs"]) == 5
            and all(row["score"].endswith("scorecard.json") for row in summary["runs"]),
            "missing HSB runs",
        )
    referenced = list(dependencies(summary))
    for name in required:
        require(name in paths, "missing receipt " + name)
        if name.endswith(".json"):
            receipt = json.loads((work / name).read_text())
            referenced.extend(dependencies(receipt))
            if name in ("base_reference.json", "aa_reference.json", "stock0.json", "stock1.json") or (
                name == arm + ".json" and arm.startswith("cold_")
            ):
                require(
                    receipt["ok"] is True
                    and receipt["topology"]["model"] == slot["model"]
                    and receipt["topology"]["tp"] == len(slot["cards"]),
                    "reference model/topology mismatch",
                )
    for name in [*required, *referenced]:
        name = name.removeprefix("/work/")
        if name.startswith("/references/"):
            require(
                slot.get("reference") and name == "/references/" + slot["reference"] + ".bin",
                "wrong reference",
            )
            continue
        require(name in paths and (work / name).stat().st_size > 0, f"missing slot artifact {arm}/{name}")
    return dict(model=slot["model"], tp=len(slot["cards"]), track=slot["track"], files=paths)


def record_slot(work, arm, slot):
    atomic(work / "artifacts.json", inventory(work, arm, slot))


def validated_copy(src, root, slots, current, environment):
    """Validate before copying anything. Only regular, manifested files are imported."""
    src = src.resolve(strict=True)
    require(not (src / "SHA256SUMS").is_symlink(), "symlinked evidence index")
    hashes = {}
    for line in (src / "SHA256SUMS").read_text().splitlines():
        sha, sep, name = line.partition("  ")
        path = Path(name)
        require(
            sep
            and re.fullmatch("[0-9a-f]{64}", sha)
            and not path.is_absolute()
            and ".." not in path.parts
            and str(path) == name
            and name not in hashes,
            "invalid SHA256SUMS",
        )
        hashes[name] = sha

    def verify(name):
        path = src / name
        require(
            name in hashes
            and path.resolve() == path
            and path.is_file()
            and file_sha(path) == hashes[name],
            f"unverified artifact {name}",
        )
        return path

    def read(name):
        return json.loads(verify(name).read_text())

    revisions = read("revisions.json")
    require(
        all(
            current[k] == revisions[k] and re.fullmatch("[a-f0-9]{40}", current[k])
            for k in ("head", "main")
        ),
        "revision mismatch",
    )
    old = read("HW-01/environment.json")
    require(
        old["image_digest"] == environment["image_digest"]
        and re.fullmatch("sha256:[0-9a-f]{64}", old["image_digest"]),
        "image mismatch",
    )
    copied = set()
    selected = set()
    for arm, slot in slots.items():
        work = src / arm
        if not work.exists():
            continue
        require(work.resolve() == work and work.is_dir(), "invalid slot directory")
        catalog = read(f"{arm}/artifacts.json")
        require(
            catalog["model"] == slot["model"]
            and catalog["tp"] == len(slot["cards"])
            and catalog["track"] == slot["track"],
            "model/topology mismatch",
        )
        # Verify the entire slot, including any listed files absent on disk.
        names = {n for n in hashes if n.startswith(arm + "/") and reusable(Path(n))}
        for name in names:
            verify(name)
        require(all(f"{arm}/{name}" in names for name in catalog["files"]), "unsigned slot file")
        require(
            set(catalog["files"])
            == {n.removeprefix(arm + "/") for n in names if n != arm + "/artifacts.json"},
            "unsigned inventory",
        )
        require(catalog == inventory(work, arm, slot), "slot inventory mismatch")
        for receipt in [arm, "restart"] if arm == "runtime" else [arm]:
            require(read(f"{arm}/{receipt}.json").get("ok") is True, "unsuccessful slot")
        copied.update(names)
        selected.add(arm)
    require(selected, "no complete reference slots")
    for arm in selected:
        source = slots[arm].get("reference")
        require(not source or source in selected, "missing referenced cold producer")
    native = "HW-01/native/manifest.json"
    for name in ("HW-01/budget.json", "HW-01/compatibility.json", native):
        require(read(name), "empty preflight receipt")
        copied.add(name)
    refs = read(native)
    require(
        len(refs) == 3
        and {r["name"] for r in refs} == {"v1_exact", "v2_causal_scale", "v3_retiled_exact"},
        "incomplete native manifest",
    )
    require(len({r["path"] for r in refs}) == len({r["sha256"] for r in refs}) == 3, "duplicate DSO")
    for ref in refs:
        path = Path(ref["path"])
        require(
            path.suffix == ".so" and path.is_relative_to("/native") and ".." not in path.parts,
            "invalid DSO",
        )
        name = "HW-01/native/" + str(path.relative_to("/native"))
        require(verify(name).stat().st_size and hashes[name] == ref["sha256"], "DSO mismatch")
        copied.add(name)
    for arm in selected & {"native", "w1_tp2_suite"}:
        for ref in refs:
            receipt = (
                read("native/native.json")[ref["name"]]
                if arm == "native"
                else read(f"w1_tp2_suite/HW-10/{ref['name']}.json")
            )
            require(
                receipt["artifact_path"] == ref["path"] and receipt["artifact_sha256"] == ref["sha256"],
                "unverified native receipt",
            )
    for name in sorted(copied):
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / name, dst)
        require(file_sha(dst) == hashes[name], "copy drift")
    return selected
