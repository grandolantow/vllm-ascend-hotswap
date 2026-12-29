"""Private, immutable extension images for the Qwen2.5 7B BF16 spike."""
import hashlib
import json
import os
from pathlib import Path
import sys

from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
from vllm_ascend_hotswap.core import NativeArtifactRef

REGISTRY = NativeArtifactVerifier()
TAGS = ("v1_exact", "v2_causal_scale", "v3_retiled_exact")
PINNED = {}
CALLS = {}


def manifest(build):
    build = Path(build).resolve()
    if (build / "manifest.json").is_file():
        refs = json.loads((build / "manifest.json").read_text())
        if tuple(r["name"] for r in refs) != TAGS or len({r["sha256"] for r in refs}) != 3:
            raise ValueError("invalid versions")
        for ref in refs:
            REGISTRY.verify_static(NativeArtifactRef(**ref))
        return {r["name"]: r for r in refs}
    versions = {}
    for line in (build / "manifest").read_text().splitlines():
        name, tile, blocks, half, start, end, sha, path = line.split()
        target = build / name / "va_native.so"
        if name not in TAGS or name in versions or target.resolve() != target or (build.parent / path).resolve() != target:
            raise ValueError(line)
        if target.stat().st_mode & 0o222 or hashlib.sha256(target.read_bytes()).hexdigest() != sha:
            raise ValueError(f"mutable or modified image: {target}")
        versions[name] = dict(path=str(target), sha256=sha, tile=int(tile), blockDim=int(blocks),
                              scale=0.5 if int(half) else 1., compile_s=float(end)-float(start))
    if tuple(versions) != TAGS or len({v["sha256"] for v in versions.values()}) != 3:
        raise ValueError("expected three distinct versions")
    return versions


def load(image):
    path = image["path"]
    if path not in PINNED:
        PINNED[path]=REGISTRY.load(REGISTRY.verify_static(NativeArtifactRef(**image)))
    return PINNED[path]


def forward(path, x):
    rows = x.shape[0]
    CALLS[rows] = CALLS.get(rows, 0) + 1
    return PINNED[path].run(x)


def micro(build):
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not vis or "," in vis:
        raise RuntimeError(f"Single-card only: set ASCEND_RT_VISIBLE_DEVICES to one card ID (got {vis!r})")
    import torch
    import torch_npu
    torch.manual_seed(42)
    modules = [load(v) for v in manifest(build).values()]
    results = []
    for rows in (1, 2, 4, 8, 17, 128):
        x = torch.randn((rows, 37888), dtype=torch.bfloat16, device="npu:0")
        ref = torch_npu.npu_swiglu(x)
        a, b = x.float().chunk(2, dim=-1)
        fp = (torch.nn.functional.silu(a) * b).bfloat16()
        witnesses=[torch.zeros(4,dtype=torch.int64,device=x.device) for _ in modules]
        first, half, third = [m.run(x,w) for m,w in zip(modules,witnesses)]
        for m,w in zip(modules,witnesses):
            if int(w[0])!=1 or int(w[1])%(1<<64)!=int(json.loads(m.abi_info())["artifact_tag_u64"],0):
                raise RuntimeError("missing device witness or wrong artifact")
        torch.npu.synchronize()
        def diff(u, v):
            return (u.float()-v.float()).abs().max().item()
        results.append(dict(rows=rows, v1_aclnn=diff(first, ref), v1_fp32=diff(first, fp),
                            v2_half=diff(half, first*0.5), v3_aclnn=diff(third, ref),
                            v3_fp32=diff(third, fp), v3_v1=diff(third, first)))
    ok = all(r["v2_half"] == r["v3_v1"] == min(r["v1_aclnn"], r["v1_fp32"]) == 0 for r in results)
    report = dict(ok=ok, max_abs=results, TASK_QUEUE_ENABLE=os.getenv("TASK_QUEUE_ENABLE"))
    Path(build, "micro.json").write_text(json.dumps(report, indent=2))
    print(report)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    micro(sys.argv[1])
