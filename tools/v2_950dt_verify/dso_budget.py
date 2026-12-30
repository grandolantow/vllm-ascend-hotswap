"""Run in a disposable build interpreter. Use unique ELF images without changing loadable sections."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from dataclasses import replace
from vllm_ascend_hotswap import NativeArtifactRef, ConsistencyError
from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
from .common import atomic, require


def test_dso_budget_16(root=Path("/native")):
    import torch  # noqa: F401

    ref = NativeArtifactRef(**json.loads((root / "manifest.json").read_text())[0])
    verifier = NativeArtifactVerifier(ref.abi_tag)
    image = Path(ref.path).read_bytes()

    def fds():
        return len(os.listdir("/proc/self/fd"))

    records = []
    steady_fds = None
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        for i in range(17):
            data = image + b"VAHS-BUDGET" + bytes([i])
            sha = hashlib.sha256(data).hexdigest()
            path = Path(scratch) / sha / f"ext_{sha[:16]}.so"
            path.parent.mkdir()
            path.write_bytes(data)
            path.chmod(0o444)
            before = fds()
            if i == 0:
                initial_fd_count = before
            try:
                meta = verifier.verify_static(replace(ref, path=str(path), sha256=sha))
            except ConsistencyError as exc:
                require(
                    i == 16
                    and "NATIVE_DSO_BUDGET_EXCEEDED" in str(exc)
                    and fds() == before == steady_fds
                    and len(verifier.pinned) == 16,
                    str(exc),
                )
                return dict(
                    loaded=records,
                    rejection=str(exc),
                    fd_count=before,
                    initial_fd_count=initial_fd_count,
                    steady_fd_count=steady_fds,
                )
            require(i < 16, "17th DSO admitted")
            module = verifier.load(meta)
            # The first image runs process-wide CANN constructors once.
            after = fds()
            if i == 0:
                steady_fds = after
            require(module.__file__.startswith("/proc/self/fd/"), "unexpected DSO loader")
            require(after == steady_fds, "DSO FD drift")
            records.append(dict(sha=sha, loader=module.__file__, note=meta.note, abi=module.abi_info()))
    raise RuntimeError("budget not enforced")


if __name__ == "__main__":
    atomic("budget.json", test_dso_budget_16())
