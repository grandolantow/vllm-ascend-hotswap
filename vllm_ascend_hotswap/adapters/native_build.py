"""Offline AscendC build. No engine imports or device calls in the builder."""

from dataclasses import replace
import asyncio
import signal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..core.types import NativeArtifactRef, digest, canonical, ConsistencyError
from .native import NativeArtifactVerifier


def publish(root, key, abi, build):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    verifier = NativeArtifactVerifier(abi, allowed_roots=(root,))
    index = root / "manifest.json"
    scratch = Path(os.environ.get("VAHS_BUILD_SCRATCH", root)).resolve()
    if not scratch.is_relative_to(root):
        raise ValueError("build scratch outside output root")
    with (root / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = root / ".build-key"
        if stamp.is_file() and stamp.read_text() == key and index.is_file():
            refs = [NativeArtifactRef(**row) for row in json.loads(index.read_text())]
            if refs and digest(refs) == (root / ".manifest-sha").read_text():
                for ref in refs:
                    verifier.verify_static(ref)
                return refs
        with tempfile.TemporaryDirectory(dir=scratch) as stage:
            tmp = Path(stage)
            build(tmp)
            refs = [NativeArtifactRef(**row) for row in json.loads((tmp / "manifest.json").read_text())]
            if not refs or len({r.name for r in refs}) != len(refs):
                raise ValueError("incomplete build")
            final = []
            for r in refs:
                src = Path(r.path)
                if src.parent.parent != tmp:
                    raise ValueError("unexpected build output")
                verifier.verify_static(r)
                dest = root / r.sha256 / src.name
                new = replace(r, path=str(dest))
                if dest.parent.exists():
                    verifier.verify_static(new)
                final.append(new)
            for r in final:
                if not Path(r.path).parent.exists():
                    (tmp / r.sha256).rename(root / r.sha256)
            stamp.unlink(missing_ok=True)
            for path, content in (
                (index, canonical(final)),
                (root / ".manifest-sha", digest(final)),
                (stamp, key),
            ):
                stage_file = tmp / path.name
                stage_file.write_text(content)
                stage_file.replace(path)
            return final


async def build_next(script, root, *, timeout=900):
    """Client-side CPU task. The script is never received by a serving endpoint."""
    script = Path(script).resolve(strict=True)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # A private parent is removed even if the compiler cannot run its own traps.
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="", VAHS_BUILD_SCRATCH=scratch)
        child = await asyncio.create_subprocess_exec(
            "bash", str(script), str(root), env=env, start_new_session=True
        )
        try:
            if await asyncio.wait_for(child.wait(), timeout):
                raise ConsistencyError("AscendC build failed")
        finally:
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await child.wait()
        rows = json.loads((root / "manifest.json").read_text())
        refs = tuple(NativeArtifactRef(**row) for row in rows)
        if not refs:
            raise ConsistencyError("missing native outputs")
        for ref in refs:
            NativeArtifactVerifier(ref.abi_tag, allowed_roots=(root,)).verify_static(ref)
        return refs


def main():
    import sys

    script, root, abi, cxx, version, arch = sys.argv[1:]
    source = Path(script).resolve().parent
    key = digest(
        [
            abi,
            cxx,
            arch,
            os.environ["ASCEND_HOME_PATH"],
            version,
            subprocess.check_output(["g++", "--version"], text=True),
            *[
                hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in ("build.sh", "swiglu.asc", "binding.cpp", "exports.map")
            ],
        ]
    )

    def build(tmp):
        subprocess.run(
            ["bash", script, str(tmp), "--private-build"],
            check=True,
            timeout=900,
            env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": ""},
        )
        if len(json.loads((tmp / "manifest.json").read_text())) != 3:
            raise ValueError("missing AscendC variant")

    publish(root, key, abi, build)


if __name__ == "__main__":
    main()
