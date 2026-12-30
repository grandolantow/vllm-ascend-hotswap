"""Worker-owned registry. Disk contents alone never bestow loading authority."""

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile
from ..core.types import canonical, digest, CompiledOpBypassError


def require(ok):
    if not ok:
        raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD")


def finalize_policy(fx, manifest=None):
    """Every input region needs its own sealed post-lowering fingerprint."""
    regions = fx.get("regions")
    serialized = fx.get("serialized_regions")
    require(isinstance(regions, dict) and regions and isinstance(serialized, dict))
    require(serialized.keys() == regions.keys())
    policy = fx.get("finalize_lowering", True)
    if manifest is not None:
        policy = manifest.get("finalize_lowering", policy)
        require(fx.get("finalize_lowering", policy) is policy)
    require(type(policy) is bool)
    return policy


class ArtifactStore:
    @staticmethod
    def identity_from_manifest(manifest):
        metadata = {
            "cache_key", "artifact_sha256", "bundle_file_digests", "canonical_fx_digest",
            "fusion_matches", "fx", "finalize_lowering", "expected_load_units",
            "builder_job_id", "completion_status", "schema_version",
        }
        return {k: v for k, v in manifest.items() if k not in metadata}

    def __init__(self, root=None, capacity=2):
        self.temp = tempfile.TemporaryDirectory(prefix="vahs-shadow-", dir=root)
        self.root = Path(self.temp.name).resolve()
        self.capacity = capacity
        self.registry = {}
        self.owner = self.root.stat().st_ino

    def close(self):
        self.registry.clear()
        self.temp.cleanup()

    def discard(self, key):
        if self.registry.pop(key, None):
            import shutil

            shutil.rmtree(self.root / key, ignore_errors=True)

    def publish(self, identity, job, artifact, fx):
        policy = finalize_policy(fx)
        require(artifact and fx["nodes"])
        sha = sha256(artifact).hexdigest()
        key = digest([identity, sha, fx])
        manifest = dict(
            **identity,
            cache_key=key,
            artifact_sha256=sha,
            bundle_file_digests={"unit.aot": sha},
            canonical_fx_digest=digest(fx["regions"]),
            fusion_matches=fx["matches"],
            fx=fx,
            finalize_lowering=policy,
            expected_load_units=1,
            builder_job_id=job,
            completion_status="complete",
            schema_version=1,
        )
        require(self.identity_from_manifest(manifest) == identity)
        if key in self.registry:
            self.discard(key)
        with tempfile.TemporaryDirectory(dir=self.root) as stage:
            tmp = Path(stage) / "bundle"
            tmp.mkdir()
            for name, data in (("unit.aot", artifact), ("manifest.json", canonical(manifest).encode())):
                file = tmp / name
                file.write_bytes(data)
                file.chmod(0o444)
            tmp.rename(self.root / key)
        self.registry[key] = digest(manifest)
        while len(self.registry) > self.capacity:
            self.discard(next(iter(self.registry)))
        return key

    def open(self, key, identity):
        try:
            return self._open(key, identity)
        except (OSError, RuntimeError) as exc:
            if isinstance(exc, CompiledOpBypassError):
                raise
            raise CompiledOpBypassError("AOT_TIER2_STALE_RELOAD") from exc

    def _open(self, key, identity):
        # Pin independent bytes. A subsequent rename/write cannot change what the loader reads.
        require(
            key in self.registry
            and self.root.resolve() == self.root
            and self.root.stat().st_ino == self.owner
        )
        path = self.root / key
        require(
            not path.is_symlink()
            and path.resolve() == path
            and {f.name for f in path.iterdir()} == {"unit.aot", "manifest.json"}
        )

        def read(name):
            with os.fdopen(
                os.open(path / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
            ) as file:
                st = os.fstat(file.fileno())
                require(
                    stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o444 and st.st_nlink == 1
                )
                return file.read()

        raw = read("manifest.json")
        require(sha256(raw).hexdigest() == self.registry[key])
        m = json.loads(raw)
        require(m.get("finalize_lowering") is finalize_policy(m["fx"]))
        data = read("unit.aot")
        sha = sha256(data).hexdigest()
        require(
            m["artifact_sha256"] == sha
            and m["bundle_file_digests"] == {"unit.aot": sha}
            and m["cache_key"] == key == digest([identity, sha, m["fx"]])
            and canonical(self.identity_from_manifest(m)) == canonical(identity)
            and m["completion_status"] == "complete"
            and m["canonical_fx_digest"] == digest(m["fx"]["regions"])
            and m["fusion_matches"] == m["fx"]["matches"]
        )
        return m, data
