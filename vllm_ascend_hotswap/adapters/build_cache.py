"""Private per-worker cache. Publish complete directories, never load a boot artifact."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import os
import shutil

from ..core.types import ConsistencyError


class BuildCache:
    def __init__(self, capacity=2):
        if type(capacity) is not int or capacity not in (2, 3):
            raise ValueError("invalid build capacity")
        self.capacity = capacity
        self.owner = TemporaryDirectory(prefix="vahs-build-")
        self.root = Path(self.owner.name)
        self.entries = {}
        self.pending = None
        self.lock = Lock()

    def begin(self, key):
        with self.lock:
            if (
                self.pending is not None
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
            ):
                raise ConsistencyError("invalid or concurrent build")
            path = self.root / ("building-" + key)
            path.mkdir()
            self.pending = (key, path)
            return path

    def finish(self, publish):
        with self.lock:
            if self.pending is None:
                return
            key, path = self.pending
            if publish and key not in self.entries:
                target = self.root / key
                os.replace(path, target)
                self.entries[key] = target
                if len(self.entries) > self.capacity:
                    shutil.rmtree(self.entries.pop(next(iter(self.entries))))
            else:
                shutil.rmtree(path)
            self.pending = None
