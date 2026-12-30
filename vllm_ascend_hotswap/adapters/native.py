"""Two-stage admission of trusted, content-addressed AscendC images."""

import fcntl
import hashlib
from glob import glob
import importlib.machinery
import importlib.util
import json
import os
import platform
import re
import stat
import struct
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from ..core.types import ConsistencyError, NativeArtifactRef
from .targets import resolve_symbol as resolve_symbol
from ..core.binding import StagedBindings, scan_references


def compute_runtime_abi_tag(*, offline=False):
    import torch

    if offline:
        from importlib.metadata import version

        npu_version = version("torch-npu")
    else:
        import torch_npu

        npu_version = torch_npu.__version__

    def mm(v):
        return re.match(r"\d+\.\d+", v).group()

    cann = os.getenv("VAHS_CANN_VERSION")
    if not cann:
        for root in (
            os.getenv("ASCEND_HOME_PATH"),
            os.getenv("ASCEND_TOOLKIT_HOME"),
            "/usr/local/Ascend/cann",
            "/usr/local/Ascend/ascend-toolkit/latest",
            *sorted(glob("/usr/local/Ascend/cann-*"), reverse=True),
        ):
            if not root:
                continue
            for name in (
                "version.cfg",
                "aarch64-linux/ascend_toolkit_install.info",
                "aarch64-linux/version.cfg",
            ):
                path = Path(root, name)
                if path.is_file() and (
                    match := re.search(r"(?im)^version\s*=\s*(\d+\.\d+)", path.read_text())
                ):
                    cann = match.group(1)
                    break
            if not cann and (match := re.search(r"cann-(\d+\.\d+)", Path(root).resolve().name)):
                cann = match.group(1)
            if cann:
                break
    if not cann:
        raise ConsistencyError(
            "cannot identify CANN version, set VAHS_CANN_VERSION", server_untouched=True
        )
    arch = os.getenv("VAHS_NPU_ARCH", os.getenv("NPU_ARCH", "dav-3510")).replace("-", "")
    return f"vahs1-{sys.platform}-{platform.machine()}-py{sys.version_info.major}{sys.version_info.minor}-pt{mm(torch.__version__)}-cxx11abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}-npu{mm(npu_version)}-cann{mm(cann)}-{arch}"


def require(condition, reason):
    if not condition:
        raise ConsistencyError("native artifact: " + reason, server_untouched=True)


def inspect_elf(data, tag):
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    require(
        header[0][:6] == b"\x7fELF\x02\x01" and header[1:3] == (3, 183), "expected ELF64 AArch64 ET_DYN"
    )
    offset, size, count, names = header[6], *header[11:]
    require(size == 64 and 0 < names < count and offset + size * count <= len(data), "section table")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * size) for i in range(count)]

    def section(i):
        h = headers[i]
        require(h[4] + h[5] <= len(data), "truncated section")
        return data[h[4] : h[4] + h[5]]

    def string(blob, pos):
        return blob[pos : blob.index(b"\0", pos)].decode()

    table = section(names)
    sections = {}
    for i, h in enumerate(headers):
        name = string(table, h[0])
        require(not name or name not in sections, "duplicate section")
        sections[name] = i
    note = json.loads(section(sections[".note.vahs.abi"]).rstrip(b"\0"))
    require(
        isinstance(note, dict)
        and note.get("abi_version") == 1
        and note.get("abi_tag") == tag
        and note.get("witness_capable") is True
        and 0 < int(str(note.get("artifact_tag_u64", 0)), 0) < (1 << 64)
        and note.get("init_symbol", "PyInit_va_native") == "PyInit_va_native"
        and note.get("entry_symbol", "run") == "run",
        "ABI note",
    )
    symbols = sections[".dynsym"]
    require(headers[symbols][1] == 11 and headers[symbols][6] == sections[".dynstr"], "dynsym")
    strings = section(sections[".dynstr"])
    exports = set()
    for pos, info, other, idx, _, _ in struct.iter_unpack("<IBBHQQ", section(symbols)):
        name = string(strings, pos)
        require("TORCH_LIBRARY" not in name and "_ZN5torch7Library" not in name, "static registration")
        if idx not in (0, 0xFFF1) and info >> 4 in (1, 2) and other & 3 in (0, 3):
            exports.add(name)
    require(exports == {"PyInit_va_native", "vahs_abi_info"}, "unexpected or missing exports")
    for i, h in enumerate(headers):
        if h[1] == 6:
            for kind, value in struct.iter_unpack("<qQ", section(i)):
                if kind == 0:
                    break
                require(kind != 14, "SONAME")
                if kind == 1:
                    lib = string(section(h[6]), value)
                    require(
                        lib in {"ld-linux-aarch64.so.1", "libc10_npu.so"}
                        or re.fullmatch(
                            r"lib(torch\w*|c10|ascend\w*|runtime|profapi|mmpa|c_sec|stdc\+\+|gcc_s|m|c|dl|pthread|rt|gomp|python[0-9.]+)\.so[.0-9]*",
                            lib,
                        ),
                        "dependency " + lib,
                    )
    return note


@dataclass(frozen=True)
class VerifiedArtifactMeta:
    ref: NativeArtifactRef
    identity: tuple
    note: dict


def identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


# dlopen may cache a DSO by the literal /proc/self/fd/N pathname even after
# close. Never give another image the same loader name in this process.
_next_proc_fd = 0
# Only operators registered from verified, pinned images can contribute a lowered identity.
_NATIVE_IMPLEMENTATIONS = {}


def native_implementation(target):
    entry = _NATIVE_IMPLEMENTATIONS.get(id(target))
    if entry and entry[0] is target:
        return entry[1:]


def _loader_fd(stack, fd):
    global _next_proc_fd
    if fd < _next_proc_fd:
        fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, _next_proc_fd)
        stack.callback(os.close, fd)
    _next_proc_fd = fd + 1
    return f"/proc/self/fd/{fd}"


class NativeArtifactVerifier:
    def __init__(
        self,
        expected_abi_tag=None,
        *,
        allowed_roots=(),
        max_loaded_artifacts=16,
        max_artifact_bytes=256 << 20,
    ):
        self.expected_abi_tag = expected_abi_tag
        self.allowed_roots = tuple(Path(r).resolve() for r in allowed_roots)
        self.max_loaded_artifacts = max_loaded_artifacts
        self.max_artifact_bytes = max_artifact_bytes
        self.pinned = {}
        self._quarantined = {}
        self.ops = {}
        self.buffers = {}

    def verify_static(self, ref):
        with ExitStack() as stack:
            meta, _ = self._verify_open(stack, ref)
            return meta

    def _verify_open(self, stack, ref, expected=None):
        try:
            p = Path(ref.path)
            require(
                p.is_absolute()
                and p == p.resolve(strict=True)
                and not any(q.is_symlink() for q in (p, *p.parents)),
                "symlink or noncanonical path",
            )
            require(
                not self.allowed_roots or any(p.is_relative_to(root) for root in self.allowed_roots),
                "outside artifact root",
            )
            require(
                p.parent.name == ref.sha256
                and p.name == f"ext_{ref.sha256[:16]}.so"
                and ref.target_symbol
                and ref.abi_tag,
                "name",
            )
            parent = p.parent.stat()
            require(
                parent.st_uid == os.geteuid() or not parent.st_mode & 0o222,
                "untrusted artifact directory",
            )
            fd = os.open(ref.path, os.O_RDONLY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            loading = expected is not None and ref.sha256 not in self.pinned
            proc = loading and os.path.exists(f"/proc/self/fd/{fd}")
            if loading and not proc:
                fcntl.flock(fd, fcntl.LOCK_SH)
            st = os.fstat(fd)
            if expected is not None:
                require(identity(st) == expected.identity, "inode changed after prepare")
            require(
                stat.S_ISREG(st.st_mode)
                and stat.S_IMODE(st.st_mode) == 0o444
                and 0 < st.st_size <= self.max_artifact_bytes,
                "permissions or size",
            )
            fs = os.fstatvfs(fd) if hasattr(os, "fstatvfs") else os.statvfs(p)
            require(not fs.f_flag & getattr(os, "ST_NOEXEC", 0), "noexec")
            with os.fdopen(fd, "rb", closefd=False) as f:
                data = f.read(st.st_size + 1)
            require(
                len(data) == st.st_size and hashlib.sha256(data).hexdigest() == ref.sha256,
                "file changed or SHA mismatch",
            )
            require(ref.abi_tag == (self.expected_abi_tag or compute_runtime_abi_tag()), "runtime ABI")
            meta = VerifiedArtifactMeta(ref, identity(st), inspect_elf(data, ref.abi_tag))
            if ref.sha256 in self._quarantined:
                raise ConsistencyError("native image failed post-load verification", needs_cold_restart=True)
            used = len(self.pinned) + len(self._quarantined)
            if ref.sha256 not in self.pinned and used >= self.max_loaded_artifacts:
                raise ConsistencyError(
                    "NATIVE_DSO_BUDGET_EXCEEDED", needs_cold_restart=True, server_untouched=True
                )
            require(identity(os.fstat(fd)) == meta.identity, "file changed during verification")
            require(expected is None or meta == expected, "changed after prepare")
            return meta, _loader_fd(stack, fd) if proc else None
        except (ValueError, KeyError, OSError, IndexError, struct.error, AttributeError, TypeError) as e:
            raise ConsistencyError(f"invalid native artifact: {e}", server_untouched=True) from e

    def load(self, meta):
        ref = meta.ref

        def check_path():
            try:
                current = os.stat(ref.path, follow_symlinks=False)
            except OSError as exc:
                raise ConsistencyError("native artifact path changed during load") from exc
            if identity(current) != meta.identity:
                raise ConsistencyError("native artifact path changed during load")

        with ExitStack() as stack:
            _, proc_fd = self._verify_open(stack, ref, meta)
            if ref.sha256 in self.pinned:
                mod = self.pinned[ref.sha256]
            else:
                stack.callback(sys.setdlopenflags, sys.getdlopenflags())
                sys.setdlopenflags(os.RTLD_LOCAL | os.RTLD_NOW)
                name = f"_vahs_native_{ref.sha256[:16]}.va_native"
                if proc_fd:
                    loader = importlib.machinery.ExtensionFileLoader(name, proc_fd)
                    spec = importlib.util.spec_from_file_location(name, proc_fd, loader=loader)
                else:
                    spec = importlib.util.spec_from_file_location(name, ref.path)
                    # create_module can already run dlopen and PyInit.
                    check_path()
                mod = importlib.util.module_from_spec(spec)
                # create_module already executed dlopen. Never retry a partially
                # initialized image or free its budget slot on a later failure.
                self._quarantined[ref.sha256] = mod
                if not proc_fd:
                    check_path()
                spec.loader.exec_module(mod)
                if not proc_fd:
                    check_path()
        info = mod.abi_info()
        require(
            (json.loads(info) if isinstance(info, str) else info) == meta.note and callable(mod.run),
            "loaded ABI mismatch",
        )
        self.pinned[ref.sha256] = mod
        self._quarantined.pop(ref.sha256, None)
        return mod

    def callable(self, meta, compiled):
        run = self.load(meta).run
        if not compiled:
            return run
        import torch

        sha = meta.ref.sha256
        if sha not in self.ops:

            @torch.library.custom_op(f"vahs_native::op_{sha[:16]}", mutates_args=())
            def op(x: torch.Tensor, witness: bool) -> torch.Tensor:
                return run(x, self.buffers.get(sha) if witness else None)

            @op.register_fake
            def fake(x, witness):
                return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

            overload = getattr(torch.ops.vahs_native, f"op_{sha[:16]}").default
            _NATIVE_IMPLEMENTATIONS[id(overload)] = (overload, meta.ref.target_symbol, sha)
            self.ops[sha] = op
        return self.ops[sha]


def native_locations(worker, meta, *, deferred_checks=None):
    symbol = meta.ref.target_symbol
    owner, key = resolve_symbol(symbol)
    instances = (
        worker.binding_instances()
        if hasattr(worker, "binding_instances")
        else list(worker.model.modules())
    )
    aliases, methods = scan_references(owner, key, instances, deferred_checks=deferred_checks)
    require(
        isinstance(owner, type) and key == "forward_oot" and methods and not aliases,
        "expected live SwiGLU forward_oot",
    )
    return owner, key, methods


def native_binding(worker, meta):
    owner, key, methods = native_locations(worker, meta, deferred_checks=[] if getattr(worker, "strategy", None)=="reuse" else None)
    symbol = meta.ref.target_symbol
    first = methods[0][0]
    compiled = worker.plan.requires_compiler_invalidation
    run = worker.native_verifier.callable(meta, compiled)
    tag = int(str(meta.note.get("artifact_tag_u64", 0)), 0)
    worker.native_tag = tag

    def forward_oot(self, x):
        if compiled:
            return run(x, self is first)
        marker = worker.native_verifier.buffers.get(meta.ref.sha256) if self is first else None
        if worker.capture_window and worker.stats.capturing():
            worker.stats.capture_call_counts[symbol] += 1
        return run(x, marker)

    return StagedBindings([(owner, key, forward_oot)], methods, None, "", "")
