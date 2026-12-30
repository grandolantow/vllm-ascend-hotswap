import asyncio
import fcntl
import hashlib
import json
import os
import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock, AsyncMock
from vllm_ascend_hotswap.core import (
    NativeArtifactRef,
    ConsistencyError,
    PatchIntent,
    AdapterCapabilities,
    StateCompatibility,
    plan_patch,
)
from vllm_ascend_hotswap.core.types import digest, canonical
from vllm_ascend_hotswap.core.tiering import reverse_intent
from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier


def image(
    *,
    machine=183,
    tag="test",
    init="PyInit_va_native",
    leak=False,
    soname=False,
    witness=True,
    dependencies=(),
    version=False,
    padding=False,
    artifact_tag="0x1",
):
    note = dict(abi_tag=tag, abi_version=1, witness_capable=witness, artifact_tag_u64=artifact_tag)
    names = b"\0.shstrtab\0.dynstr\0.dynsym\0.note.vahs.abi\0.dynamic\0"
    strings = b"\0"
    symbols = bytes(24)
    for name in [init, "vahs_abi_info"] + (["launch"] if leak else []):
        symbols += struct.pack("<IBBHQQ", len(strings), 18, 0, 1, 0, 0)
        strings += name.encode() + b"\0"
    if version:
        symbols += struct.pack("<IBBHQQ", len(strings), 17, 0, 0xFFF1, 0, 0)
        strings += b"VAHS_1\0"
    dynamic = b""
    for dep in dependencies:
        dynamic += struct.pack("<qQ", 1, len(strings))
        strings += dep.encode() + b"\0"
    dynamic += struct.pack("<qQ", 14 if soname else 0, 1)
    if padding:
        dynamic += struct.pack("<qQ", 14, 1)
    payload = b""
    headers = bytes(64)
    for name, kind, link, content in [
        (b".shstrtab", 3, 0, names),
        (b".dynstr", 3, 0, strings),
        (b".dynsym", 11, 2, symbols),
        (b".note.vahs.abi", 7, 0, json.dumps(note).encode()),
        (b".dynamic", 6, 2, dynamic),
    ]:
        headers += struct.pack(
            "<IIQQQQIIQQ", names.index(name), kind, 0, 0, 64 + len(payload), len(content), link, 0, 1, 0
        )
        payload += content
    return (
        struct.pack(
            "<16sHHIQQQIHHHHHH",
            b"\x7fELF\x02\x01",
            3,
            machine,
            1,
            0,
            0,
            64 + len(payload),
            0,
            64,
            0,
            0,
            64,
            6,
            1,
        )
        + payload
        + headers
    )


def publish(root, data):
    sha = hashlib.sha256(data).hexdigest()
    p = root / sha / f"ext_{sha[:16]}.so"
    p.parent.mkdir()
    p.write_bytes(data)
    p.chmod(0o444)
    return NativeArtifactRef(
        "test", str(p), sha, "test", "vllm_ascend.ops.activation:AscendSiluAndMul.forward_oot"
    )


class Native(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ref = publish(self.root, image())
        self.v = NativeArtifactVerifier("test", allowed_roots=[self.root])

    def test_static_and_load(self):
        flags = sys.getdlopenflags()
        with (
            patch("os.path.exists", return_value=False),
            patch("fcntl.flock", wraps=fcntl.flock) as flock,
            patch("importlib.util.spec_from_file_location") as spec,
            patch("importlib.util.module_from_spec") as create,
        ):
            meta = self.v.verify_static(self.ref)
            spec.assert_not_called()

            def make(s):
                self.assertEqual(sys.getdlopenflags(), os.RTLD_LOCAL | os.RTLD_NOW)
                return NS(abi_info=lambda: meta.note, run=Mock())

            create.side_effect = make
            self.assertIs(self.v.load(meta), self.v.load(meta))
            self.assertEqual(flock.call_args.args[1], fcntl.LOCK_SH)
            spec.assert_called_once_with(f"_vahs_native_{self.ref.sha256[:16]}.va_native", self.ref.path)
        self.assertEqual(sys.getdlopenflags(), flags)

    def swap_image(self, data):
        other = self.root / "replacement"
        other.write_bytes(data)
        other.chmod(0o444)
        other.replace(self.ref.path)

    def test_swap_after_verify_rejected_before_init(self):
        meta = self.v.verify_static(self.ref)
        self.swap_image(image())  # Identical bytes on another inode.
        with (
            patch("importlib.util.module_from_spec") as create,
            patch("importlib.machinery.ExtensionFileLoader.exec_module") as execute,
        ):
            with self.assertRaises(ConsistencyError):
                self.v.load(meta)
            create.assert_not_called()
            execute.assert_not_called()
        self.assertFalse(self.v.pinned)

    def test_proc_fd_survives_swap_and_dlopen_name_reuse(self):
        from vllm_ascend_hotswap.adapters.native import inspect_elf

        origins = set()
        for ref in (self.ref, publish(self.root, image(artifact_tag="2"))):
            self.ref = ref
            with (
                patch("os.open", wraps=os.open) as opened,
                patch("vllm_ascend_hotswap.adapters.native.inspect_elf", wraps=inspect_elf) as inspect,
            ):
                meta = self.v.verify_static(ref)
                opened.assert_called_once_with(ref.path, os.O_RDONLY | os.O_NOFOLLOW)

                def create(spec):
                    self.assertEqual(spec.loader.path, spec.origin)
                    self.assertRegex(spec.origin, r"^/proc/self/fd/\d+$")
                    self.assertNotIn(spec.origin, origins)
                    origins.add(spec.origin)
                    fd = int(spec.origin.rsplit("/", 1)[1])
                    self.swap_image(b"foreign bytes")
                    self.assertEqual(os.fstat(fd).st_ino, meta.identity[1])
                    self.assertEqual(hashlib.sha256(os.pread(fd, 4096, 0)).hexdigest(), ref.sha256)
                    return NS(abi_info=lambda: meta.note, run=Mock())

                with (
                    patch("os.path.exists", return_value=True),
                    patch("importlib.util.module_from_spec", side_effect=create),
                    patch("importlib.machinery.ExtensionFileLoader.exec_module") as execute,
                ):
                    self.v.load(meta)
                    execute.assert_called_once()
                self.assertEqual(opened.call_count, 2)
                self.assertEqual(inspect.call_count, 2)

    def test_fallback_swap_during_load(self):
        meta = self.v.verify_static(self.ref)
        with (
            patch("os.path.exists", return_value=False),
            patch(
                "importlib.util.module_from_spec", return_value=NS(abi_info=lambda: meta.note, run=Mock())
            ),
            patch(
                "importlib.machinery.ExtensionFileLoader.exec_module",
                side_effect=lambda mod: self.swap_image(image()),
            ) as execute,
        ):
            with self.assertRaisesRegex(ConsistencyError, "path changed"):
                self.v.load(meta)
            execute.assert_called_once()
        self.assertFalse(self.v.pinned)

    def test_fallback_swap_before_create(self):
        import importlib.util

        meta = self.v.verify_static(self.ref)
        make_spec = importlib.util.spec_from_file_location

        def swap(*args, **kwargs):
            spec = make_spec(*args, **kwargs)
            self.swap_image(image())
            return spec

        with (
            patch("os.path.exists", return_value=False),
            patch("importlib.util.spec_from_file_location", side_effect=swap),
            patch("importlib.util.module_from_spec") as create,
        ):
            with self.assertRaisesRegex(ConsistencyError, "path changed"):
                self.v.load(meta)
            create.assert_not_called()

    def test_rehash_at_load_even_if_identity_matches(self):
        from vllm_ascend_hotswap.adapters.native import identity

        meta = self.v.verify_static(self.ref)
        self.swap_image(image(artifact_tag="2"))
        forged = replace(meta, identity=identity(os.stat(self.ref.path)))
        with (
            patch("importlib.util.module_from_spec") as create,
            self.assertRaisesRegex(ConsistencyError, "SHA"),
        ):
            self.v.load(forged)
        create.assert_not_called()

    def test_native_evidence_per_variant(self):
        from dataclasses import asdict
        from tools.v2_950dt_verify import live

        refs = [
            replace(self.ref, name="v1_exact"),
            replace(publish(self.root, image(artifact_tag="2")), name="v2_causal_scale"),
            replace(publish(self.root, image(artifact_tag="3")), name="v3_retiled_exact"),
        ]
        rank = dict(bucket_markers={"1": 3}, graph_map={"1": "hot"}, base_graph_map={"1": "boot"})
        session = NS(
            reference=lambda name:live.read(name),
            profile=lambda: {"kernels": 1},
            negative=AsyncMock(return_value={}),
            base=[{"request": {}, "expected": [1]}],
            switch=AsyncMock(return_value={"receipt": {"witness": {"ranks": [rank]}}}),
            link=NS(last={"activate": [NS(post_apply_witness=NS(bucket_markers={"1": 1}))]}),
            rpc=Mock(return_value=[]),
            tokens=lambda _: [1],
            logits=lambda _: [],
            original=[],
        )
        with (
            patch.object(
                live, "read", side_effect=[[asdict(r) for r in refs], dict(canaries=[], logits=[])]
            ),
            patch.object(live, "negatives", return_value={}),
            patch.object(live, "NativeArtifactVerifier", return_value=self.v),
            patch.object(live.metrics, "difference", side_effect=[0, 0, 0, 1, 0, 0, 0, 0, 0]),
        ):
            report = json.loads(json.dumps(asyncio.run(live.Session.native(session))))
        for ref in refs:
            for field in ("sha256", "abi_tag", "path"):
                self.assertEqual(report[ref.name]["artifact_" + field], getattr(ref, field))

    def test_corrupt(self):
        for kwargs in [
            dict(machine=62),
            dict(tag="incompatible"),
            dict(init="PyInit_other"),
            dict(leak=True),
            dict(soname=True),
            dict(witness=False),
        ]:
            with self.subTest(**kwargs), self.assertRaises(ConsistencyError) as exc:
                self.v.verify_static(publish(self.root, image(**kwargs)))
            self.assertTrue(exc.exception.server_untouched)
        with self.assertRaises(ConsistencyError):
            self.v.verify_static(publish(self.root, b"bad"))

    def test_mutable_and_tamper(self):
        path = Path(self.ref.path)
        meta = self.v.verify_static(self.ref)
        path.chmod(0o644)
        with self.assertRaises(ConsistencyError):
            self.v.verify_static(self.ref)
        path.write_bytes(b"changed")
        path.chmod(0o444)
        with self.assertRaises(ConsistencyError):
            self.v.load(meta)

    def test_symlink(self):
        path = Path(self.ref.path)
        other = path.rename(self.root / "other")
        path.symlink_to(other)
        with self.assertRaisesRegex(ConsistencyError, "symlink"):
            self.v.verify_static(self.ref)

    def test_budget(self):
        self.v.pinned.update(dict.fromkeys(range(16)))
        with self.assertRaises(ConsistencyError) as e:
            self.v.verify_static(self.ref)
        self.assertTrue(e.exception.needs_cold_restart)

    def test_noexec(self):
        with (
            patch.object(os, "ST_NOEXEC", 8, create=True),
            patch.object(os, "fstatvfs", return_value=NS(f_flag=8)),
            self.assertRaisesRegex(ConsistencyError, "noexec"),
        ):
            self.v.verify_static(self.ref)

    def test_reverse(self):
        caps = AdapterCapabilities("va", "FULL", "3", False, (1,), supports_compiler_invalidation=True)
        for parents in ((), (replace(self.ref, name="v0"),)):
            intent = PatchIntent(
                "Base",
                native_artifacts=(self.ref,),
                parent_native_artifacts=parents,
                state_compatibility=StateCompatibility.IDENTICAL,
            )
            body = json.loads(canonical(dict(intent=intent, slots={})))
            inverse = reverse_intent(digest(body), body)
            self.assertEqual(inverse.native_artifacts, parents)
            for plan in (plan_patch(intent, caps), plan_patch(inverse, caps, rollback_of=body)):
                self.assertEqual(plan.affected_symbols, (self.ref.target_symbol,))
                self.assertTrue(plan.requires_compiler_invalidation)

    def test_live_loader_names_version_and_null_padding(self):
        from vllm_ascend_hotswap.adapters.native import inspect_elf

        self.assertTrue(
            inspect_elf(
                image(
                    dependencies=("ld-linux-aarch64.so.1", "libc10_npu.so"), version=True, padding=True
                ),
                "test",
            )
        )
        with self.assertRaisesRegex(ConsistencyError, "dependency"):
            inspect_elf(image(dependencies=("ld-linux-aarch64.so.2",)), "test")

    def test_post_load_failures_quarantine_image_and_charge_budget(self):
        for failed_init in (True, False):
            verifier = NativeArtifactVerifier("test", allowed_roots=[self.root], max_loaded_artifacts=1)
            meta = verifier.verify_static(self.ref)
            with (
                patch("importlib.util.spec_from_file_location") as spec,
                patch("importlib.util.module_from_spec") as create,
            ):
                if failed_init:
                    spec.return_value.loader.exec_module.side_effect = ImportError("broken init")
                create.return_value.abi_info.return_value = {}
                with self.assertRaises(ImportError if failed_init else ConsistencyError):
                    verifier.load(meta)
                self.assertFalse(verifier.pinned)
                with self.assertRaisesRegex(ConsistencyError, "post-load"):
                    verifier.load(meta)
                create.assert_called_once()
                other = publish(self.root, image(artifact_tag="0x2" if failed_init else "0x3"))
                with self.assertRaisesRegex(ConsistencyError, "NATIVE_DSO_BUDGET_EXCEEDED"):
                    verifier.verify_static(other)

    def test_pyinit_failure_reserves_budget_before_module_creation(self):
        self.v.max_loaded_artifacts = 1
        meta = self.v.verify_static(self.ref)
        with patch("importlib.util.module_from_spec", side_effect=ImportError), self.assertRaises(ImportError):
            self.v.load(meta)
        with self.assertRaisesRegex(ConsistencyError, "NATIVE_DSO_BUDGET_EXCEEDED"):
            self.v.verify_static(publish(self.root, image(artifact_tag="0x2")))
        with self.assertRaisesRegex(ConsistencyError, "post-load"):
            self.v.load(meta)

    def test_cann_versioned_root_and_cfg(self):
        from vllm_ascend_hotswap.adapters import native

        root = self.root / "cann-9.3.0.P257"
        root.mkdir()
        torch = NS(__version__="2.8", _C=NS(_GLIBCXX_USE_CXX11_ABI=True))
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, torch=torch, torch_npu=NS(__version__="2.8")),
            patch.object(native, "glob", return_value=[str(root)]) as glob,
        ):
            self.assertIn("cann9.3-", native.compute_runtime_abi_tag())
            glob.assert_called_with("/usr/local/Ascend/cann-*")
            (root / "version.cfg").write_text("Version=9.4.1")
            self.assertIn("cann9.4-", native.compute_runtime_abi_tag())

    def test_build_discovery_and_include_paths(self):
        import subprocess

        build = Path(__file__).resolve().parents[1] / "va_ascendc_hotswap" / "build.sh"
        c = self.root / "cann-9.3.0.P257"
        paths = ("aarch64-linux/asc/include", "include/ascendc", "aarch64-linux/include/ops_nn/ascendc")
        for subdir in (*paths, "bin"):
            (c / subdir).mkdir(parents=True)
        # A sentinel compiler terminates the build before linking and records the exact argv.
        compiler = c / "bin/bisheng"
        compiler.write_text('#!/bin/bash\nprintf "%s\\n" "$ASCEND_HOME_PATH" "$@"\nexit 73\n')
        compiler.chmod(0o755)
        (c / "bin/python3").write_text("""#!/bin/bash
if [[ "$2" == *compute_runtime_abi_tag* ]]; then
    echo banner
    [[ $NO_ABI == 1 ]] || echo "vahs1-test"
    echo "Failed to obtain the console log level..."
elif [[ $1 == - ]]; then
    [[ $2 == vahs1-test ]] || exit 71
else
    echo dummy
fi
""")
        (c / "bin/python3").chmod(0o755)
        env = dict(
            os.environ,
            ASCEND_HOME_PATH=str(self.root),
            ASCEND_TOOLKIT_HOME=str(c),
            PATH=str(c / "bin") + ":" + os.environ["PATH"],
        )
        env.pop("BISHENG", None)
        for override in ("", str(compiler)):
            result = subprocess.run(
                ["bash", str(build), str(self.root / "out")],
                env=dict(env, BISHENG=override),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 73, result.stderr)
            self.assertEqual(result.stdout.splitlines()[0], str(c))
            for subdir in paths:
                self.assertIn("-I" + str(c / subdir), result.stdout.splitlines())

        missing = subprocess.run(
            ["bash", str(build), str(self.root / "out")],
            env=dict(env, NO_ABI="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(missing.returncode, 1)
        self.assertIn("missing VAHS runtime ABI tag", missing.stderr)

    def test_scalar_events_bracket_witness(self):
        source = (
            (Path(__file__).resolve().parents[1] / "va_ascendc_hotswap" / "swiglu.asc")
            .read_text()
            .split("if (witness != nullptr")[1]
        )
        ops = ["DataCopy(local, w, 4)"]
        for event, operation in (
            ("MTE2_S", "local.GetValue"),
            ("S_MTE3", "DataCopy(w, local, 4)"),
            ("MTE3_S", "}"),
        ):
            ops.extend(
                [
                    f"FetchEventID(HardEvent::{event})",
                    f"SetFlag<HardEvent::{event}>",
                    f"WaitFlag<HardEvent::{event}>",
                    operation,
                ]
            )
        pos = 0
        for op in ops:
            pos = source.index(op, pos) + len(op)
        self.assertLess(source.index("WaitFlag<HardEvent::MTE2_S>"), source.index("local.SetValue"))
