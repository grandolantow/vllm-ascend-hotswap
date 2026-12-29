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
from unittest.mock import patch, Mock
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


def image(*, machine=183, tag="test", init="PyInit_va_native", leak=False, soname=False, witness=True):
    note = dict(abi_tag=tag, abi_version=1, witness_capable=witness, artifact_tag_u64="0x1")
    names = b"\0.shstrtab\0.dynstr\0.dynsym\0.note.vahs.abi\0.dynamic\0"
    strings = b"\0"
    symbols = bytes(24)
    for name in [init, "vahs_abi_info"] + (["launch"] if leak else []):
        symbols += struct.pack("<IBBHQQ", len(strings), 18, 0, 1, 0, 0)
        strings += name.encode() + b"\0"
    payload = b""
    headers = bytes(64)
    for name, kind, link, content in [
        (b".shstrtab", 3, 0, names),
        (b".dynstr", 3, 0, strings),
        (b".dynsym", 11, 2, symbols),
        (b".note.vahs.abi", 7, 0, json.dumps(note).encode()),
        (b".dynamic", 6, 2, struct.pack("<qQ", 14 if soname else 0, 1)),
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
            spec.assert_called_once_with(f"_vahs_native_{self.ref.sha256[:16]}.va_native", self.ref.path)
        self.assertEqual(sys.getdlopenflags(), flags)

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
            patch.object(os, "statvfs", return_value=NS(f_flag=8)),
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
