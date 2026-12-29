import hashlib
from pathlib import Path
import sys
import shutil
import uuid
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import native  # noqa: E402
import verify  # noqa: E402


class Tests(unittest.TestCase):
    def setUp(self):
        self.root = HERE / uuid.uuid4().hex
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        lines = []
        for i, tag in enumerate(native.TAGS):
            image = self.root/tag/"va_native.so"
            image.parent.mkdir()
            image.write_bytes(tag.encode())
            image.chmod(0o444)
            self.addCleanup(image.chmod, 0o644)
            sha = hashlib.sha256(image.read_bytes()).hexdigest()
            lines.append(f"{tag} 256 37 {int(i == 1)} 0 1 {sha} {image}")
        (self.root/"manifest").write_text("\n".join(lines))

    def test_immutable(self):
        path = Path(native.manifest(self.root)["v1_exact"]["path"])
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            native.manifest(self.root)
        path.write_bytes(b"replaced")
        path.chmod(0o444)
        with self.assertRaises(ValueError):
            native.manifest(self.root)

    def test_decode_leak(self):
        before = dict(call_counts={verify.KEY: 224}, calls_by_rows={"1": 56})
        after = dict(call_counts={verify.KEY: 336}, calls_by_rows={"1": 84})
        self.assertEqual(verify.counters(before, after), dict(total=112, prefill=84, decode=28))

    def test_real_rebind_and_revert(self):
        class Layer:
            def __init__(self):
                self._forward_method = self.forward_oot

            def forward_oot(self, x):
                return "original"

        layers = [Layer() for _ in range(28)]
        act = ModuleType("vllm_ascend.ops.activation")
        act.AscendSiluAndMul = Layer
        from vllm_ascend_hotswap.adapters.native import native_binding
        from vllm_ascend_hotswap.core.binding import HotBinder, CallCounters
        symbol="vllm_ascend.ops.activation:AscendSiluAndMul.forward_oot"
        binder=HotBinder()
        stats=CallCounters(lambda:True)
        worker=SimpleNamespace(model=SimpleNamespace(modules=lambda:layers),
            plan=SimpleNamespace(requires_compiler_invalidation=False),stats=stats,
            native_verifier=SimpleNamespace(buffers={}),capture_window=True)
        with patch.dict(sys.modules,{act.__name__:act}):
            for tag,image in native.manifest(self.root).items():
                meta=SimpleNamespace(ref=SimpleNamespace(target_symbol=symbol,sha256=image["sha256"]),note={})
                worker.native_verifier.callable=lambda *_:lambda x,w:tag
                item=native_binding(worker,meta)
                self.assertEqual(len(item.instances),28)
                binder.prepare(tag,[item])
                binder.activate(tag)
                stats.capture_call_counts.clear()
                for _ in range(8):
                    self.assertTrue(all(layer._forward_method(None)==tag for layer in layers))
                self.assertEqual(stats.capture_call_counts[symbol],224)
                binder.finish(tag,True)
                del item
            for tag in reversed(native.TAGS):
                binder.prepare("undo",[binder.inverse(tag)])
                binder.activate("undo")
                binder.finish("undo",True)
            self.assertTrue(all(layer._forward_method(None)=="original" for layer in layers))


if __name__ == "__main__":
    unittest.main()
