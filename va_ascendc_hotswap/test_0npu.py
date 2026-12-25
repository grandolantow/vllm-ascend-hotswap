import hashlib
import json
import os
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
import native
import verify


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
        torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None))
        env = dict(VA_BUILD=str(self.root), OPEN_RSI_V12_CMD_DIR=str(self.root),
                   OPEN_RSI_ENGINE_GENERATION="test")
        with patch.dict(os.environ, env), patch.dict(sys.modules, {"torch": torch, act.__name__: act}), \
                patch.dict(native.PINNED), patch.dict(native.CALLS):
            from va_worker import VAWorker
            worker = VAWorker()
            worker.rank = 0
            worker.model_runner = SimpleNamespace(model=SimpleNamespace(modules=lambda: layers))
            worker.compilation_config = SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY")
            x = SimpleNamespace(shape=(2, 37888))

            def capture(retain_accepted=False):
                for _ in range(8):
                    for layer in layers:
                        layer._forward_method(x)
                return True, [], {"recaptured_graphs": 4}

            worker._clear_and_recapture_vllm_graphs = capture

            def rpc(action, **kwargs):
                return worker.orsi_control(json.dumps(dict(action=action, run_dir=str(self.root),
                                                            generation="test", **kwargs)))
            for tag, image in native.manifest(self.root).items():
                native.PINNED[image["path"]] = SimpleNamespace(run=lambda x, tag=tag: tag)
                row = rpc("hot_code", variant=tag)
                self.assertTrue(row["ok"], row)
                self.assertEqual(row["rebound_custom_op_instances"], 28)
                self.assertEqual(row["call_counts_after_apply"][verify.KEY], 224)
                self.assertTrue(all(l._forward_method(x) == tag for l in layers))
            self.assertTrue(rpc("revert")["ok"])
            self.assertTrue(all(l._forward_method(x) == "original" for l in layers))


if __name__ == "__main__":
    unittest.main()
