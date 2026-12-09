"""Weight and constant candidates come from the registered model and never touch the current images."""
import array
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import qnn_candidates as module


def bf16(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def safetensors(path, tensors):
    header, data = {}, b""
    for name, (shape, values) in tensors.items():
        raw = bf16(values)
        header["model.layers.12." + name] = {"dtype": "BF16", "shape": shape,
                                             "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


class CandidateTest(unittest.TestCase):
    def test_zero_underflow_and_half_rows(self):
        tiny = 1e-45  # The smallest FP32 subnormal: amax / 127 rounds to zero.
        values = array.array("f", [0, 0, 0, tiny, 0, 0, 127, 2.5, -2.5])
        codes, scales = module.quantize_weight(values, 3, 3)
        self.assertEqual(list(codes), [0, 0, 0, 0, 0, 0, 127, 3, -3])
        self.assertEqual(list(scales), [0, 0, 1])
        with self.assertRaises(ValueError):
            module.quantize_weight(array.array("f", [float("nan")]), 1, 1)

    def test_affine_candidate_includes_zero(self):
        self.assertEqual(module.affine_candidate([1.0, 255.0], 255), (1.0, 0, [1, 255]))
        self.assertEqual(module.affine_candidate([-5.0, 250.0], 255), (1.0, -5, [0, 255]))

    def test_audit_counts_differences_and_leaves_inputs_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safetensors(root / "model", {"p.weight": ([2, 2], [127, 2, 127, -4]), "c": ([2], [1, 255])})
            current = array.array("b", [127, 2, 127, -5]).tobytes() + array.array("f", [1, 1]).tobytes()
            (root / "weights.bin").write_bytes(current)
            shape = (("p", "p", 2, 2),)
            module.derive(root / "model", root / "weights.bin", root / "out", {"g": "1"},
                          shape, (("g", "c", 2, 255),))
            self.assertEqual((root / "out/weight_diff.tsv").read_text().splitlines()[1], "p\t0\t1\t1\t4")
            self.assertEqual((root / "weights.bin").read_bytes(), current)
            self.assertEqual(list((root / "out/g.codes").read_bytes()), [1, 255])
            with self.assertRaisesRegex(ValueError, "summary"):
                module.derive(root / "model", root / "weights.bin", root / "bad", {"g": "2"},
                              shape, (("g", "c", 2, 255),))
            self.assertFalse((root / "bad").exists())

    def test_unregistered_model_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.write_bytes(b"x")
            output = ROOT / "build" / "qnn-candidates-rejected"
            with self.assertRaisesRegex(ValueError, "model differs"):
                module.run(model, model, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
