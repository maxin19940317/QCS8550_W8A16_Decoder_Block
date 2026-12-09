"""Archived tensors are read with their layouts, and comparisons count code differences exactly."""
import array
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import adjudicate_qnn_constants as adjudicate
import compare_qnn_outputs as compare
from qnn_evidence_data import Evidence


class EvidenceDataTest(unittest.TestCase):
    def evidence(self, root, layout, shape, codes):
        (root / "kv").write_bytes(array.array("H", codes).tobytes())
        return Evidence(root, {"tensors": [{"scenario": "long_prefix", "name": "past_k", "file": "kv",
                                            "dtype": "UFIXED_POINT_16", "shape": shape, "layout": layout}]}, "")

    def test_both_kv_layouts_become_rows(self):
        # code = 100*head + 10*row + dim, for 2 heads, 2 dims, capacity 3.
        by_dim = [100 * h + 10 * r + d for h in range(2) for d in range(2) for r in range(3)]
        by_row = [100 * h + 10 * r + d for h in range(2) for r in range(3) for d in range(2)]
        wanted = [100 * h + 10 * r + d for r in range(2) for h in range(2) for d in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            for layout, shape, codes in (("[kv][head_dim][capacity]", [2, 2, 3], by_dim),
                                         ("[kv][capacity][head_dim]", [2, 3, 2], by_row)):
                evidence = self.evidence(Path(tmp), layout, shape, codes)
                self.assertEqual(list(evidence.prefix_rows("k", 2)), wanted)
            with self.assertRaisesRegex(ValueError, "layout"):
                self.evidence(Path(tmp), "[other]", [2, 3, 2], by_row).prefix_rows("k", 1)
            with self.assertRaisesRegex(ValueError, "EVIDENCE_MISSING"):
                evidence.codes("short", "qk")

    def test_row_comparison(self):
        e = {"scale": 1.0, "offset": 0}
        equal, largest, relative = compare.compare_rows([3, 4, 5, 0], [3, 4, 0, 0], [e, e], 2)
        self.assertEqual((equal, largest, relative), (3, 5, [0.0, 5.0]))
        with self.assertRaises(ValueError):
            compare.compare_rows([1], [1, 2], [e], 2)

    def test_policies_quantize_negative_halves_like_the_reference(self):
        found = [adjudicate.quantize(-3.5, 1.0, -10, 65535, p) for p in adjudicate.POLICIES]
        self.assertEqual(found, [7, 6, 6, 7])


if __name__ == "__main__":
    unittest.main()
