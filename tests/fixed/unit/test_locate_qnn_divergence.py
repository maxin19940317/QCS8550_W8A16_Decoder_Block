"""QNN tensors with a capacity axis are reduced to the valid slots in the reference element order."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import locate_qnn_divergence as locate


class LayoutTest(unittest.TestCase):
    def test_capacity_axis_layouts(self):
        # Capacity 3 (4 slots), 2 valid positions: history slot 0 and the current slot 3.
        value = lambda g, slot, e: 100 * g + 10 * slot + e
        wanted = [value(g, s, e) for g in range(2) for s in (0, 3) for e in range(2)]
        by_element = [value(g, s, e) for g in range(2) for e in range(2) for s in range(4)]
        by_slot = [value(g, s, e) for g in range(2) for s in range(4) for e in range(2)]
        self.assertEqual(locate.valid_layout(by_element, [2, 2, 4], 2, 3), wanted)
        self.assertEqual(locate.valid_layout(by_slot, [2, 4, 2], 2, 3), wanted)
        scores = [value(g, s, 0) for g in range(2) for s in range(4)]
        self.assertEqual(locate.valid_layout(scores, [2, 1, 4], 2, 3), [0, 30, 100, 130])
        self.assertEqual(locate.valid_layout([1, 2], [1, 2], 1, 3), [1, 2])

    def test_converted_names(self):
        self.assertEqual(locate.reference_name("k_expand_converted_UFIXED_POINT_8"), "k_expand_converted")


if __name__ == "__main__":
    unittest.main()
