"""The report tables use the ordinary median, as tools/common/summarize.py does."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import analyze_qnn_reference as analyze


class StatsTest(unittest.TestCase):
    def test_even_count_takes_the_mean_of_the_middle_pair(self):
        self.assertEqual(analyze.stats([4.0, 1.0, 3.0, 2.0], 10), "2.5000e+00\t4.0000e+00\t10")


if __name__ == "__main__":
    unittest.main()
