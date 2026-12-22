from pathlib import Path
import unittest

from summarize_t512_projection_detail import summarize


ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "build/t512-review-hmx-abcd-20261217/report.txt"


class ProjectionDetailSummaryTest(unittest.TestCase):
    @unittest.skipUnless(REPORT.is_file(), "local device evidence is not present")
    def test_current_detail_report(self):
        result = summarize(REPORT)
        self.assertLess(result["ffn"]["A"]["p50_ms"], 10)
        self.assertLess(result["ffn"]["B"]["p50_ms"], 15)
        self.assertGreater(result["ffn"]["C"]["p50_ms"], 1000)
        self.assertGreater(result["ffn"]["D"]["p50_ms"], result["ffn"]["C"]["p50_ms"])

    def test_rejects_incomplete_report(self):
        path = Path(self._testMethodName)
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        path.write_text("FULL_PROJECT_PROBE status=0\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(path)


if __name__ == "__main__":
    unittest.main()
