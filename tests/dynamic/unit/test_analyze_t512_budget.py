import unittest
from pathlib import Path
from unittest import mock

from analyze_t512_budget import (
    ATTENTION_MEASURED, ATTENTION_WITH_SHARED_QKV, PROJECTION, PRE_POST,
    REMAINDER_WITH_SHARED_QKV, REMAINDER_WITHOUT_SHARED_QKV, analyze, summarize_rows,
)


def row(rep, arm=1):
    fields = ("qkv_prep", "qkv_linear", "bias_rope", "qk", "softmax", "av",
              "o", "ffn_prep", "gate_up", "swiglu", "down_quant", "down",
              "commit", "o_quant", "down_residual")
    result = {key: "19200" for key in fields}
    result.update(case="T512", L="0", T="512", rep=str(rep), arm=str(arm), host_ns="30000000")
    return result


class BudgetTest(unittest.TestCase):
    def test_sums_segments_per_sample_before_median(self):
        rows = [row(i) for i in range(7)]
        for rep in range(1, 7):
            rows[rep]["qkv_linear"] = str(rep * 19200)
            rows[rep]["o"] = str((7 - rep) * 19200)
        actual = summarize_rows(rows, 1)
        self.assertEqual(actual["samples"], 6)
        self.assertEqual(actual["projection_p50_ms"], 9.0)
        self.assertEqual(actual["pre_post_p50_ms"], 7.0)
        self.assertEqual(actual["projection_and_pre_post_p50_ms"], 16.0)
        self.assertEqual(actual["projection_and_pre_post_excluding_o_quant_p50_ms"], 15.0)
        self.assertEqual(actual["attention_plus_o_quant_p50_ms"], 4.0)
        self.assertEqual(actual["attention_measured_with_shared_qkv_p50_ms"], 9.5)
        self.assertEqual(actual["remainder_excluding_shared_qkv_p50_ms"], 9.5)
        self.assertEqual(actual["non_attention_p50_ms"], 27.0)
        self.assertEqual(actual["other_p50_ms"], 11.0)

    def test_boundary_assignments_are_disjoint_and_cover_measured_work(self):
        all_fields = set(PROJECTION + PRE_POST + ("qk", "softmax", "av"))
        for attention, remainder in (
                (ATTENTION_MEASURED, REMAINDER_WITH_SHARED_QKV),
                (ATTENTION_WITH_SHARED_QKV, REMAINDER_WITHOUT_SHARED_QKV)):
            self.assertFalse(set(attention) & set(remainder))
            self.assertEqual(set(attention) | set(remainder), all_fields)

    def test_duplicate_or_missing_repetition_rejected(self):
        rows = [row(i) for i in (0, 1, 2, 3, 4, 5, 5)]
        with self.assertRaises(ValueError):
            summarize_rows(rows, 1)

    def test_negative_segment_rejected(self):
        rows = [row(i) for i in range(7)]
        rows[1]["qk"] = "-1"
        with self.assertRaises(ValueError):
            summarize_rows(rows, 1)

    def test_unregistered_archive_is_rejected_before_opening(self):
        with mock.patch("analyze_t512_budget.manifest_group", return_value={}), \
                mock.patch("analyze_t512_budget.digest", return_value="0" * 64), \
                mock.patch("analyze_t512_budget.tarfile.open") as open_archive:
            with self.assertRaisesRegex(ValueError, "source manifest"):
                analyze(Path("not-registered.tar.gz"), 1)
            open_archive.assert_not_called()


if __name__ == "__main__":
    unittest.main()
