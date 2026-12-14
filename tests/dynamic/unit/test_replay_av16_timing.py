import unittest

from replay_av16_timing import STAGES, summarize


def row(rep):
    result = dict(case="T512", L="0", T="512", rep=str(rep), host_ns="1000000",
                  qk="100", softmax="0", av="100", o_quant="10")
    result.update({name: "1" for name in STAGES})
    return result


class TimingTest(unittest.TestCase):
    def test_nested_segments_not_added_to_attention(self):
        result = summarize([row(i) for i in range(6)], True)
        self.assertAlmostEqual(result["attention_with_o_quant"], 210 / 19200)
        self.assertAlmostEqual(result["qk_nested_total"], 4 / 19200)
        self.assertAlmostEqual(result["av_nested_total"], 5 / 19200)

    def test_missing_and_overlapping_stages_rejected(self):
        rows = [row(i) for i in range(6)]
        with self.assertRaises(ValueError):
            summarize(rows[:-1], True)
        rows[1]["av16_tail"] = "100"
        with self.assertRaisesRegex(ValueError, "overlap"):
            summarize(rows, True)


if __name__ == "__main__":
    unittest.main()
