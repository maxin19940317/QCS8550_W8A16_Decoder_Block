import math
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "dynamic"))

import analyze_fp16_attention_probe as analyze


REPORT = """\
FP16_ATTN_PROBE fp16_rate=256 reps=5 qk_tiles=3808 av_tiles=7616 av_groups=896
CASE qk_random inner_tiles=2 nonfinite=0 input_max_abs=0.001 input_rel_l2=0.0002 acc_max_abs=0.002 acc_rel_l2=0.0003 us pack=0.8 layout=0.4 matmul=0.5 readback=0.3 complete=1.0 unpack=0.2 total=2.2
CASE qk_cancel inner_tiles=2 nonfinite=0 input_max_abs=0.002 input_rel_l2=0.0004 acc_max_abs=0.004 acc_rel_l2=0.0006 us pack=0.9 layout=0.5 matmul=0.6 readback=0.4 complete=1.1 unpack=0.2 total=2.6
CASE av_random inner_tiles=1 nonfinite=0 input_max_abs=0.001 input_rel_l2=0.0002 acc_max_abs=0.002 acc_rel_l2=0.0004 us pack=0.7 layout=0.4 matmul=0.4 readback=0.3 complete=0.9 unpack=0.2 total=2.0
CASE av_peaked inner_tiles=1 nonfinite=0 input_max_abs=0.001 input_rel_l2=0.0001 acc_max_abs=0.001 acc_rel_l2=0.0002 us pack=0.7 layout=0.4 matmul=0.3 readback=0.3 complete=0.8 unpack=0.2 total=1.9
CASE av_long_random inner_tiles=16 nonfinite=0 input_max_abs=0.002 input_rel_l2=0.0003 acc_max_abs=0.006 acc_rel_l2=0.0012 us pack=9.0 layout=5.0 matmul=3.0 readback=0.3 complete=3.9 unpack=0.2 total=14.5
CASE av_long_peaked inner_tiles=16 nonfinite=0 input_max_abs=0.002 input_rel_l2=0.0003 acc_max_abs=0.005 acc_rel_l2=0.0010 us pack=9.0 layout=5.0 matmul=2.9 readback=0.3 complete=3.8 unpack=0.2 total=14.4
FP16_ATTN_PROBE cases=6 failed=0 setup=0 unlock=0
"""


class Fp16AttentionProbeAnalysisTest(unittest.TestCase):
    def parse(self, text=REPORT):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            path.write_text(text)
            return analyze.analyze(path)

    def test_recomputes_t512_matmul_lower_bound_from_worst_case_medians(self):
        result = self.parse()
        self.assertEqual(result["qk_tiles"], 3808)
        self.assertEqual(result["av_tiles"], 7616)
        expected = 3808 * 1.1 + 896 * 0.9 + (7616 - 896) * ((3.9 - 0.9) / 15)
        self.assertTrue(math.isclose(result["projected_compute_us"], expected))
        self.assertTrue(result["eligible_for_block_ab"])

    def test_summary_counts_and_required_cases_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "required cases"):
            self.parse(REPORT.replace("CASE av_peaked", "CASE av_other"))
        with self.assertRaisesRegex(ValueError, "summary"):
            self.parse(REPORT.replace("cases=6 failed=0", "cases=6 failed=1"))

    def test_nonfinite_or_compute_lower_bound_over_budget_blocks_ab(self):
        result = self.parse(REPORT.replace("qk_random inner_tiles=2 nonfinite=0",
                                           "qk_random inner_tiles=2 nonfinite=1"))
        self.assertFalse(result["eligible_for_block_ab"])
        result = self.parse(REPORT.replace("complete=1.1", "complete=2.7"))
        self.assertGreater(result["projected_compute_us"], 11000.0)
        self.assertFalse(result["eligible_for_block_ab"])

    def test_zero_completion_time_is_rejected_as_unsynchronized(self):
        with self.assertRaisesRegex(ValueError, "completion"):
            self.parse(REPORT.replace("complete=1.0", "complete=0.0"))

    def test_malformed_or_nonfinite_metrics_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing metric"):
            self.parse(REPORT.replace(" acc_rel_l2=0.0003", ""))
        with self.assertRaisesRegex(ValueError, "finite"):
            self.parse(REPORT.replace("input_max_abs=0.001", "input_max_abs=nan", 1))

    def test_probe_sources_pin_the_explicit_fp16_contract(self):
        probe = ROOT / "tests/dynamic/probes/fp16_attention_probe/probe.c"
        sim = ROOT / "tests/dynamic/probes/fp16_attention_probe/run_sim.sh"
        device = ROOT / "tests/dynamic/probes/fp16_attention_probe/run_device.sh"
        for path in (probe, sim, device):
            self.assertTrue(path.is_file(), path)
        source = probe.read_text()
        for token in (
            "hexkl_micro_hmx_setup_acc_read_f16", "hexkl_micro_hmx_acc_clear_f16",
            "hexkl_micro_hmx_mm_f16", "hexkl_micro_hmx_acc_read_f16",
            "hexkl_micro_hmx_ah_to_rm_f16", "qk_random", "qk_cancel",
            "av_random", "av_peaked", "FP16_ATTN_PROBE_MUT",
            "av_long_random", "av_long_peaked",
        ):
            self.assertIn(token, source)
        self.assertIn("sha256sum --quiet -c", sim.read_text())
        self.assertIn("FP16_ATTN_PROBE_MUT", sim.read_text())
        self.assertIn("analyze_fp16_attention_probe.py", device.read_text())

    def test_rejected_candidate_is_not_a_production_arm(self):
        header = (ROOT / "src/common/decoder_block.h").read_text()
        linear_header = (ROOT / "src/dynamic/dsp/linear_hmx.h").read_text()
        linear = (ROOT / "src/dynamic/dsp/linear_hmx.c").read_text()
        block = (ROOT / "src/dynamic/dsp/decoder_block.c").read_text()
        host = (ROOT / "src/dynamic/host/profile.c").read_text()
        runner = (ROOT / "tools/dynamic/run_profile.py").read_text()
        self.assertNotIn("DECODER_BLOCK_T512_ATTN_HMX_FP16", header)
        self.assertNotIn("decoder_hmx_attention_f16", linear_header)
        self.assertNotIn("decoder_hmx_attention_f16", linear)
        self.assertIn("hexkl_micro_hmx_setup_acc_read_int32", linear)
        self.assertNotIn("decoder_hmx_attention_f16", block)
        self.assertNotIn("DECODER_BLOCK_T512_ATTN_HMX_FP16", host)
        self.assertIn("DECODER_BLOCK_T512_ATTN_OCT", header)
        self.assertIn('"t512-attn-ab": 5', runner)


if __name__ == "__main__":
    unittest.main()
