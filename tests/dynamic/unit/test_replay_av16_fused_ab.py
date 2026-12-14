import unittest

from replay_av16_fused_ab import profile, timing


class ReplayFusedABTest(unittest.TestCase):
    def test_prefill_timing_excludes_decode(self):
        trace = (b"phase\trep\tL\tT\tstart_ns\tend_ns\ttransport\tstatus\tmagic\tbackend\tworkers\tlength\tok\n"
                 b"measured\t0\t0\t512\t100\t2000100\t0\t0\t1463239217\t2\t4\t512\t1\n"
                 b"next\t0\t512\t1\t2000100\t9000100\t0\t0\t1463239217\t2\t4\t513\t1\n")
        self.assertEqual(timing(trace), 2.0)
        with self.assertRaises(ValueError):
            timing(trace.replace(b"\t513\t1\n", b"\t512\t1\n"))

    def test_profile_sums_each_sample_before_median(self):
        names = ("case", "rep", "L", "T", "host_ns", "qkv_prep", "qkv_linear", "bias_rope", "qk",
                 "softmax", "av", "o_quant", "o", "ffn_prep", "gate_up", "swiglu", "down_quant",
                 "down", "down_residual")
        lines = ["\t".join(names)]
        for rep in range(6):
            values = {name: "0" for name in names}
            values.update(case="T512", rep=str(rep), L="0", T="512", host_ns="1000000",
                          qk=str((rep if rep else 99) * 19200),
                          av=str((6 - rep if rep else 99) * 19200), o_quant="19200")
            lines.append("\t".join(values[name] for name in names))
        result = profile(("\n".join(lines) + "\n").encode())
        self.assertEqual(result["attention_measured_p50_ms"], 7.0)


if __name__ == "__main__":
    unittest.main()
