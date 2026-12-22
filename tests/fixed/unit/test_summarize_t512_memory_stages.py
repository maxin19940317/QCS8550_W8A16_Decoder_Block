import unittest

from summarize_t512_memory_stages import HZ, STAGES, summarize


def fixture():
    step = {"rep": "0", "L": "0", "T": "512", "start_ns": "1000000000",
            "end_ns": "2000000000", "transport": "0", "status": "0", "magic": "1463239217",
            "backend": "2", "workers": "4", "length": "512", "ok": "1"}
    rows = []
    for tile in range(8):
        for index, stage in enumerate(STAGES):
            start = HZ + (tile * 4 + index) * 40000
            counts = ("1", "2", "3") if stage in ("qk", "av") else ("0", "0", "0")
            rows.append(dict(rep="0", tile=str(tile), stage=stage, start_tick=str(start),
                             end_tick=str(start + 30000),
                             **dict(zip(("activation_write", "weight_write", "readback"), counts))))
    return [step], rows


class StageSummaryTest(unittest.TestCase):
    def test_only_complete_sample_windows_are_used(self):
        steps, rows = fixture()
        samples = [(HZ + 19200, (19200, (10., 20., 30., 40.))),
                   (HZ + 35000, (19200, (90., 90., 90., 90.)))]
        result = summarize(samples, steps, rows, (0, 0), (3000000000, 0))
        self.assertEqual(len(result), 32)
        self.assertEqual(result[0]["sample_count"], 1)
        self.assertAlmostEqual(result[0]["sampled_fraction"], 19200 / 30000)
        self.assertEqual(result[0]["read_MBps_sampled"], 10.)
        self.assertIsNone(result[1]["read_MBps_sampled"])

    def test_rejects_missing_or_overlapping_stage(self):
        steps, rows = fixture()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize([], steps, rows[:-1], (0, 0), (3000000000, 0))
        rows[1]["start_tick"] = rows[0]["start_tick"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            summarize([], steps, rows, (0, 0), (3000000000, 0))


if __name__ == "__main__":
    unittest.main()
