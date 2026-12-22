import csv
import tempfile
import unittest
from pathlib import Path

from summarize_t512_sysmon import HZ, calibration, load_samples, summarize


class SummarizeT512SysmonTest(unittest.TestCase):
    def test_partial_samples_and_duplicate_timestamp(self):
        names = ["Raw Timestamp", "Sampling period(ms)", "AXI_RD_BW_128B",
                 "AXI_WR_BW_128B", "QDSP6 clk(MHz)", "Measured BIMC(MHz)"]
        rows = [
            ["0x4b00", "1", "100", "20", "400", "600"],
            ["0x4b00", "1", "100", "20", "400", "600"],
            ["0x9600", "1", "300", "40", "600", "800"],
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            with path.open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(names)
                writer.writerows(rows)
            samples = load_samples(path)
        step = {"rep": "1", "L": "0", "T": "512", "start_ns": "0", "end_ns": "4000000",
                "transport": "0", "status": "0", "magic": "1463239217", "backend": "2",
                "workers": "4", "length": "512", "ok": "1"}
        result = summarize(samples, [step], (0, 0), (5000000, 0))[0]
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["sampled_ms"], 2)
        self.assertEqual(result["sampled_fraction"], 0.5)
        self.assertEqual(result["read_MBps_sampled"], 200)
        self.assertEqual(result["write_MBps_sampled"], 30)

    def test_rejects_bad_calibration_and_drift(self):
        with self.assertRaises(ValueError):
            calibration("before_ns=0 after_ns=1 counter=0 frequency=1")
        with self.assertRaises(ValueError):
            summarize([], [], (0, 0), (1, HZ))

    def test_rejects_unbracketed_call(self):
        step = {"rep": "0", "L": "0", "T": "512", "start_ns": "1", "end_ns": "100"}
        with self.assertRaises(ValueError):
            summarize([], [step], (5, 0), (1000, 0))

    def test_rejects_conflicting_duplicate_samples(self):
        names = ["Raw Timestamp", "Sampling period(ms)", "AXI_RD_BW", "AXI_WR_BW",
                 "QDSP6 clk", "Measured BIMC"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            with path.open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(names)
                writer.writerow(["0x1", "1", "2", "3", "4", "5"])
                writer.writerow(["0x1", "1", "9", "3", "4", "5"])
            with self.assertRaises(ValueError):
                load_samples(path)


if __name__ == "__main__":
    unittest.main()
