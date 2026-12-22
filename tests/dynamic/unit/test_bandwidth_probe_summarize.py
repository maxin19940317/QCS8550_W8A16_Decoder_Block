import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "tests/dynamic/probes/bandwidth_probe/summarize.py"


class BandwidthProbeSummaryTest(unittest.TestCase):
    def test_qtimer_window_weights_pmu_resource_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "decode256"
            sysmon = run / "sysmon"
            sysmon.mkdir(parents=True)
            (run / "report.txt").write_text(
                "RESULT block history=256 rows=1 rc=0 ms_per_call=2.98 start=100000000 end=200000000\n"
            )
            header = [
                "Sampling period(ms)", "Raw Timestamp", "AXI_RD_BW_128B", "AXI_WR_BW_128B",
                "QDSP6 clk(MHz)", "Measured BIMC(MHz)", "MPPS", "pCPP", "HVX MPPS", "HMX Active (MCPS)",
            ]
            rows = [
                [100, hex(120000000), 2000, 100, 1000, 800, 100, 2, 20, 10],
                [300, hex(150000000), 4000, 300, 1200, 1000, 200, 3, 40, 60],
                [10000, hex(105000000), 90000, 90000, 9000, 9000, 900, 9, 900, 900],
            ]
            with (sysmon / "post_processed_metrics.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(header)
                writer.writerows(rows)
            with (sysmon / "raw_pmu.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["Raw Timestamp", " Sampling period(ms)", "pcycles", "PMU_0_Num", "PMU_0_Val"])
                writer.writerows([
                    [hex(120000000), 100, 10000000, "0x100", 2500000],
                    [hex(150000000), 300, 30000000, "0x100", 7500000],
                    [hex(105000000), 10000, 90000000, "0x100", 9000000],
                ])

            result = subprocess.run(
                [sys.executable, str(SUMMARY), tmp], check=True, capture_output=True, text=True
            )

        columns = result.stdout.strip().splitlines()
        self.assertEqual(len(columns), 2)
        header, values = columns[0].split("\t"), columns[1].split("\t")
        summary = dict(zip(header, values))
        self.assertEqual(summary["samples"], "2")
        self.assertEqual(summary["window_s"], "0.4")
        self.assertEqual(summary["read_GBps"], "3.50")
        self.assertEqual(summary["write_GBps"], "0.25")
        self.assertEqual(summary["q6_MHz"], "1150")
        self.assertEqual(summary["bus_MHz"], "950")
        self.assertEqual(summary["q6_load_MCPS"], "500.00")
        self.assertEqual(summary["hmx_active_MCPS"], "47.50")
        self.assertEqual(summary["hmx_util_pct"], "9.50")
        self.assertEqual(summary["hvx_active_est_MCPS"], "100.00")
        self.assertEqual(summary["hvx_util_pct"], "20.00")
        self.assertEqual(summary["sysmon_hvx_event_id"], "0x100")
        self.assertEqual(summary["sysmon_hvx_active_MCPS"], "25.00")
        self.assertEqual(summary["sysmon_hvx_active_cycles"], "10000000")
        self.assertEqual(summary["pcycles_total"], "40000000")
        self.assertEqual(summary["sysmon_hvx_active_over_pcycles_pct"], "25.00")

    def test_missing_sysmon_event_0x100_is_reported_as_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "decode256"
            sysmon = run / "sysmon"
            sysmon.mkdir(parents=True)
            (run / "report.txt").write_text(
                "RESULT block history=256 rows=1 rc=0 ms_per_call=2.98 start=100000000 end=200000000\n"
            )
            header = [
                "Sampling period(ms)", "Raw Timestamp", "AXI_RD_BW_128B", "AXI_WR_BW_128B",
                "QDSP6 clk(MHz)", "Measured BIMC(MHz)", "MPPS", "pCPP", "HVX MPPS", "HMX Active (MCPS)",
            ]
            with (sysmon / "post_processed_metrics.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(header)
                writer.writerow([100, hex(150000000), 2000, 100, 1000, 800, 100, 2, 20, 10])

            result = subprocess.run(
                [sys.executable, str(SUMMARY), tmp], check=True, capture_output=True, text=True
            )

        columns = result.stdout.strip().splitlines()
        header, values = columns[0].split("\t"), columns[1].split("\t")
        summary = dict(zip(header, values))
        self.assertEqual(summary["sysmon_hvx_event_id"], "NA")
        self.assertEqual(summary["sysmon_hvx_active_MCPS"], "NA")
        self.assertEqual(summary["sysmon_hvx_active_over_pcycles_pct"], "NA")
