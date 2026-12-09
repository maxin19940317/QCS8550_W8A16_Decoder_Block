"""The scene runner reports prefill as unresolved and rejects unpinned inputs before writing."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import run_qnn_reference as runner


class RunnerTest(unittest.TestCase):
    OUTPUT = ROOT / "build" / "qnn-runner-rejected"

    def test_prefill_is_unresolved_and_writes_nothing(self):
        run = subprocess.run([sys.executable, str(ROOT / "tools/fixed/run_qnn_reference.py"), "in", "candidates",
                              str(self.OUTPUT), "--policy", runner.POLICIES[0], "--scene", "prefill"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(run.returncode, 3)
        self.assertIn(b"ENCODING_UNRESOLVED", run.stderr)
        self.assertFalse(self.OUTPUT.exists())

    def test_policy_has_no_default(self):
        run = subprocess.run([sys.executable, str(ROOT / "tools/fixed/run_qnn_reference.py"), "in", "candidates",
                              str(self.OUTPUT), "--scene", "short"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(run.returncode, 2)
        self.assertIn(b"--policy", run.stderr)

    def test_unpinned_input_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "weights.bin").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "manifest"):
                runner.run(Path(tmp), Path(tmp), self.OUTPUT, runner.POLICIES[0], "short")
            self.assertFalse(self.OUTPUT.exists())

    def test_long_prefix_builds_position_zero_with_the_l0_graph(self):
        self.assertEqual(runner.prefix_plan("l0"),
                         [("long_row0", "long_l0_control", "l0", 0, 1),
                          ("long_prefix", "long_stateful", "stateful", 1, 3967)])
        self.assertEqual(runner.run.__defaults__, ("l0", None, False))
        with self.assertRaises(ValueError):
            runner.prefix_plan("other")

    def test_saturation_is_aggregated_per_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "trace.tsv").write_text(
                "position\ttensor\tmin_code\tmax_code\tlow\thigh\tcount\n"
                "0\ta\t0\t1\t0\t0\t4\n1\ta\t0\t1\t2\t1\t4\n2\ta\t0\t1\t1\t0\t4\n")
            runner.summarize_traces([("s", root / "trace.tsv")], root)
            self.assertEqual((root / "summary.tsv").read_text().splitlines()[1], "s\ta\t3\t1\t12\t1")


if __name__ == "__main__":
    unittest.main()
