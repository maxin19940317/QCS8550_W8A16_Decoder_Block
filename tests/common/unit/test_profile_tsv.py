import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".agents/skills/sm8550-npu-development/scripts/profile_tsv.py"


class ProfileTsvTest(unittest.TestCase):
    def run_profile(self, data, *args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.tsv"
            path.write_text(data, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(path), "--frequency-hz", "1000", *args],
                text=True, capture_output=True,
            )

    def test_kv_length_and_warmup_filter(self):
        data = "rep\tL\tPREP\n0\t0\t999\n1\t0\t10\n2\t0\t20\n1\t512\t100\n"
        result = self.run_profile(data, "--rep-min", "1", "--kv-length", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("# n=2;", result.stdout)
        self.assertIn("PREP\t10.000000\t15.000000\t20.000000\t20.000000", result.stdout)

    def test_kv_length_requires_l_column(self):
        result = self.run_profile("rep\tPREP\n1\t10\n", "--kv-length", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--kv-length requires L column", result.stderr)

    def test_layer_is_not_an_alias_for_kv_length(self):
        result = self.run_profile("rep\tL\tPREP\n1\t0\t10\n", "--layer", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unrecognized arguments: --layer 0", result.stderr)


if __name__ == "__main__":
    unittest.main()
