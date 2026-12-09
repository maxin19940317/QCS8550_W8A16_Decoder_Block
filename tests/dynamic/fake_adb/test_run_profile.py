"""Exercise attribution runner success and failure handling through a fake adb."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
from run_profile import OUTPUTS
from dynamic.fake_adb.test_run_device import FAKE

PULL = f"""    names = {OUTPUTS!r}[os.environ['DECODER_BLOCK_VARIANT']]
    if case == 'missing-output':
        names.pop(0)
"""


class AttrRunnerTest(unittest.TestCase):
    def test_pass_and_stop_paths(self):
        root = Path(__file__).resolve().parents[3]
        start, end = FAKE.index("    scene = "), FAKE.index("    for name in names:\n        (dst/")
        with tempfile.TemporaryDirectory(prefix="decoder-profile-test-", dir=root / "build") as tmp:
            tmp = Path(tmp)
            fake = tmp / "adb"
            fake.write_text(FAKE[:start] + PULL + FAKE[end:])
            fake.chmod(0o755)
            pair = ("decoder_block_host", "libqcs_decoder_block_skel.so")
            for name in (*pair, "weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32"):
                (tmp / name).write_text(name)
            (tmp / "build-identity.txt").write_text("".join(
                f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in pair))
            (tmp / "device").mkdir()
            for variant, case in [(v, "pass") for v in OUTPUTS] + [("profile", c) for c in ("stopped", "pull-fail", "missing-output", "missing-sentinel")]:
                with self.subTest(case=case, variant=variant):
                    out = tmp / f"{variant}-{case}"
                    run = subprocess.run(
                        [sys.executable, str(root / "tools/dynamic/run_profile.py"),
                         "--adb", str(fake), "--transport", "7", "--build", str(tmp),
                         "--inputs", str(tmp), "--output", str(out), "--variant", variant],
                        capture_output=True, text=True,
                        env=dict(os.environ, DECODER_BLOCK_CASE=case, DECODER_BLOCK_VARIANT=variant, DECODER_BLOCK_FAKE_ROOT=str(tmp / "device")))
                    self.assertEqual(run.returncode == 0, case == "pass", run.stderr)
                    self.assertEqual((out / "completed.txt").exists(), case == "pass")


if __name__ == "__main__":
    unittest.main()
