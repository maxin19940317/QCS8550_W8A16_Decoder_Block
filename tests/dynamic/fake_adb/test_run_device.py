"""Exercise output and failure handling through a fake adb process."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "tools" / d) for d in ("common", "dynamic", "fixed")]
import summarize

FAKE = """#!/usr/bin/env python3
import hashlib, os, shutil, sys
from pathlib import Path
assert sys.argv[1:3] == ['-t', '7']
verb, *args = sys.argv[3:]
case = os.environ['DECODER_BLOCK_CASE']
root = Path(os.environ['DECODER_BLOCK_FAKE_ROOT'])
if verb == 'get-serialno':
    print('FAKESERIAL')
elif verb == 'push':
    shutil.copyfile(args[0], root / Path(args[1]).name)
elif verb == 'shell':
    cmd = args[0]
    if 'getprop' in cmd:
        print('kalama\\nfake/test\\naarch64')
    elif 'sha256sum ' in cmd:
        for name in cmd.partition('sha256sum ')[2].split():
            print(hashlib.sha256((root/name).read_bytes()).hexdigest(), name)
    elif 'timeout ' in cmd:
        if case != 'missing-sentinel':
            print('DECODER_BLOCK_RC=9' if case == 'stopped' else 'DECODER_BLOCK_RC=0')
        if case == 'stopped':
            sys.exit(9)
    elif 'thermal_zone' in cmd:
        if case == 'env-fail':
            print('error: device offline', file=sys.stderr)
            sys.exit(1)
        print('/sys/class/thermal/thermal_zone0 fake 30000')
        print('/sys/devices/system/cpu/cpufreq/policy0 walt 300000 300000 2016000')
    elif cmd.startswith('rm -rf '):
        if case == 'cleanup-fail':
            sys.exit(12)
        (root/'cleaned').write_text('yes')
elif verb == 'pull':
    if case == 'pull-fail':
        sys.exit(8)
    dst = Path(args[1])
    dst.mkdir()
    scene = Path(args[0]).name
    names = ['steps.tsv', 'rep0.y.f32', 'rep0.k.f32', 'rep0.v.f32']
    if scene == 'long':
        names += ['rep0.initial_k.f32', 'rep0.initial_v.f32']
    if scene == 'prefill':
        names += ['rep0.next_y.f32']
    if case == 'missing-output':
        names.remove('steps.tsv')
    for name in names:
        (dst/name).write_text('fake')
else:
    sys.exit(99)
"""


class RunnerTest(unittest.TestCase):
    def test_smoke_and_stop_paths(self):
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory(prefix="decoder-runner-test-", dir=root / "build") as tmp:
            tmp = Path(tmp)
            fake = tmp / "adb"
            fake.write_text(FAKE)
            fake.chmod(0o755)
            host, skel = "decoder_block_host", "libqcs_decoder_block_skel.so"
            names = (host, skel, "weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")
            for name in names:
                (tmp / name).write_text(name)
            (tmp / "build-identity.txt").write_text("".join(
                f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in (host, skel)))
            fake_root = tmp / "device"
            fake_root.mkdir()
            for case in ("pass", "env-fail", "cleanup-fail", "stopped", "pull-fail", "missing-output", "missing-sentinel"):
                with self.subTest(case=case):
                    (fake_root / "cleaned").unlink(missing_ok=True)
                    out = tmp / case
                    cmd = [sys.executable, str(root / "tools/common/run_device.py"),
                           "--adb", str(fake), "--transport", "7", "--build", str(tmp),
                           "--inputs", str(tmp), "--output", str(out), "--mode", "smoke"]
                    run = subprocess.run(cmd, capture_output=True, text=True,
                                         env=dict(os.environ, DECODER_BLOCK_CASE=case, DECODER_BLOCK_FAKE_ROOT=str(fake_root)))
                    # A failed environment reading does not stop collection; the judge rejects it.
                    collected = case in ("pass", "env-fail")
                    self.assertEqual(run.returncode == 0, collected, run.stderr)
                    self.assertEqual((out / "completed.txt").exists(), collected)
                    self.assertTrue((out / "short/console.txt").exists())
                    self.assertEqual((out / "env-after.txt").exists(), collected or case == "cleanup-fail")
                    self.assertEqual((out / "long").exists(), collected or case == "cleanup-fail")
                    self.assertEqual((fake_root / "cleaned").exists(), collected)
                    self.assertEqual((out / "serial.sha256").read_text().strip(),
                                     hashlib.sha256(b"FAKESERIAL").hexdigest())
                    if collected:
                        contract = {"environment": {"records": ["env-before.txt", "env-after.txt"]}}
                        if case == "pass":
                            summarize.check_environment(out, contract)
                        else:
                            with self.assertRaisesRegex(ValueError, "collection failed"):
                                summarize.check_environment(out, contract)


if __name__ == "__main__":
    unittest.main()
