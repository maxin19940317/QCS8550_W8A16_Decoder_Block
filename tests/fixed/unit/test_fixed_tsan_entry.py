"""Host TSan 入口的失败门禁回归；不代替真实 TSan 执行。"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
ENTRY = ROOT / "tests/fixed/integration/test_fixed_tsan.sh"


class TSanEntryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsan-entry-test.", dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.out = self.base / "output"
        self.env = dict(os.environ, TSAN_OUT=str(self.out), TSAN_CC="/missing/tsan-cc")

    def run_entry(self):
        result = subprocess.run(["bash", str(ENTRY)], env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=60)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("FIXED_HOST_TSAN PASS", result.stdout)
        return result

    def fake_compiler(self, health_body):
        sdk = self.base / "sdk"
        qaic = sdk / "ipc/fastrpc/qaic/Ubuntu/qaic"
        qaic.parent.mkdir(parents=True)
        qaic.write_text("#!/bin/sh\nexit 99\n")
        qaic.chmod(0o700)
        runtime = self.base / "resource/lib/linux/libclang_rt.tsan-x86_64.a"
        runtime.parent.mkdir(parents=True)
        runtime.write_bytes(b"fake runtime for runner regression only")
        health = self.base / "health"
        health.write_text("#!/bin/bash\n" + health_body)
        health.chmod(0o700)
        compiler = self.base / "compiler"
        compiler.write_text('''#!/bin/bash
set -eu
case "$1" in
  --version) echo fake-test-compiler; exit 0;;
  -print-resource-dir) echo "$FAKE_RESOURCE"; exit 0;;
esac
while (( $# )); do
  if [[ $1 == -o ]]; then cp "$FAKE_HEALTH" "$2"; exit 0; fi
  shift
done
exit 99
''')
        compiler.chmod(0o700)
        self.env.update(TSAN_CC=str(compiler), HEXAGON_SDK_ROOT=str(sdk),
                        FAKE_RESOURCE=str(self.base / "resource"), FAKE_HEALTH=str(health))

    def test_existing_output_is_untouched(self):
        self.out.mkdir()
        marker = self.out / "user-data"
        marker.write_text("keep")
        self.run_entry()
        self.assertEqual(list(self.out.iterdir()), [marker])
        self.assertEqual(marker.read_text(), "keep")

    def test_missing_compiler_is_not_pass(self):
        self.run_entry()
        self.assertNotEqual((self.out / "exit-status.txt").read_text().strip(), "0")

    def test_race_must_be_detected(self):
        self.fake_compiler("exit 0\n")
        self.run_entry()
        self.assertTrue((self.out / "health-race.log").exists())
        self.assertFalse((self.out / "health-mutex.log").exists())

    def test_fatal_exit_66_is_not_race_detection(self):
        self.fake_compiler("echo 'FATAL: ThreadSanitizer: startup failure'\nexit 66\n")
        self.run_entry()
        self.assertFalse((self.out / "health-mutex.log").exists())

    def test_mutex_failure_blocks_repository_tests(self):
        self.fake_compiler('''if [[ $1 == race ]]; then
  echo 'WARNING: ThreadSanitizer: data race'
  exit 66
fi
exit 7
''')
        self.run_entry()
        self.assertEqual((self.out / "exit-status.txt").read_text().strip(), "7")
        self.assertFalse((self.out / "bin/pipeline-128").exists())


if __name__ == "__main__":
    unittest.main()
