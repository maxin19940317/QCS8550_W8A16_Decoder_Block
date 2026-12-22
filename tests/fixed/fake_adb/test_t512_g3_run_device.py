"""Fake-adb regression coverage for the full-shape G3 attention runner."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "tests/fixed/probes/t512_g3/run_device.sh"
SCOPE = "full-shape fixed T512 G3 attention chain (8x64-row tiles)"
COUNTS = "qk_codes=1838592 score_codes=1838592 p16_codes=1838592 av_codes=458752"


def digest(data):
    return hashlib.sha256(data).hexdigest()


FAKE_ADB = r'''#!/usr/bin/env python3
import hashlib, os, shutil, sys
from pathlib import Path
if sys.argv[1:3] != ['-t', '7']: raise SystemExit(90)
verb, *args = sys.argv[3:]
root = Path(os.environ['FIXED_G3_FAKE_DEVICE'])
case = os.environ.get('FIXED_G3_FAKE_CASE', 'pass')
def report(arm):
    workers = 1 if arm == 'A' else 4
    lines = []
    for phase, reps in (('warmup', range(1)), ('measured', range(5))):
        for rep in reps:
            bad = 1 if case == 'measurement-error' and arm == 'B' and phase == 'measured' and rep == 3 else 0
            line = (f'arm={arm} workers={workers} phase={phase} rep={rep} ticks={19200*(workers+rep+1)} '
                f'qk_codes=1838592 score_codes=1838592 p16_codes=1838592 av_codes=458752 '
                f'qk_bad={bad} score_bad=0 p16_bad=0 av_bad=0 digest={hashlib.sha256((arm+phase+str(rep)).encode()).hexdigest()}')
            if os.environ.get('FIXED_G3_AV_BLOCK_LUT') == '1':
                line += ' av_batch_rows=14336 av_scalar_rows=0 av_lut_hits=458752 av_lut_misses=0'
                if os.environ.get('FIXED_G3_AV_LUT_WIDE') == '1':
                    line += ' av_lut_half=32768'
            if os.environ.get('FIXED_G3_AV_SYNC_PROFILE') == '1':
                line += ' av_pack_ticks=10 av_hmx_api_ticks=20 av_readback_api_ticks=30 av_hmx_readback_ticks=50 av_requant_ticks=40'
            lines.append(line)
    status = 1 if case == 'measurement-error' and arm == 'B' else 0
    lines.append(f'FIXED_T512_G3_ATTENTION arm={arm} workers={workers} status={status} '
                 f'verified_passes={0 if status else 6} measured_passes={0 if status else 5}')
    (root / f'report-{arm.lower()}.txt').write_text('\n'.join(lines) + '\n')
    return status
if verb == 'get-state': print('device')
elif verb == 'get-serialno': print('FAKESERIAL')
elif verb == 'push':
    destination = Path(args[0]).name if args[1].endswith('/') else Path(args[1]).name
    shutil.copyfile(args[0], root / destination)
elif verb == 'pull': shutil.copyfile(root / Path(args[0]).name, args[1])
elif verb == 'shell':
    cmd = args[0]
    if cmd == 'getprop ro.product.device': print('kalama')
    elif cmd == 'getprop ro.build.fingerprint': print('qti/kalama/test')
    elif cmd == 'uname -m': print('aarch64')
    elif cmd == 'getprop ro.soc.model': print('' if case == 'missing-identity' else 'QCS8550')
    elif cmd == 'getprop ro.soc.manufacturer': print('Qualcomm')
    elif cmd == 'getprop ro.board.platform': print('kalama')
    elif cmd == 'getprop ro.hardware': print('qcom')
    elif cmd.startswith('getprop '): print('' if case == 'missing-firmware' else 'fake-value')
    elif cmd == 'uname -a': print('Linux fake 5.15 aarch64')
    elif cmd.startswith('cat /sys/devices/soc0/'): print('fake-soc-value')
    elif cmd.startswith('found=0; for directory in /vendor/firmware'):
        if case == 'missing-firmware':
            print('permission denied', file=sys.stderr); raise SystemExit(1)
        print('-rw-r--r-- root root 4096 cdsp.mbn')
    elif cmd == 'ps -A -o NAME': print('NAME\ninit')
    elif cmd.startswith('mkdir '): pass
    elif cmd.startswith('rm -rf '): pass
    elif 'sha256sum ' in cmd:
        for name in cmd.partition('sha256sum ')[2].split():
            print(hashlib.sha256((root / name).read_bytes()).hexdigest() + '  ' + name)
    elif 'run_main_on_hexagon' in cmd:
        arm = 'A' if 'g3_a.so' in cmd else 'B'
        report(arm)
    else: raise SystemExit('unknown shell command: ' + cmd)
else: raise SystemExit(91)
'''

FAKE_CLANG = r'''#!/usr/bin/env python3
from pathlib import Path
import sys
if '--version' in sys.argv:
    print('Hexagon Clang version 19.0.07 fake'); raise SystemExit(0)
if '-o' not in sys.argv: raise SystemExit(2)
out = Path(sys.argv[sys.argv.index('-o') + 1]); out.write_bytes(('fake binary ' + out.name).encode())
'''

FAKE_GIT = r'''#!/usr/bin/env python3
import os, sys
if sys.argv[1:] == ['rev-parse', 'HEAD']: print('4b99e5185c73e1e006a725f3b494f3c0653014bc')
elif sys.argv[1:] == ['status', '--porcelain', '--untracked-files=no']:
    if os.environ.get('FIXED_G3_FAKE_DIRTY') == '1': print(' M src/fixed/dsp/fixed_prefill_hmx.c')
else: raise SystemExit(2)
'''


class T512G3RunDeviceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="t512-g3-runner-", dir=ROOT / "build")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.device_root = self.work / "device"
        self.device_root.mkdir()
        self.bin = self.work / "bin"
        self.bin.mkdir()
        for name, text in (("adb", FAKE_ADB), ("git", FAKE_GIT)):
            path = self.bin / name; path.write_text(text); path.chmod(0o755)
        wslpath = self.bin / "wslpath"
        wslpath.write_text("#!/bin/sh\nif [ -n \"$FIXED_G3_FAKE_WSLPATH_LOG\" ]; then printf '%s\\n' \"$2\" >> \"$FIXED_G3_FAKE_WSLPATH_LOG\"; fi\nprintf '%s\\n' \"$2\"\n"); wslpath.chmod(0o755)
        self.sdk = self.work / "sdk"
        tool = self.sdk / "tools/HEXAGON_Tools/19.0.07/Tools/bin"
        tool.mkdir(parents=True)
        clang = tool / "hexagon-clang.exe"; clang.write_text(FAKE_CLANG); clang.chmod(0o755)
        for directory in (self.sdk / "incs", self.sdk / "incs/stddef",
                          self.sdk / "rtos/qurt/computev73/include/qurt",
                          self.sdk / "rtos/qurt/computev73/include/posix"):
            directory.mkdir(parents=True, exist_ok=True)
        self.hexkl = self.work / "hexkl"
        (self.hexkl / "include").mkdir(parents=True)
        (self.hexkl / "include/hexkl_micro.h").write_bytes(b"hexkl header")
        libdir = self.hexkl / "lib/6.6.0.0/hexagon_toolv19_v73"; libdir.mkdir(parents=True)
        (libdir / "libhexkl_micro.a").write_bytes(b"hexkl library")
        self.run_main = self.work / "run-main"
        (self.run_main / "android_aarch64").mkdir(parents=True)
        (self.run_main / "hexagon_toolv19_v73").mkdir()
        (self.run_main / "android_aarch64/run_main_on_hexagon").write_bytes(b"runner")
        (self.run_main / "hexagon_toolv19_v73/librun_main_on_hexagon_skel.so").write_bytes(b"skel")
        self.fixture = self.work / "fixture"; self.fixture.mkdir()
        products = {"meta.bin": b"meta", "query.u16": b"query", "key.u8": b"key",
                    "key_sum.i32": b"sum", "qk.u16": b"qk", "score.u16": b"score",
                    "probability.u16": b"prob", "value.u8": b"value", "av.u16": b"av"}
        for name, data in products.items(): (self.fixture / name).write_bytes(data)
        identity = {"scope": "manifest-bound deterministic fixed T512 G3 exact-code fixture",
                    "products": {name: digest(data) for name, data in products.items()}}
        (self.fixture / "identity.json").write_text(json.dumps(identity, sort_keys=True))
        clang = tool / "hexagon-clang.exe"; header = self.hexkl / "include/hexkl_micro.h"
        library = libdir / "libhexkl_micro.a"
        self.manifest = self.work / "manifest.sha256"
        self.manifest.write_text(
            "{}  source/fixed-t512-g3-deterministic-identity.json\n"
            "{}  source/hexagon-clang-19.0.07.exe\n{}  source/hexkl-micro.h\n"
            "{}  source/hexkl-micro-v73.a\n".format(
                digest((self.fixture / "identity.json").read_bytes()), digest(clang.read_bytes()),
                digest(header.read_bytes()), digest(library.read_bytes())))
        self.contract = self.work / "acceptance.json"
        self.contract.write_text(json.dumps({"device": {"product": "kalama",
            "fingerprint": "qti/kalama/test", "arch": "aarch64",
            "serial_sha256": digest(b"FAKESERIAL")}}))

    def env(self, case="pass", optimize=False):
        clang = self.sdk / "tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang.exe"
        header = self.hexkl / "include/hexkl_micro.h"
        library = self.hexkl / "lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a"
        result = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            ADB=str(self.bin / "adb"), WSLPATH=str(self.bin / "wslpath"),
            FIXED_G3_SDK=str(self.sdk), FIXED_G3_HEXKL=str(self.hexkl),
            FIXED_G3_RUN_MAIN=str(self.run_main), FIXED_G3_MANIFEST=str(self.manifest),
            FIXED_G3_CONTRACT=str(self.contract), FIXED_G3_FAKE_DEVICE=str(self.device_root),
            FIXED_G3_FAKE_CASE=case, FIXED_G3_CLANG_SHA256=digest(clang.read_bytes()),
            FIXED_G3_HEXKL_HEADER_SHA256=digest(header.read_bytes()),
            FIXED_G3_HEXKL_LIBRARY_SHA256=digest(library.read_bytes()),
            FIXED_G3_FAKE_DIRTY="0", FIXED_G3_AV_BLOCK_LUT="0",
            FIXED_G3_AV_LUT_WIDE="0", FIXED_G3_AV_SYNC_PROFILE="0", FIXED_G3_AV_ZP0="0",
            FIXED_G3_ALLOW_DIRTY="0",
            FIXED_G3_FAKE_WSLPATH_LOG=str(self.work / "wslpath.log"))
        if optimize: result["PYTHONOPTIMIZE"] = "1"
        return result

    def invoke(self, name, env=None):
        return subprocess.run(["bash", str(RUNNER), str(self.fixture), str(self.work / name), "7"],
            cwd=ROOT, env=env or self.env(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_python_optimized_fake_device_passes_and_replays(self):
        result = self.invoke("pass", self.env(optimize=True))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FIXED_T512_G3_ATTENTION_DEVICE PASS", result.stdout)

    def test_missing_adb_is_rejected(self):
        env = self.env(); env["ADB"] = str(self.work / "missing-adb")
        self.assertNotEqual(self.invoke("missing-adb", env).returncode, 0)

    def test_dirty_source_requires_explicit_opt_in(self):
        env = self.env(); env["FIXED_G3_FAKE_DIRTY"] = "1"
        result = self.invoke("dirty-rejected", env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tracked source tree is dirty", result.stdout + result.stderr)

    def test_dirty_av_lut_candidate_is_bound_and_replayed(self):
        env = self.env()
        env["FIXED_G3_FAKE_DIRTY"] = "1"
        env["FIXED_G3_ALLOW_DIRTY"] = "1"
        env["FIXED_G3_AV_BLOCK_LUT"] = "1"
        result = self.invoke("dirty-av-lut", env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        replay = json.loads((self.work / "dirty-av-lut/replay.json").read_text())
        self.assertTrue(replay["av_block_lut"])
        self.assertEqual(replay["source_dirty"], "dirty")
        identity = (self.work / "dirty-av-lut/build-identity.txt").read_text()
        self.assertIn("-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT", identity)

    def test_av_sync_profile_is_recorded_and_replayed(self):
        env = self.env()
        env["FIXED_G3_FAKE_DIRTY"] = "1"
        env["FIXED_G3_ALLOW_DIRTY"] = "1"
        env["FIXED_G3_AV_BLOCK_LUT"] = "1"
        env["FIXED_G3_AV_SYNC_PROFILE"] = "1"
        result = self.invoke("av-sync-profile", env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        identity = (self.work / "av-sync-profile/build-identity.txt").read_text()
        self.assertIn("av_sync_profile 1", identity)
        self.assertIn("-DFIXED_G3_AV_SYNC_PROFILE", identity)
        probe = (self.work / "av-sync-profile/probe.c").read_text()
        self.assertIn("av_hmx_readback_ticks", probe)
        report = (self.work / "av-sync-profile/report.txt").read_text()
        self.assertIn("av_hmx_api_ticks=20 av_readback_api_ticks=30 av_hmx_readback_ticks=50", report)
        metadata = json.loads((self.work / "av-sync-profile/evidence-stage/metadata.json").read_text())
        self.assertTrue(metadata["av_sync_profile"])

    def test_wide_av_lut_is_bound_and_replayed(self):
        env = self.env()
        env["FIXED_G3_FAKE_DIRTY"] = "1"
        env["FIXED_G3_ALLOW_DIRTY"] = "1"
        env["FIXED_G3_AV_BLOCK_LUT"] = "1"
        env["FIXED_G3_AV_LUT_WIDE"] = "1"
        result = self.invoke("wide-av-lut", env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        replay = json.loads((self.work / "wide-av-lut/replay.json").read_text())
        self.assertTrue(replay["av_block_lut"])
        self.assertTrue(replay["av_lut_wide"])
        identity = (self.work / "wide-av-lut/build-identity.txt").read_text()
        self.assertIn("av_lut_wide 1", identity)
        self.assertIn("-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE", identity)

    def test_av_zero_offset_is_bound_and_requires_lut(self):
        env = self.env()
        env["FIXED_G3_AV_ZP0"] = "1"
        result = self.invoke("zp0-without-lut", env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires FIXED_G3_AV_BLOCK_LUT", result.stderr)
        env["FIXED_G3_AV_BLOCK_LUT"] = "1"
        result = self.invoke("zp0-with-lut", env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        identity = (self.work / "zp0-with-lut/build-identity.txt").read_text()
        self.assertIn("-DDECODER_BLOCK_FIXED_T512_AV_ZP0", identity)
        metadata = json.loads((self.work / "zp0-with-lut/evidence-stage/metadata.json").read_text())
        self.assertTrue(metadata["av_zp0"])

    def test_linux_adb_uses_posix_paths(self):
        result = self.invoke("linux-adb-paths")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        converted = (self.work / "wslpath.log").read_text().splitlines()
        self.assertFalse(any("run_main_on_hexagon" in path or
                             "librun_main_on_hexagon_skel.so" in path
                             for path in converted))
        for arm in ("a", "b"):
            self.assertEqual(sum("libfixed_t512_g3_{}.so".format(arm) in path
                                 for path in converted), 1)

    def test_missing_soc_identity_is_rejected(self):
        self.assertNotEqual(self.invoke("missing-identity", self.env("missing-identity")).returncode, 0)

    def test_unreadable_cdsp_firmware_identity_is_rejected(self):
        result = self.invoke("missing-firmware", self.env("missing-firmware"))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CDSP/firmware identity unreadable", result.stdout + result.stderr)

    def test_synchronized_fixture_tamper_is_rejected(self):
        (self.fixture / "query.u16").write_bytes(b"changed")
        identity = json.loads((self.fixture / "identity.json").read_text())
        identity["products"]["query.u16"] = digest(b"changed")
        (self.fixture / "identity.json").write_text(json.dumps(identity, sort_keys=True))
        self.assertNotEqual(self.invoke("tamper").returncode, 0)

    def test_toolchain_binary_mismatch_is_rejected(self):
        env = self.env(); env["FIXED_G3_CLANG_SHA256"] = "0" * 64
        self.assertNotEqual(self.invoke("toolchain", env).returncode, 0)

    def test_toolchain_version_mismatch_is_rejected(self):
        clang = self.sdk / "tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang.exe"
        clang.write_text(FAKE_CLANG.replace("19.0.07", "18.0.00"))
        env = self.env(); env["FIXED_G3_CLANG_SHA256"] = digest(clang.read_bytes())
        lines = self.manifest.read_text().splitlines()
        lines[1] = "{}  source/hexagon-clang-19.0.07.exe".format(digest(clang.read_bytes()))
        self.manifest.write_text("\n".join(lines) + "\n")
        self.assertNotEqual(self.invoke("toolchain-version", env).returncode, 0)

    def test_one_measured_error_is_rejected_and_not_summarized(self):
        result = self.invoke("measurement", self.env("measurement-error"))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FIXED_T512_G3_ATTENTION status=1", result.stdout)
        self.assertIn("FIXED_T512_G3_ATTENTION_DEVICE FAIL", result.stderr)
        self.assertNotIn("FIXED_T512_G3_ATTENTION status=0", result.stdout)
        self.assertFalse((self.work / "measurement/summary.tsv").exists())


if __name__ == "__main__":
    unittest.main()
