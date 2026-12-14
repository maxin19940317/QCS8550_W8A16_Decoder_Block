"""Fail-closed replay tests for the cropped T512 G2 microprobe evidence."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
REPLAY = ROOT / "tools/fixed/replay_t512_g2.py"
SCOPE = "cropped 128x32, one 64-row tile G2 microprobe"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashes(entries):
    return "".join("{}  {}\n".format(digest(data), name) for name, data in sorted(entries.items())).encode()


def archive_bytes(members):
    payload = dict(members)
    payload["archive-manifest.sha256"] = hashes(payload)
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, data in sorted(payload.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


class T512G2EvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="t512-g2-evidence-")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.archive = self.work / "fixed-t512-g2-device.tar.gz"
        self.manifest = self.work / "manifest.sha256"
        self.contract = self.work / "acceptance.json"
        self.device = {"product": "kalama", "fingerprint": "qti/kalama/test", "arch": "aarch64",
                       "serial_sha256": "1" * 64}
        self.contract.write_text(json.dumps({"device": self.device}))

    def members(self):
        fixture_files = {"q.input.u16": b"input", "q.expected.i64": b"sum", "q.expected.u16": b"code"}
        fixture_identity = json.dumps({"scope": SCOPE,
            "products": {name: digest(data) for name, data in fixture_files.items()}}, sort_keys=True).encode()
        source = {
            "tests/fixed/probes/t512_g2/probe.c": b"probe source",
            "tests/fixed/probes/t512_g2/run_device.sh": b"runner source",
            "tools/fixed/replay_t512_g2.py": REPLAY.read_bytes() if REPLAY.exists() else b"missing replay",
        }
        library = b"probe library"
        inputs = {"libfixed_t512_g2.so": library, **fixture_files}
        commit = "2" * 40
        build = ["source_commit " + commit, "source_dirty clean",
                 "scope " + SCOPE,
                 "dsp_flags -mcpu=hexagonv73 -DFIXED_PREFILL_HMX_PROBE_CROP"]
        build += ["{}  {}".format(digest(data), name) for name, data in source.items()]
        report = []
        for arm, workers in (("A", 1), ("B", 4)):
            report.append("arm={} workers={} phase=warmup rep=0 ticks=200 sum_bad=0 code_bad=0 swiglu_bad=0".format(
                arm, workers))
            for rep in range(5):
                report.append("arm={} workers={} phase=measured rep={} ticks={} sum_bad=0 code_bad=0 swiglu_bad=0".format(
                    arm, workers, rep, 19200 * (workers + rep + 1)))
            report.append("FIXED_T512_G2_MICROPROBE arm={} workers={} status=0 checks_per_pass=32768 verified_passes=6 measured_passes=5".format(
                arm, workers))
        report += ["scope=" + SCOPE, "FIXED_T512_G2_MICROPROBE status=0"]
        metadata = {"scope": SCOPE, "source_commit": commit, "source_dirty": "clean",
                    "target": "hexagonv73", "fixture_identity_sha256": digest(fixture_identity)}
        members = {
            "metadata.json": (json.dumps(metadata, sort_keys=True) + "\n").encode(),
            "identity/device.txt": ("\n".join(self.device[k] for k in ("product", "fingerprint", "arch")) + "\n").encode(),
            "identity/serial.sha256": (self.device["serial_sha256"] + "\n").encode(),
            "identity/soc.txt": b"ro.soc.model=QCS8550\nro.board.platform=kalama\n",
            "identity/cdsp-firmware.txt": (b"domain=cdsp:3\ntarget=hexagonv73\n"
                b"ro.vendor.build.fingerprint=fake-value\nro.bootimage.build.fingerprint=fake-value\n"
                b"gsm.version.baseband=fake-value\nro.build.version.incremental=fake-value\n"
                b"ro.build.version.security_patch=fake-value\nuname=Linux fake 5.15 aarch64\n"
                b"/sys/devices/soc0/soc_id=fake-soc-value\n"
                b"/sys/devices/soc0/machine=fake-soc-value\n"
                b"/sys/devices/soc0/family=fake-soc-value\n"
                b"firmware_listing=-rw-r--r-- root root 4096 cdsp.mbn\ncollection_status=complete\n"),
            "identity/toolchain.txt": b"Hexagon Clang version 19.0.07\n",
            "identity/toolchain.sha256": (digest(b"clang") + "  hexagon-clang.exe\n" +
                                               digest(b"header") + "  hexkl_micro.h\n" +
                                               digest(b"hexkl") + "  libhexkl_micro.a\n").encode(),
            "identity/inputs.sha256": hashes(inputs),
            "identity/device-inputs.sha256": hashes(inputs),
            "build/build-identity.txt": ("\n".join(build) + "\n").encode(),
            "build/libfixed_t512_g2.so": library,
            "fixture/identity.json": fixture_identity,
            "execution/report.txt": ("\n".join(report) + "\n").encode(),
            "execution/summary.tsv": b"arm\tworkers\tp50_ticks\tp50_ms\nA\t1\t76800\t4.000000\nB\t4\t134400\t7.000000\n",
            "execution/command.txt": b"run_main_on_hexagon 3 libfixed_t512_g2.so report.txt fixture\n",
            "execution/console.txt": b"fake CDSP execution completed\n",
        }
        members.update({"source/" + name: data for name, data in source.items()})
        members.update({"fixture/" + name: data for name, data in fixture_files.items()})
        return members, fixture_identity

    def write(self, mutate=None):
        members, fixture_identity = self.members()
        if mutate:
            mutate(members)
        self.archive.write_bytes(archive_bytes(members))
        self.manifest.write_text(
            "{}  source/fixed-t512-g2-cropped-fixture-identity.json\n"
            "{}  source/hexagon-clang-19.0.07.exe\n"
            "{}  source/hexkl-micro.h\n"
            "{}  source/hexkl-micro-v73.a\n".format(
                digest(fixture_identity), digest(b"clang"), digest(b"header"), digest(b"hexkl")))

    def run_replay(self, optimized=True):
        command = [sys.executable]
        if optimized:
            command.append("-O")
        command += [str(REPLAY), "--manifest", str(self.manifest), "--contract", str(self.contract),
                    str(self.archive)]
        return subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def assert_rejected(self, mutate):
        self.write(mutate)
        result = self.run_replay()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_valid_archive_replays_under_python_optimization(self):
        self.write()
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(SCOPE, result.stdout)
        self.assertIn(digest(self.archive.read_bytes()), result.stdout)

    def test_synchronized_fixture_and_identity_tamper_is_rejected(self):
        def mutate(members):
            members["fixture/q.input.u16"] = b"changed"
            identity = json.loads(members["fixture/identity.json"])
            identity["products"]["q.input.u16"] = digest(b"changed")
            members["fixture/identity.json"] = json.dumps(identity, sort_keys=True).encode()
        self.assert_rejected(mutate)

    def test_missing_device_identity_is_rejected(self):
        self.assert_rejected(lambda members: members.pop("identity/soc.txt"))

    def test_unreadable_firmware_identity_is_rejected(self):
        def mutate(members):
            members["identity/cdsp-firmware.txt"] = members["identity/cdsp-firmware.txt"].replace(
                b"firmware_listing=-rw-r--r-- root root 4096 cdsp.mbn",
                b"firmware_listing=unreadable:1")
        self.assert_rejected(mutate)

    def test_partial_firmware_identity_is_rejected(self):
        def mutate(members):
            members["identity/cdsp-firmware.txt"] = members["identity/cdsp-firmware.txt"].replace(
                b"collection_status=complete", b"collection_status=partial")
        self.assert_rejected(mutate)

    def test_toolchain_mismatch_is_rejected(self):
        def mutate(members):
            members["identity/toolchain.sha256"] = members["identity/toolchain.sha256"].replace(
                digest(b"clang").encode(), digest(b"other clang").encode())
        self.assert_rejected(mutate)

    def test_one_measured_pass_error_is_rejected(self):
        def mutate(members):
            members["execution/report.txt"] = members["execution/report.txt"].replace(
                b"arm=B workers=4 phase=measured rep=3 ticks=153600 sum_bad=0",
                b"arm=B workers=4 phase=measured rep=3 ticks=153600 sum_bad=1")
        self.assert_rejected(mutate)

    def test_missing_warmup_pass_is_rejected(self):
        def mutate(members):
            members["execution/report.txt"] = members["execution/report.txt"].replace(
                b"arm=A workers=1 phase=warmup rep=0 ticks=200 sum_bad=0 code_bad=0 swiglu_bad=0\n", b"")
        self.assert_rejected(mutate)


if __name__ == "__main__":
    unittest.main()
