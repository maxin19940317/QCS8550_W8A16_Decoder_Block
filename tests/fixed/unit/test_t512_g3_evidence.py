"""Fail-closed replay tests for full-shape fixed T512 G3 attention evidence."""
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
REPLAY = ROOT / "tools/fixed/replay_t512_g3.py"
SCOPE = "full-shape fixed T512 G3 attention chain (8x64-row tiles)"
TIMING = ("production HMX QK -> scale/mask/reorder -> Softmax -> HMX AV, full 8 tiles; "
          "exact comparison and digest excluded")
COUNTS = {"qk_codes": 1838592, "score_codes": 1838592,
          "p16_codes": 1838592, "av_codes": 458752}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashes(entries):
    return "".join("{}  {}\n".format(digest(data), name)
                   for name, data in sorted(entries.items())).encode()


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


class T512G3EvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="t512-g3-evidence-")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.archive = self.work / "fixed-t512-g3-device.tar.gz"
        self.manifest = self.work / "manifest.sha256"
        self.contract = self.work / "acceptance.json"
        self.device = {"product": "kalama", "fingerprint": "qti/kalama/test",
                       "arch": "aarch64", "serial_sha256": "1" * 64}
        self.contract.write_text(json.dumps({"device": self.device}))

    def members(self):
        fixture_files = {"meta.bin": b"meta", "query.u16": b"query", "key.u8": b"key",
                         "key_sum.i32": b"sum", "qk.u16": b"qk", "score.u16": b"score",
                         "probability.u16": b"prob", "value.u8": b"value", "av.u16": b"av"}
        identity = json.dumps({"scope": "manifest-bound deterministic fixed T512 G3 exact-code fixture",
            "products": {name: digest(data) for name, data in fixture_files.items()}},
            sort_keys=True).encode()
        source = {"tests/fixed/probes/t512_g3/run_device.sh": b"runner source",
                  "tools/fixed/replay_t512_g3.py": REPLAY.read_bytes() if REPLAY.exists() else b"missing"}
        libraries = {"libfixed_t512_g3_a.so": b"arm a", "libfixed_t512_g3_b.so": b"arm b"}
        probe = b"generated production G3 probe"
        inputs = {**libraries, **fixture_files}
        commit = "4b99e5185c73e1e006a725f3b494f3c0653014bc"
        build = ["source_commit " + commit, "source_dirty clean", "scope " + SCOPE,
                 "timing_scope " + TIMING,
                 "arm_A_workers 1", "arm_B_workers 4",
                 "dsp_flags -mcpu=hexagonv73 -mhmx -DFIXED_PREFILL_HMX_PROBE_CROP",
                 "arm_A_flags -mcpu=hexagonv73 -mhmx -DFIXED_PREFILL_HMX_PROBE_CROP",
                 "arm_B_flags -mcpu=hexagonv73 -mhmx -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_THREADS"]
        build += ["{}  {}".format(digest(data), name) for name, data in source.items()]
        build.append("{}  build/probe.c".format(digest(probe)))
        report = ["scope=" + SCOPE, "timing_scope=" + TIMING]
        for arm, workers in (("A", 1), ("B", 4)):
            for phase, reps in (("warmup", range(1)), ("measured", range(5))):
                for rep in reps:
                    fields = " ".join("{}={}".format(k, v) for k, v in COUNTS.items())
                    report.append("arm={} workers={} phase={} rep={} ticks={} {} qk_bad=0 score_bad=0 "
                                  "p16_bad=0 av_bad=0 digest={}".format(
                                      arm, workers, phase, rep, 19200 * (workers + rep + 1), fields,
                                      digest((arm + phase + str(rep)).encode())))
            report.append("FIXED_T512_G3_ATTENTION arm={} workers={} status=0 verified_passes=6 "
                          "measured_passes=5".format(arm, workers))
        report.append("FIXED_T512_G3_ATTENTION status=0")
        metadata = {"scope": SCOPE, "timing_scope": TIMING, "source_commit": commit,
                    "source_dirty": "clean", "target": "hexagonv73",
                    "fixture_identity_sha256": digest(identity)}
        members = {
            "metadata.json": (json.dumps(metadata, sort_keys=True) + "\n").encode(),
            "identity/device.txt": ("\n".join(self.device[k] for k in
                                                   ("product", "fingerprint", "arch")) + "\n").encode(),
            "identity/serial.sha256": (self.device["serial_sha256"] + "\n").encode(),
            "identity/soc.txt": b"ro.soc.model=QCS8550\nro.board.platform=kalama\n",
            "identity/cdsp-firmware.txt": (b"domain=cdsp:3\ntarget=hexagonv73\n"
                b"ro.vendor.build.fingerprint=fake\nro.bootimage.build.fingerprint=fake\n"
                b"gsm.version.baseband=fake\nro.build.version.incremental=fake\n"
                b"ro.build.version.security_patch=fake\nuname=Linux fake aarch64\n"
                b"/sys/devices/soc0/soc_id=fake\n/sys/devices/soc0/machine=fake\n"
                b"/sys/devices/soc0/family=fake\nfirmware_listing=cdsp.mbn\ncollection_status=complete\n"),
            "identity/toolchain.txt": b"Hexagon Clang version 19.0.07\n",
            "identity/toolchain.sha256": (digest(b"clang") + "  hexagon-clang.exe\n" +
                digest(b"header") + "  hexkl_micro.h\n" +
                digest(b"hexkl") + "  libhexkl_micro.a\n").encode(),
            "identity/inputs.sha256": hashes(inputs),
            "identity/device-inputs.sha256": hashes(inputs),
            "build/build-identity.txt": ("\n".join(build) + "\n").encode(),
            "build/probe.c": probe,
            "build/libfixed_t512_g3_a.so": libraries["libfixed_t512_g3_a.so"],
            "build/libfixed_t512_g3_b.so": libraries["libfixed_t512_g3_b.so"],
            "fixture/identity.json": identity,
            "execution/report.txt": ("\n".join(report) + "\n").encode(),
            "execution/summary.tsv": (b"arm\tworkers\tp50_ticks\tp50_ms\n"
                                      b"A\t1\t76800\t4.000000\nB\t4\t134400\t7.000000\n"),
            "execution/command.txt": b"run_main_on_hexagon 3 libfixed_t512_g3_a.so\nrun_main_on_hexagon 3 libfixed_t512_g3_b.so\n",
            "execution/console.txt": b"fake CDSP execution completed\n",
        }
        members.update({"source/" + name: data for name, data in source.items()})
        members.update({"fixture/" + name: data for name, data in fixture_files.items()})
        return members, identity

    def write(self, mutate=None):
        members, identity = self.members()
        if mutate:
            mutate(members)
        self.archive.write_bytes(archive_bytes(members))
        self.manifest.write_text(
            "{}  source/fixed-t512-g3-deterministic-identity.json\n"
            "{}  source/hexagon-clang-19.0.07.exe\n"
            "{}  source/hexkl-micro.h\n"
            "{}  source/hexkl-micro-v73.a\n".format(
                digest(identity), digest(b"clang"), digest(b"header"), digest(b"hexkl")))

    def run_replay(self, optimized=True):
        command = [sys.executable] + (["-O"] if optimized else []) + [str(REPLAY),
            "--manifest", str(self.manifest), "--contract", str(self.contract), str(self.archive)]
        return subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)

    def assert_rejected(self, mutate):
        self.write(mutate)
        result = self.run_replay()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_valid_archive_replays_normal_and_optimized(self):
        self.write()
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                result = self.run_replay(optimized)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(SCOPE, result.stdout)

    def test_synchronized_fixture_tamper_is_rejected(self):
        def mutate(members):
            members["fixture/query.u16"] = b"changed"
            identity = json.loads(members["fixture/identity.json"])
            identity["products"]["query.u16"] = digest(b"changed")
            members["fixture/identity.json"] = json.dumps(identity, sort_keys=True).encode()
        self.assert_rejected(mutate)

    def test_missing_identity_is_rejected(self):
        self.assert_rejected(lambda members: members.pop("identity/cdsp-firmware.txt"))

    def test_toolchain_mismatch_is_rejected(self):
        self.assert_rejected(lambda members: members.__setitem__(
            "identity/toolchain.sha256", members["identity/toolchain.sha256"].replace(
                digest(b"clang").encode(), digest(b"other").encode())))

    def test_generated_probe_tamper_is_rejected(self):
        self.assert_rejected(lambda members: members.__setitem__("build/probe.c", b"tampered"))

    def test_worker_build_flags_are_required(self):
        self.assert_rejected(lambda members: members.__setitem__(
            "build/build-identity.txt", members["build/build-identity.txt"].replace(
                b"arm_B_flags -mcpu=hexagonv73 -mhmx -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_THREADS\n",
                b"arm_B_flags -mcpu=hexagonv73 -mhmx -DFIXED_PREFILL_HMX_PROBE_CROP\n")))

    def test_one_measured_pass_error_is_rejected(self):
        self.assert_rejected(lambda members: members.__setitem__(
            "execution/report.txt", members["execution/report.txt"].replace(
                b"arm=B workers=4 phase=measured rep=3 ticks=153600",
                b"arm=B workers=4 phase=measured rep=3 ticks=153600 qk_bad=1", 1)))

    def test_missing_arm_pass_is_rejected(self):
        self.assert_rejected(lambda members: members.__setitem__(
            "execution/report.txt", members["execution/report.txt"].replace(
                b"arm=A workers=1 phase=warmup rep=0", b"arm=A workers=1 phase=missing rep=0", 1)))


if __name__ == "__main__":
    unittest.main()
