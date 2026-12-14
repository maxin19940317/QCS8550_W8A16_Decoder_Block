"""The T512 softmax evidence replay must fail closed under Python optimization."""
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
REPLAY = ROOT / "tests/fixed/probes/t512_softmax/replay.py"
HEADS = 14
ROWS = 512
ENTRIES = HEADS * ROWS * (ROWS + 1) // 2


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_bytes(members):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


class T512SoftmaxEvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        (self.work / "artifacts").mkdir()
        (self.work / "contracts/dynamic").mkdir(parents=True)
        self.archive = self.work / "fixed-t512-softmax-g1-20261214.tar.gz"
        self.graph_archive = self.work / "q3-prefill-device-smoke-20261211.tar.gz"

        self.device = {
            "serial_sha256": "1" * 64,
            "product": "kalama",
            "fingerprint": "qti/kalama/test",
            "arch": "aarch64",
        }
        (self.work / "contracts/dynamic/acceptance.json").write_text(
            json.dumps({"device": self.device})
        )
        self.graph_archive.write_bytes(archive_bytes({"identity/prefill-build.txt": b""}))

    def evidence_members(self):
        library = b"g1-softmax-library"
        generator = b"generator"
        reference = b"reference"
        probability = b"\0\0" * ENTRIES
        fixture = (
            struct.pack("<4sIII", b"Q3SM", ENTRIES, HEADS, ROWS)
            + b"\0" * (ENTRIES * 2 + HEADS * ROWS * ROWS * 2)
            + probability
            + b"\0" * (HEADS * ROWS * ROWS * 2 - len(probability))
        )
        inputs = "{}  libg1softmax.so\n{}  scores.bin\n".format(
            digest(library), digest(fixture)
        ).encode()
        report = []
        for arm in ("scalar", "hvx"):
            for rep in range(6):
                report.append(
                    f"{arm} rep={rep} ticks=19200 different=0 max_code=0"
                )
        report.append("FIXED_T512_SOFTMAX status=0")
        metadata = {
            "hidden_sha256": "2" * 64,
            "archive_sha256": digest(self.graph_archive.read_bytes()),
            "graph": {},
            "generator_sha256": digest(generator),
            "reference_sha256": digest(reference),
            "fixture_sha256": digest(fixture),
            "entries": ENTRIES,
            "visible_scores": ENTRIES,
        }
        return {
            "device/serial.sha256": (self.device["serial_sha256"] + "\n").encode(),
            "device/device.txt": ("\n".join(self.device[k] for k in ("product", "fingerprint", "arch")) + "\n").encode(),
            "device/inputs.sha256": inputs,
            "device/device-inputs.sha256": inputs,
            "device/libg1softmax.so": library,
            "device/build-identity.txt": b"source_commit test\n",
            "device/fixture-identity.json": json.dumps(metadata).encode(),
            "device/probability.u16": probability,
            "device/report.txt": ("\n".join(report) + "\n").encode(),
            "scores.bin": fixture,
            "sources/tests/fixed/probes/t512_softmax/prepare.py": generator,
            "sources/tools/fixed/run_qnn_prefill_candidate.py": reference,
        }

    def write_evidence(self, mutate=None, bind_archive=True):
        members = self.evidence_members()
        if mutate is not None:
            mutate(members)
        self.archive.write_bytes(archive_bytes(members))
        archive_hash = digest(self.archive.read_bytes())
        if not bind_archive:
            archive_hash = "0" * 64
        metadata = json.loads(members["device/fixture-identity.json"])
        manifest = {
            "source/" + self.archive.name: archive_hash,
            "qnn-evidence/" + self.graph_archive.name: digest(self.graph_archive.read_bytes()),
            "hidden_short.f32": metadata["hidden_sha256"],
        }
        (self.work / "artifacts/manifest.sha256").write_text(
            "".join(f"{value}  {name}\n" for name, value in manifest.items())
        )

    def assert_optimized_replay_rejects(self, mutate=None, bind_archive=True):
        self.write_evidence(mutate, bind_archive)
        result = subprocess.run(
            [sys.executable, "-O", str(REPLAY), str(self.archive)],
            cwd=self.work,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_valid_replay_keeps_recomputed_counts_and_timings(self):
        self.write_evidence()
        result = subprocess.run(
            [sys.executable, "-O", str(REPLAY), str(self.archive)],
            cwd=self.work,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "scalar ms p50/min/max 1.0 1.0 1.0",
                "hvx ms p50/min/max 1.0 1.0 1.0",
                "probability codes equal to independent CPU reference: 1838592",
            ],
        )

    def test_optimized_replay_rejects_changed_archive_sha(self):
        self.assert_optimized_replay_rejects(bind_archive=False)

    def test_optimized_replay_rejects_changed_device_identity(self):
        def mutate(members):
            members["device/serial.sha256"] = ("9" * 64 + "\n").encode()

        self.assert_optimized_replay_rejects(mutate)

    def test_optimized_replay_rejects_changed_sample(self):
        def mutate(members):
            members["device/report.txt"] = members["device/report.txt"].replace(
                b"hvx rep=3 ticks=19200 different=0 max_code=0",
                b"hvx rep=3 ticks=19200 different=1 max_code=1",
            )

        self.assert_optimized_replay_rejects(mutate)

    def test_optimized_replay_rejects_changed_probability(self):
        def mutate(members):
            probability = bytearray(members["device/probability.u16"])
            probability[-1] = 1
            members["device/probability.u16"] = bytes(probability)

        self.assert_optimized_replay_rejects(mutate)


if __name__ == "__main__":
    unittest.main()
