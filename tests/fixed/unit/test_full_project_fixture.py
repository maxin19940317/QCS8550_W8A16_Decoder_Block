import importlib.util
import io
from pathlib import Path
import struct
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "full_project_fixture", ROOT / "tests/fixed/probes/t512_g2/full_project_fixture.py"
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class FullProjectFixtureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "build").mkdir()
        self.reference = self.root / "reference"
        self.reference.mkdir()
        identity = b'{"reference":"test"}\n'
        (self.reference / "identity.json").write_bytes(identity)
        self.archive = self.root / "reference.tar.gz"
        with tarfile.open(self.archive, "w:gz") as archive:
            member = tarfile.TarInfo("t512-av-prefix-reference-20261216/identity.json")
            member.size = len(identity)
            archive.addfile(member, io.BytesIO(identity))
        self.weights = self.root / "weights"
        self.weights.write_bytes(b"weights")
        self.hidden = self.root / "hidden"
        np.zeros((512, 896), dtype="<f4").tofile(self.hidden)
        self.rms1 = np.zeros((512, 896), dtype="<u2")
        self.av = np.arange(14 * 512 * 64, dtype=np.uint32).astype("<u2").reshape(14, 512, 64)
        self.rms2 = np.full((512, 896), 3, dtype="<u2")
        self.product = np.full((512, 4864), 4, dtype="<u2")
        for name, array in (("rms1", self.rms1), ("av", self.av), ("rms2", self.rms2),
                            ("silu_product", self.product)):
            array.tofile(self.reference / ("prefill." + name + ".u16"))
        self.values = {
            "rms1": self.rms1,
            "o_in_2d": self.av.transpose(1, 0, 2).reshape(512, 896),
            "rms2": self.rms2,
            "silu_product": self.product,
        }
        for name, width in (("q_matmul_split", 896), ("k_matmul_split", 128),
                            ("v_matmul_split", 128), ("o", 896),
                            ("gate", 4864), ("up", 4864), ("down", 896)):
            self.values[name] = np.full((512, width), width, dtype="<u2")
        values = self.values

        class FakeGraph:
            def __init__(self, _trial):
                self.values = values

            def run(self, _inputs):
                pass

            def enc(self, _name):
                return (0.25, -123)

        entries = {
            "source/t512-av-prefix-abba-20261216.tar.gz": fixture.digest(self.archive),
            "fixed/fixed_weights.bin": fixture.digest(self.weights),
        }
        patches = (
            mock.patch.object(fixture, "ROOT", self.root),
            mock.patch.object(fixture, "manifest_entries", return_value=entries),
            mock.patch.object(fixture, "validate_reference_tensors"),
            mock.patch.object(fixture, "verify_bound_inputs", return_value={}),
            mock.patch.object(fixture, "Graph", FakeGraph),
            mock.patch.object(fixture, "rope_rows", return_value=(np.zeros((512, 64)), np.zeros((512, 64)))),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.output = self.root / "build" / "fixture"

    def generate(self):
        fixture.generate(self.root, self.hidden, self.weights, self.reference,
                         self.archive, self.output)

    def test_projection_inputs_and_metadata(self):
        self.generate()
        actual = np.fromfile(self.output / "o.input.u16", dtype="<u2").reshape(512, 896)
        np.testing.assert_array_equal(actual, self.values["o_in_2d"])
        self.assertEqual((self.output / "down.input.u16").stat().st_size, 512 * 4864 * 2)
        expected = np.fromfile(self.output / "gate.expected.u16", dtype="<u2")
        np.testing.assert_array_equal(expected.reshape(512, 4864), self.values["gate"])
        meta = (self.output / "meta.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<4sIIIII", meta), (b"FPF1", 1, 7, 512, 0, 0))
        self.assertEqual(len(meta), 24 + 7 * struct.calcsize("<IIdiIdiI"))

    def test_rejects_projection_input_that_differs_from_graph(self):
        self.values["rms1"] = self.rms1.copy()
        self.values["rms1"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "projection input differs: q"):
            self.generate()

    def test_rejects_unregistered_archive(self):
        with self.archive.open("ab") as archive:
            archive.write(b"changed")
        with self.assertRaisesRegex(ValueError, "reference archive identity mismatch"):
            self.generate()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
