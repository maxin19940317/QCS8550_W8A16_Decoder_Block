"""The fixed-route images carry exactly what the evidence holds, and nothing is written on a mismatch."""
import array
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import prepare_fixed_inputs as fixed
from run_qnn_reference import CONTRACT

TYPES = {"H": "UFIXED_POINT_16", "B": "UFIXED_POINT_8", "i": "SFIXED_POINT_32"}


class FakeEvidence:
    def __init__(self, contract):
        long_tensors = contract["activation_encodings"]["long_stateful"]["tensors"]
        self.tensors = {}
        for index, (name, count) in enumerate(fixed.CONSTANTS):
            typecode = "B" if name.endswith("gamma") else "i" if name.endswith("reshape") else "H"
            self.put("constants", name, array.array(typecode, [(index + i) % 200 for i in range(count)]),
                     {"scale": (index + 1) / 100.0, "offset": -index})
        for scene, rows in (("short", 512), ("long", 128)):
            for name in ("cos", "sin"):
                self.put(scene, name, array.array("H", [(rows + i + len(scene)) % 65536 for i in range(rows * 64)]),
                         long_tensors[name])
        for side in "kv":
            self.put("long_prefix", "past_" + side, array.array("H"), long_tensors[side + "_out"])

    def put(self, scene, name, codes, encoding):
        self.tensors[scene, name] = ({"dtype": TYPES[codes.typecode], "encoding": dict(encoding)}, codes)

    def entry(self, scene, name):
        return self.tensors[scene, name][0]

    def codes(self, scene, name):
        return self.tensors[scene, name][1]

    def weight_image(self, projection):
        for name, rows, width in fixed.PROJECTIONS:
            if name == projection:
                return name[0].encode() * (rows * (width + 4)), [rows, width]
        raise KeyError(projection)

    def prefix_rows(self, side, rows):
        return array.array("H", [ord(side)]) * (rows * 128)

    def epsilon(self):
        return 9.999999974752427e-07


class PrepareFixedInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = json.loads(CONTRACT.read_text())

    def setUp(self):
        self.evidence = FakeEvidence(self.contract)

    def test_images_round_trip(self):
        images = fixed.build(self.evidence, self.contract)
        self.assertEqual(sorted(images), ["fixed_c4096.bin", "fixed_c512.bin", "fixed_prefix_k.u16",
                                          "fixed_prefix_v.u16", "fixed_weights.bin"])
        self.assertEqual(len(images["fixed_weights.bin"]), 14960128)  # DECODER_BLOCK_WEIGHT_BYTES
        self.assertEqual(len(images["fixed_prefix_k.u16"]), 3968 * 128 * 2)
        short = fixed.read_profile(images["fixed_c512.bin"])
        self.assertEqual((short["capacity"], short["rope_first"], short["rope_rows"]), (512, 0, 512))
        self.assertEqual(short["epsilon"], self.evidence.epsilon())
        tensors = self.contract["activation_encodings"]
        for graph, scenario in ((0, "short_stateful"), (1, "short_l0")):
            for name, e in tensors[scenario]["tensors"].items():
                self.assertEqual(short["encodings"][graph, name], (e["scale"], e["offset"]))
        kv8 = self.contract["converted_kv"]["c512"]["v"]
        self.assertEqual(short["encodings"][0, "v_kv8"], (kv8["scale"], kv8["offset"]))
        for name, _ in fixed.CONSTANTS:
            codes, scale, offset = short["constants"][name]
            e = self.evidence.entry("constants", name)["encoding"]
            self.assertEqual((codes, scale, offset),
                             (self.evidence.codes("constants", name), e["scale"], e["offset"]))
        self.assertEqual(short["cos"], self.evidence.codes("short", "cos"))
        long_ = fixed.read_profile(images["fixed_c4096.bin"])
        self.assertEqual((long_["capacity"], long_["rope_first"], long_["rope_rows"]), (4096, 3968, 128))
        self.assertEqual(long_["sin"], self.evidence.codes("long", "sin"))
        self.assertFalse([key for key in long_["encodings"] if key[0] == 1])

    def test_inconsistent_evidence_is_rejected(self):
        def shorter_constant(e):
            e.codes("constants", "q_bias").pop()

        def other_rope_encoding(e):
            e.entry("long", "cos")["encoding"]["offset"] += 1

        def other_prefix_encoding(e):
            e.entry("long_prefix", "past_v")["encoding"]["scale"] *= 2

        def missing_constant(e):
            del e.tensors["constants", "rope_sign"]

        for change in (shorter_constant, other_rope_encoding, other_prefix_encoding, missing_constant):
            with self.subTest(change=change.__name__):
                evidence = FakeEvidence(self.contract)
                change(evidence)
                with self.assertRaises((ValueError, KeyError)):
                    fixed.build(evidence, self.contract)

    def test_damaged_profile_is_rejected(self):
        image = fixed.build(self.evidence, self.contract)["fixed_c4096.bin"]
        for data in (image[:-2], image + b"\0", b"XXXX" + image[4:]):
            with self.assertRaises(ValueError):
                fixed.read_profile(data)

    def test_output_stays_in_build_and_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                fixed.write({"a": b"1"}, Path(tmp) / "out")
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(ROOT / "build")) as tmp:
            lines = fixed.write({"a": b""}, Path(tmp) / "out")
            self.assertEqual(lines, ["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  fixed/a"])
            with self.assertRaises(FileExistsError):
                fixed.write({"a": b"2"}, Path(tmp) / "out")
            self.assertEqual((Path(tmp) / "out" / "a").read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
