"""The fixed T512 image combines one hash-bound prefill graph with C4096 decode."""
import array
import hashlib
import json
import struct
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / name) for name in ("common", "dynamic", "fixed")]
import prepare_fixed_inputs
import prepare_fixed_t512 as fixed_t512
from run_qnn_reference import CONTRACT

U8, U16, I8, I32 = 0x408, 0x416, 0x308, 0x332
DTYPE_CODE = {"UFIXED_POINT_8": U8, "UFIXED_POINT_16": U16, "SFIXED_POINT_32": I32}
FROZEN_T512_TRIAL_IDENTITY_SHA = "f76d63f3b55a8f1a1b4ea39c55b5fa045c76d1a839b3c94d4dbd58dea795e966"
DECODE_IDENTITY_SHA = "2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PrepareFixedT512Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        contract = json.loads(CONTRACT.read_text())
        cls.encodings = {name: {"scale": entry["scale"], "offset": entry["offset"]}
                         for name, entry in contract["activation_encodings"]["long_stateful"]["tensors"].items()}
        cls.encodings.update({name + "_kv8": dict(contract["converted_kv"]["c4096"][name])
                              for name in ("k", "v")})

        cls.constant_codes = {}
        for index, (name, count) in enumerate(prepare_fixed_inputs.CONSTANTS):
            dtype = "UFIXED_POINT_8" if name.endswith("gamma") else (
                "SFIXED_POINT_32" if name.endswith("reshape") else "UFIXED_POINT_16")
            typecode = prepare_fixed_inputs.DTYPES[dtype][1]
            cls.constant_codes[name] = array.array(typecode, ((index + item) % 127 for item in range(count)))

        cls.weight_raw = {}
        cls.weight_scales = {}
        weight_parts = []
        for index, (name, rows, width) in enumerate(prepare_fixed_inputs.PROJECTIONS):
            raw = bytes([index + 1]) * (rows * width)
            scales = [0.0005 * (index + 1) + row * 1e-9 for row in range(rows)]
            cls.weight_raw[name] = raw
            cls.weight_scales[name] = scales
            weight_parts.extend((raw, struct.pack("<{}f".format(rows), *scales)))
        cls.weights = b"".join(weight_parts)
        cls.c4096 = cls.make_decode_profile()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def make_decode_profile(cls):
        blocks = [prepare_fixed_inputs.ENCODING.pack(prepare_fixed_inputs.name_field(name), entry["scale"],
                                                     entry["offset"], 0)
                  for name, entry in sorted(cls.encodings.items())]
        for name, _ in prepare_fixed_inputs.CONSTANTS:
            codes = cls.constant_codes[name]
            dtype = next(code for _, (code, typecode) in prepare_fixed_inputs.DTYPES.items()
                         if typecode == codes.typecode)
            scale, offset = 0.001 * (len(name) + 1), -len(name)
            raw = codes.tobytes()
            blocks.append(prepare_fixed_inputs.CONSTANT.pack(prepare_fixed_inputs.name_field(name), dtype,
                                                              len(codes), scale, offset, 0))
            blocks.append(raw + bytes(-len(raw) % 8))
        rows = 128
        rope = bytes(rows * 64 * 2)
        header = prepare_fixed_inputs.HEADER.pack(
            prepare_fixed_inputs.MAGIC, prepare_fixed_inputs.VERSION, 4096, 3968, rows,
            len(cls.encodings), len(prepare_fixed_inputs.CONSTANTS), 0, 1e-6)
        return header + b"".join(blocks) + rope + rope

    def setUp(self):
        self.trial = self.root / self.id().rsplit(".", 1)[-1]
        self.trial.mkdir(exist_ok=True)
        self.write_trial()

    def tensor(self, name, encoding, dims=None, dtype=U16):
        return {"type": 0, "data_type": dtype, "dims": dims or [1],
                "quant_params": {"scale_offset": dict(encoding)}}

    def write_trial(self, mutate_spec=None, mutate_payload=None):
        tensors = {name: self.tensor(name, entry)
                   for name, entry in self.encodings.items() if not name.endswith("_kv8")}
        for side in ("k", "v"):
            name = side + "_expand_converted_UFIXED_POINT_8"
            tensors[name] = self.tensor(name, self.encodings[side + "_kv8"], dtype=U8)
        tensors["hidden_in"]["dims"] = [512, 896]
        tensors["hidden_out"]["dims"] = [512, 896]
        tensors["cos"]["dims"] = [512, 64]
        tensors["sin"]["dims"] = [512, 64]
        tensors["mask"]["dims"] = [1, 512, 512]
        for name in ("k_out", "v_out"):
            tensors[name]["dims"] = [512, 2, 64]
        tensors["k_expand_converted_UFIXED_POINT_8"]["dims"] = [14, 64, 512]
        tensors["v_expand_converted_UFIXED_POINT_8"]["dims"] = [14, 512, 64]

        payloads = {}
        for name, _ in prepare_fixed_inputs.CONSTANTS:
            codes = self.constant_codes[name]
            dtype_name = next(dtype for dtype, (_, typecode) in prepare_fixed_inputs.DTYPES.items()
                              if typecode == codes.typecode)
            dims = [1, 1, 1] if name == "attention_scale" else [len(codes)]
            raw = codes.tobytes()
            if name == "o_in_zero":
                dims = [512, len(codes)]
                raw *= 512
            tensors[name] = {"type": 4, "data_type": DTYPE_CODE[dtype_name], "dims": dims,
                             "quant_params": {"scale_offset": {
                                 "scale": 0.001 * (len(name) + 1), "offset": -len(name)}}}
            payloads[name + ".raw"] = raw
        for name, rows, width in prepare_fixed_inputs.PROJECTIONS:
            tensors[name + "_weight"] = {
                "type": 4, "data_type": I8, "dims": [rows, width],
                "quant_params": {"axis_scale_offset": {"axis": 0, "scale_offsets": [
                    {"scale": value, "offset": 0} for value in self.weight_scales[name]]}}}
            payloads[name + "_weight.raw"] = self.weight_raw[name]

        nodes = {name: {"type": "RmsNorm", "scalar_params": {
            "epsilon": {"float_value": 1e-6}}} for name in ("rms1", "rms2")}
        spec = {"graph": {"tensors": tensors, "nodes": nodes}}
        if mutate_spec:
            mutate_spec(spec)
        if mutate_payload:
            mutate_payload(payloads)
        net = (json.dumps(spec, sort_keys=True) + "\n").encode()
        graph_bin = self.trial / "graph.bin"
        with tarfile.open(graph_bin, "w") as archive:
            for name, data in sorted(payloads.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, __import__("io").BytesIO(data))
        (self.trial / "graph_net.json").write_bytes(net)
        identity = "{}  graph_net.json\n{}  graph.bin\n".format(sha(net), sha(graph_bin.read_bytes())).encode()
        (self.trial / "identity.txt").write_bytes(identity)
        self.identity_sha = sha(identity)

    def build_fixture_profile(self):
        return fixed_t512._build_profile(self.trial, self.c4096, self.weights, self.identity_sha)

    def rewrite_trial_encoding(self, name, **changes):
        def mutate(spec):
            spec["graph"]["tensors"][name]["quant_params"]["scale_offset"].update(changes)
        self.write_trial(mutate_spec=mutate)

    def rewrite_trial_q_bias(self):
        def mutate(payloads):
            data = bytearray(payloads["q_bias.raw"])
            data[0] ^= 1
            payloads["q_bias.raw"] = bytes(data)
        self.write_trial(mutate_payload=mutate)

    def rewrite_trial_q_weight(self):
        def mutate(payloads):
            data = bytearray(payloads["q_weight.raw"])
            data[0] ^= 1
            payloads["q_weight.raw"] = bytes(data)
        self.write_trial(mutate_payload=mutate)

    def rewrite_trial_o_in_zero_tail(self):
        def mutate(payloads):
            data = bytearray(payloads["o_in_zero.raw"])
            data[-1] ^= 1
            payloads["o_in_zero.raw"] = bytes(data)
        self.write_trial(mutate_payload=mutate)

    def test_combines_prefill_and_c4096_decode(self):
        image = self.build_fixture_profile()
        parsed = prepare_fixed_inputs.read_profile(image)
        self.assertEqual(parsed["capacity"], 4096)
        self.assertEqual((parsed["rope_first"], parsed["rope_rows"]), (0, 513))
        self.assertTrue(any(graph == 2 for graph, _ in parsed["encodings"]))
        self.assertTrue(any(graph == 0 for graph, _ in parsed["encodings"]))
        self.assertIn((2, "k_kv8"), parsed["encodings"])
        self.assertIn((2, "v_kv8"), parsed["encodings"])
        self.assertNotIn((2, "k_expand_converted_UFIXED_POINT_8"), parsed["encodings"])
        self.assertNotIn((2, "v_expand_converted_UFIXED_POINT_8"), parsed["encodings"])

    def test_manifest_binds_the_frozen_t512_trial_identity(self):
        registered = fixed_t512.registered_trial_identity()
        self.assertEqual(registered, FROZEN_T512_TRIAL_IDENTITY_SHA)
        self.assertNotEqual(registered, DECODE_IDENTITY_SHA)

    def test_rope_codes_match_independent_fp32_cpu_reference(self):
        encodings = {name: (self.encodings[name]["scale"], self.encodings[name]["offset"])
                     for name in ("cos", "sin")}
        cos, sin = fixed_t512.make_rope_codes(encodings, 513)
        self.assertEqual(hashlib.sha256(cos).hexdigest(),
                         "0b66435125ad71c943ff892fc25911350085a6d576bbe38de38981a2c360f980")
        self.assertEqual(hashlib.sha256(sin).hexdigest(),
                         "7a01348a0ccf65169f64d036e430c97c6a014367950729cb4a4cd0b471ecfa14")

    def test_rejects_kv_encoding_mismatch(self):
        self.rewrite_trial_encoding("k_out", scale=0.5)
        with self.assertRaisesRegex(ValueError, "T512 and C4096 k_out differ"):
            self.build_fixture_profile()

    def test_rejects_unbound_trial_graph(self):
        path = self.trial / "graph_net.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            self.build_fixture_profile()

    def test_rejects_unregistered_trial_identity(self):
        def mutate(spec):
            spec["graph"]["unregistered_variant"] = True
        self.write_trial(mutate_spec=mutate)
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            fixed_t512.build_profile(self.trial, self.c4096, self.weights)

    def test_rejects_nonunique_or_decode_mismatched_rmsnorm_epsilon(self):
        def nonunique(spec):
            spec["graph"]["nodes"]["rms2"]["scalar_params"]["epsilon"]["float_value"] = 2e-6

        def decode_mismatch(spec):
            for node in spec["graph"]["nodes"].values():
                node["scalar_params"]["epsilon"]["float_value"] = 2e-6

        for change, message in ((nonunique, "RmsNorm epsilon differs within trial"),
                                (decode_mismatch, "trial and decode RmsNorm epsilon differ")):
            with self.subTest(change=change.__name__):
                self.write_trial(mutate_spec=change)
                with self.assertRaisesRegex(ValueError, message):
                    self.build_fixture_profile()

    def test_rejects_constant_or_weight_mismatch(self):
        for change in (self.rewrite_trial_q_bias, self.rewrite_trial_q_weight):
            with self.subTest(change=change.__name__):
                self.write_trial()
                change()
                with self.assertRaisesRegex(ValueError, "trial and decode model identity differ"):
                    self.build_fixture_profile()

    def test_rejects_nonuniform_o_in_zero_broadcast(self):
        self.rewrite_trial_o_in_zero_tail()
        with self.assertRaisesRegex(ValueError, "trial o_in_zero broadcast differs"):
            self.build_fixture_profile()

    def test_rejects_duplicate_unknown_truncated_or_trailing_profile(self):
        image = self.build_fixture_profile()
        self.assertEqual(fixed_t512.known_graph_ids(image), {0, 2})
        for damaged in (image[:-1], image + b"\0"):
            with self.subTest(kind="size", size=len(damaged)):
                with self.assertRaises(ValueError):
                    fixed_t512.validate_profile(damaged)

        first = prepare_fixed_inputs.HEADER.size
        duplicate = bytearray(image)
        duplicate[first + prepare_fixed_inputs.ENCODING.size:
                  first + prepare_fixed_inputs.ENCODING.size + 32] = duplicate[first:first + 32]
        duplicate[first + prepare_fixed_inputs.ENCODING.size + 44:
                  first + prepare_fixed_inputs.ENCODING.size + 48] = duplicate[first + 44:first + 48]
        unknown = bytearray(image)
        struct.pack_into("<I", unknown, first + 44, 7)
        for kind, damaged in (("duplicate", duplicate), ("unknown", unknown)):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    fixed_t512.validate_profile(bytes(damaged))

    def test_validate_rejects_duplicate_or_noncanonical_constants(self):
        image = self.build_fixture_profile()
        fields = prepare_fixed_inputs.HEADER.unpack_from(image)
        at = prepare_fixed_inputs.HEADER.size + fields[5] * prepare_fixed_inputs.ENCODING.size
        offsets = []
        for _ in range(fields[6]):
            offsets.append(at)
            _, dtype, count, _, _, _ = prepare_fixed_inputs.CONSTANT.unpack_from(image, at)
            size = count << (dtype - 1)
            at += prepare_fixed_inputs.CONSTANT.size + size + (-size % 8)

        duplicate = bytearray(image)
        duplicate[offsets[1]:offsets[1] + 32] = duplicate[offsets[0]:offsets[0] + 32]
        unknown = bytearray(image)
        unknown[offsets[0]:offsets[0] + 32] = b"unknown\0" + bytes(24)
        wrong_count = bytearray(image)
        struct.pack_into("<I", wrong_count, 24, fields[6] - 1)
        for kind, damaged in (("duplicate", duplicate), ("unknown", unknown), ("count", wrong_count)):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    fixed_t512.validate_profile(bytes(damaged))


if __name__ == "__main__":
    unittest.main()
