import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / name) for name in ("common", "dynamic", "fixed")]

import compare_fixed_t512 as compare


class CompareFixedT512Test(unittest.TestCase):
    CANONICAL_INTERMEDIATE = {
        "prefill.rms1": ([512, 896], {"scale": 0.0010729968780651689, "offset": -28632}),
        "prefill.q": ([512, 896], {"scale": 0.0006013261736370623, "offset": -23270}),
        "prefill.k": ([512, 128], {"scale": 0.00035004038363695145, "offset": -31262}),
        "prefill.v": ([512, 128], {"scale": 0.00012457260163500905, "offset": -34128}),
        "prefill.q_rope": ([14, 512, 64], {"scale": 0.0007360749295912683, "offset": -31007}),
        "prefill.k_out": ([512, 2, 64], {"scale": 0.0004804637865163386, "offset": -30388}),
        "prefill.qk": ([14, 512, 512], {"scale": 0.006726051680743694, "offset": -36830}),
        "prefill.attention_probs": ([14, 512, 512], {"scale": 1.52587890625e-05, "offset": 0}),
        "prefill.av": ([14, 512, 64], {"scale": 0.00011635835835477337, "offset": -34090}),
        "prefill.o": ([512, 896], {"scale": 8.895684004528448e-05, "offset": -19260}),
        "prefill.residual1": ([512, 896], {"scale": 0.026798732578754425, "offset": -3859}),
        "prefill.rms2": ([512, 896], {"scale": 0.000702570891007781, "offset": -26969}),
        "prefill.gate": ([512, 4864], {"scale": 0.00023143597354646772, "offset": -36625}),
        "prefill.up": ([512, 4864], {"scale": 0.00014188297791406512, "offset": -30356}),
        "prefill.silu_product": ([512, 4864], {"scale": 0.00019785032782237977, "offset": -34305}),
        "prefill.down": ([512, 896], {"scale": 0.0001339116570306942, "offset": -36801}),
        "prefill.hidden_out": ([512, 896], {"scale": 0.026809655129909515, "offset": -3848}),
    }
    REQUIRED = {
        "final.prefill.hidden_out": ([512, 896], 4),
        "final.prefill.k": ([512, 2, 64], 4),
        "final.prefill.v": ([512, 2, 64], 4),
        "final.next.hidden_out": ([1, 896], 4),
        "final.next.k": ([1, 2, 64], 4),
        "final.next.v": ([1, 2, 64], 4),
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.reference = self.root / "reference"
        self.actual = self.root / "actual"
        self.reference.mkdir()
        self.actual.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def encoded(values):
        return b"".join(int(value).to_bytes(2, "little") for value in values)

    def write_identity(self, tensors):
        manifest_path = ROOT / "artifacts" / "manifest.sha256"
        manifest = {}
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            sha256, name = line.split(None, 1)
            manifest[name] = sha256
        products = {}
        for name, (values, shape) in tensors.items():
            payload = self.encoded(values)
            filename = name + ".u16"
            (self.reference / filename).write_bytes(payload)
            products[name] = {
                "file": filename,
                "shape": shape,
                "encoding": {"scale": 0.25, "offset": -7},
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        (self.reference / "identity.json").write_text(
            json.dumps({
                "scope": compare.SCOPE,
                "lengths": {"prefill": 512, "next": 513},
                "source": {
                    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "trial_identity_sha256": manifest["source/q3-t512-reset-range-trial-identity.txt"],
                    "decode_identity_sha256": manifest["source/q3-prefill-smoke-graph-identity.txt"],
                    "reference_source_sha256": hashlib.sha256(
                        (ROOT / "tools/fixed/run_qnn_prefill_candidate.py").read_bytes()).hexdigest(),
                    "inputs": {
                        "hidden_short.f32": manifest["hidden_short.f32"],
                        "hidden_next.f32": manifest["hidden_next.f32"],
                    },
                },
                "tensors": products,
            }, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def complete(self, extra=None):
        tensors = {name: ([index, index + 1], [2]) for index, name in enumerate(self.REQUIRED, 1)}
        if extra:
            tensors.update(extra)
        self.write_identity(tensors)
        for name, (values, _) in tensors.items():
            host_name = name[len("final."):] if name.startswith("final.") else name
            (self.actual / ("rep0." + host_name + ".u16")).write_bytes(self.encoded(values))
        (self.actual / "lengths.tsv").write_text(
            "phase\tlength\nprefill\t512\nnext\t513\n", encoding="ascii")
        return tensors

    def test_rejects_missing_or_wrong_committed_lengths(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "lengths.tsv").unlink()
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertFalse(result.ok)
        self.assertEqual((result.first.tensor, result.first.kind), ("lengths", "missing"))

        (self.actual / "lengths.tsv").write_text(
            "phase\tlength\nprefill\t512\nnext\t512\n", encoding="ascii")
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertFalse(result.ok)
        self.assertEqual((result.first.tensor, result.first.kind), ("lengths", "length"))

    def test_reference_identity_is_bound_to_registered_sources(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        path = self.reference / "identity.json"
        identity = json.loads(path.read_text(encoding="utf-8"))
        identity["source"]["inputs"]["hidden_short.f32"] = "0" * 64
        path.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest-bound source"):
            compare.compare(self.reference, self.actual, "prefill.qk")

    def test_reports_first_code_mismatch(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1, 9, 3]))
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertFalse(result.ok)
        self.assertEqual(result.first.tensor, "prefill.qk")
        self.assertEqual((result.first.index, result.first.expected, result.first.actual), (1, 2, 9))

    def test_rejects_missing_file_and_length_mismatch(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").unlink()
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertFalse(result.ok)
        self.assertEqual(result.first.kind, "missing")
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1, 2]))
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertEqual(result.first.kind, "length")

    def test_rejects_odd_byte_length_and_reference_hash_tamper(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(b"\x01")
        self.assertEqual(compare.compare(self.reference, self.actual, "prefill.qk").first.kind, "length")
        (self.reference / "prefill.qk.u16").write_bytes(self.encoded([7, 2, 3]))
        with self.assertRaisesRegex(ValueError, "reference SHA-256"):
            compare.compare(self.reference, self.actual, "prefill.qk")

    def test_requires_final_prefill_and_next_hidden_k_v(self):
        self.write_identity({"prefill.qk": ([1], [1])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1]))
        with self.assertRaisesRegex(ValueError, "required tensor"):
            compare.compare(self.reference, self.actual)

    def test_selected_match_outputs_tsv_counts(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertTrue(result.ok)
        text = compare.format_tsv(result)
        self.assertIn("tensor\tmismatched\tcount\tmax_code_diff", text)
        self.assertIn("prefill.qk\t0\t3\t0", text)

    def test_full_mode_requires_every_canonical_tensor_shape_and_encoding(self):
        tensors = {}
        for index, (name, (shape, encoding)) in enumerate(self.CANONICAL_INTERMEDIATE.items(), 1):
            tensors[name] = ([index], shape, encoding)
        final_shapes = {
            "final.prefill.hidden_out": [512, 896], "final.prefill.k": [512, 2, 64],
            "final.prefill.v": [512, 2, 64], "final.next.hidden_out": [1, 896],
            "final.next.k": [2, 1, 64], "final.next.v": [2, 1, 64],
        }
        final_encodings = {
            "final.prefill.hidden_out": self.CANONICAL_INTERMEDIATE["prefill.hidden_out"][1],
            "final.prefill.k": self.CANONICAL_INTERMEDIATE["prefill.k_out"][1],
            "final.prefill.v": {"scale": 0.00017038088117260486, "offset": -34393},
            "final.next.hidden_out": {"scale": 0.00031767136533744633, "offset": -29535},
            "final.next.k": self.CANONICAL_INTERMEDIATE["prefill.k_out"][1],
            "final.next.v": {"scale": 0.00017038088117260486, "offset": -34393},
        }
        for index, name in enumerate(self.REQUIRED, 100):
            tensors[name] = ([index], final_shapes[name], final_encodings[name])

        def write_metadata(entries):
            simple = {name: (values, shape) for name, (values, shape, _) in entries.items()}
            self.write_identity(simple)
            identity_path = self.reference / "identity.json"
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            for name, (_, shape, encoding) in entries.items():
                identity["tensors"][name]["shape"] = shape
                identity["tensors"][name]["encoding"] = encoding
            identity_path.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")

        missing = dict(tensors)
        missing.pop("prefill.up")
        write_metadata(missing)
        with self.assertRaisesRegex(ValueError, "canonical tensor set"):
            compare.compare(self.reference, self.actual)

        for name, field, value, message in (
                ("prefill.qk", "shape", [14, 512, 511], "canonical tensor shape"),
                ("prefill.qk", "encoding", {"scale": 1.0, "offset": 0}, "canonical tensor encoding")):
            for path in self.reference.glob("*.u16"):
                path.unlink()
            write_metadata(tensors)
            identity_path = self.reference / "identity.json"
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            identity["tensors"][name][field] = value
            identity_path.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                compare.compare(self.reference, self.actual)

    def test_selected_tensor_still_forces_all_final_outputs(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3]), "prefill.rms1": ([4], [1])})
        (self.actual / "rep0.final.next.v.u16").unlink(missing_ok=True)
        (self.actual / "rep0.next.v.u16").unlink(missing_ok=True)
        result = compare.compare(self.reference, self.actual, "prefill.qk")
        self.assertFalse(result.ok)
        self.assertEqual(result.first.tensor, "final.next.v")
        self.assertNotIn("prefill.rms1", {row.tensor for row in result.rows})

    def test_cli_is_fail_closed_under_python_optimization(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1, 8, 3]))
        run = subprocess.run(
            [sys.executable, "-O", str(ROOT / "tools/fixed/compare_fixed_t512.py"),
             str(self.reference), str(self.actual), "--tensor", "prefill.qk"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn(b"prefill.qk\t1\t3", run.stdout)


if __name__ == "__main__":
    unittest.main()
