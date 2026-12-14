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
        result = compare.compare(self.reference, self.actual)
        self.assertFalse(result.ok)
        self.assertEqual((result.first.tensor, result.first.kind), ("lengths", "missing"))

        (self.actual / "lengths.tsv").write_text(
            "phase\tlength\nprefill\t512\nnext\t512\n", encoding="ascii")
        result = compare.compare(self.reference, self.actual)
        self.assertFalse(result.ok)
        self.assertEqual((result.first.tensor, result.first.kind), ("lengths", "length"))

    def test_reference_identity_is_bound_to_registered_sources(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        path = self.reference / "identity.json"
        identity = json.loads(path.read_text(encoding="utf-8"))
        identity["source"]["inputs"]["hidden_short.f32"] = "0" * 64
        path.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest-bound source"):
            compare.compare(self.reference, self.actual)

    def test_reports_first_code_mismatch(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1, 9, 3]))
        result = compare.compare(self.reference, self.actual)
        self.assertFalse(result.ok)
        self.assertEqual(result.first.tensor, "prefill.qk")
        self.assertEqual((result.first.index, result.first.expected, result.first.actual), (1, 2, 9))

    def test_rejects_missing_file_and_length_mismatch(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").unlink()
        result = compare.compare(self.reference, self.actual)
        self.assertFalse(result.ok)
        self.assertEqual(result.first.kind, "missing")
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1, 2]))
        result = compare.compare(self.reference, self.actual)
        self.assertEqual(result.first.kind, "length")

    def test_rejects_odd_byte_length_and_reference_hash_tamper(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(b"\x01")
        self.assertEqual(compare.compare(self.reference, self.actual).first.kind, "length")
        (self.reference / "prefill.qk.u16").write_bytes(self.encoded([7, 2, 3]))
        with self.assertRaisesRegex(ValueError, "reference SHA-256"):
            compare.compare(self.reference, self.actual)

    def test_requires_final_prefill_and_next_hidden_k_v(self):
        self.write_identity({"prefill.qk": ([1], [1])})
        (self.actual / "rep0.prefill.qk.u16").write_bytes(self.encoded([1]))
        with self.assertRaisesRegex(ValueError, "required tensor"):
            compare.compare(self.reference, self.actual)

    def test_match_outputs_tsv_counts(self):
        self.complete({"prefill.qk": ([1, 2, 3], [3])})
        result = compare.compare(self.reference, self.actual)
        self.assertTrue(result.ok)
        text = compare.format_tsv(result)
        self.assertIn("tensor\tmismatched\tcount\tmax_code_diff", text)
        self.assertIn("prefill.qk\t0\t3\t0", text)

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
             str(self.reference), str(self.actual)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn(b"prefill.qk\t1\t3", run.stdout)


if __name__ == "__main__":
    unittest.main()
