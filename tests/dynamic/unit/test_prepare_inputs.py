import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "prepare_inputs", ROOT / "tools" / "dynamic" / "prepare_inputs.py")
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


class PrepareInputsTest(unittest.TestCase):
    def test_hash_manifest_uses_basenames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.sha256"
            path.write_text("a" * 64 + "  source/q.w8pc\n# ignored\n")
            self.assertEqual(PREPARE.hashes(path), {"q.w8pc": "a" * 64})

    def test_pinned_rejects_modified_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            path.write_bytes(b"expected")
            expected = hashlib.sha256(b"expected").hexdigest()
            self.assertEqual(PREPARE.pinned(path, expected), b"expected")
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                PREPARE.pinned(path, expected)

    def test_source_manifest_is_local_to_repository(self):
        self.assertEqual(
            PREPARE.SOURCE_IDENTITIES,
            ROOT / "artifacts" / "input-sources.sha256")
        source = (ROOT / "tools" / "dynamic" / "prepare_inputs.py").read_text()
        self.assertNotIn("QCS8550_Decoder_Quant", source)
        self.assertNotIn("docs/validation", source)


if __name__ == "__main__":
    unittest.main()
