#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools/fixed/generate_fixed_t512_g3_fixture.py"
IDENTITY_NAME = "source/fixed-t512-g3-fixture-identity.json"


class FixedT512G3FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("numpy") is None:
            raise unittest.SkipTest("NumPy is required for the G3 fixture generator")
        spec = importlib.util.spec_from_file_location("generate_fixed_t512_g3_fixture", MODULE_PATH)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_canonical_identity_must_match_manifest(self):
        identity = {"products": {"qk.u16": "1" * 64}, "scope": self.module.SCOPE}
        encoded = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
        manifest = {IDENTITY_NAME: hashlib.sha256(encoded).hexdigest()}
        self.assertEqual(self.module.bound_identity_bytes(identity, manifest), encoded)

        manifest[IDENTITY_NAME] = "0" * 64
        with self.assertRaisesRegex(ValueError, "G3 fixture identity mismatch"):
            self.module.bound_identity_bytes(identity, manifest)

    def test_cli_fails_closed_in_normal_and_optimized_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing_trial = root / "missing-trial"
            missing_hidden = root / "missing-hidden.f32"
            for optimized in (False, True):
                output = root / ("optimized" if optimized else "normal")
                command = [sys.executable]
                if optimized:
                    command.append("-O")
                command.extend((str(MODULE_PATH), str(missing_trial), str(missing_hidden), str(output)))
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("fixed T512 G3 fixture:", result.stderr)
                self.assertFalse(output.exists())

    def test_deterministic_cli_fails_closed_in_normal_and_optimized_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing_contract = root / "missing-contract.json"
            for optimized in (False, True):
                output = root / ("deterministic-optimized" if optimized else "deterministic-normal")
                command = [sys.executable]
                if optimized:
                    command.append("-O")
                command.extend((str(MODULE_PATH), "--deterministic", str(missing_contract), str(output)))
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("fixed T512 G3 fixture:", result.stderr)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
