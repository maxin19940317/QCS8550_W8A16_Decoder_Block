#!/usr/bin/env python3
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools/fixed/generate_fixed_prefill_fixture.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FixtureInputTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("generate_fixed_prefill_fixture", MODULE_PATH)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.trial = self.root / "trial"
        self.trial.mkdir()
        (self.trial / "graph_net.json").write_text("{}\n", encoding="utf-8")
        (self.trial / "graph.bin").write_bytes(b"graph")
        identity = "{}  graph_net.json\n{}  graph.bin\n".format(
            sha(self.trial / "graph_net.json"), sha(self.trial / "graph.bin"))
        (self.trial / "identity.txt").write_text(identity, encoding="utf-8")
        self.hidden = self.root / "hidden_short.f32"
        self.hidden.write_bytes(b"hidden")
        self.manifest = self.root / "manifest.sha256"
        self.manifest.write_text(
            "{}  hidden_short.f32\n{}  source/q3-t512-reset-range-trial-identity.txt\n".format(
                sha(self.hidden), sha(self.trial / "identity.txt")), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_accepts_manifest_bound_trial_and_hidden_input(self):
        result = self.module.verify_bound_inputs(self.trial, self.hidden, self.manifest)
        self.assertEqual(result["hidden_short.f32"], sha(self.hidden))
        self.assertEqual(result["trial_identity"], sha(self.trial / "identity.txt"))

    def test_rejects_changed_hidden_input(self):
        self.hidden.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hidden_short.f32"):
            self.module.verify_bound_inputs(self.trial, self.hidden, self.manifest)

    def test_rejects_changed_trial_member(self):
        (self.trial / "graph.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "graph.bin"):
            self.module.verify_bound_inputs(self.trial, self.hidden, self.manifest)


if __name__ == "__main__":
    unittest.main()
