import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tools" / "dynamic" / "static_scale_study.cpp"
WEIGHTS = ("q.w8pc", "k.w8pc", "v.w8pc", "o.w8pc", "gate.w8pc", "up.w8pc", "down.w8pc")
CONSTANTS = (
    "model_layers_12_input_layernorm_weight.f32",
    "model_layers_12_post_attention_layernorm_weight.f32",
    "model_layers_12_self_attn_q_proj_bias.f32",
    "model_layers_12_self_attn_k_proj_bias.f32",
    "model_layers_12_self_attn_v_proj_bias.f32",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class StaticScaleStudyManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.build.name) / "static_scale_study"
        cls.manifest = Path(cls.build.name) / "manifest.sha256"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O0",
                f'-DSTATIC_SCALE_MANIFEST_PATH="{cls.manifest}"',
                str(SOURCE),
                "-o",
                str(cls.binary),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.build.cleanup()

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weights = self.root / "weights"
        self.constants = self.root / "constants"
        self.weights.mkdir()
        self.constants.mkdir()
        self.weight_parts = {name: ("weight:" + name).encode() for name in WEIGHTS}
        self.constant_parts = {name: ("constant:" + name).encode() for name in CONSTANTS}
        for name, data in self.weight_parts.items():
            (self.weights / name).write_bytes(data)
        for name, data in self.constant_parts.items():
            (self.constants / name).write_bytes(data)
        self.rope = self.root / "rope.f32"
        self.calibration = self.root / "hidden_short.f32"
        self.heldout = self.root / "hidden_long.f32"
        self.rope.write_bytes(b"rope")
        self.calibration.write_bytes(b"calibration")
        self.heldout.write_bytes(b"heldout")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_manifest(self, overrides=None, omit=()) -> None:
        entries = {
            "weights.bin": sha(b"".join(self.weight_parts[name] for name in WEIGHTS)),
            "constants.bin": sha(
                b"".join(self.constant_parts[name] for name in CONSTANTS) + self.rope.read_bytes()
            ),
            "hidden_short.f32": sha(self.calibration.read_bytes()),
            "hidden_long.f32": sha(self.heldout.read_bytes()),
        }
        entries.update(overrides or {})
        self.manifest.write_text(
            "".join(f"{digest}  {name}\n" for name, digest in entries.items() if name not in omit),
            encoding="utf-8",
        )

    def run_verify(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                str(self.binary),
                "--verify-inputs-only",
                str(self.weights),
                str(self.constants),
                str(self.rope),
                str(self.calibration),
                str(self.heldout),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def test_manifest_cannot_be_overridden_at_runtime(self) -> None:
        self.write_manifest(omit=("hidden_long.f32",))
        alternate = self.root / "alternate-manifest.sha256"
        original = self.manifest
        self.manifest = alternate
        self.write_manifest()
        self.manifest = original
        result = subprocess.run(
            [
                str(self.binary),
                "--manifest",
                str(alternate),
                "--verify-inputs-only",
                str(self.weights),
                str(self.constants),
                str(self.rope),
                str(self.calibration),
                str(self.heldout),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("input manifest: PASS", result.stdout)

    def test_rejects_input_not_registered_in_manifest(self) -> None:
        for name in ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32"):
            with self.subTest(name=name):
                self.write_manifest(omit=(name,))
                result = self.run_verify()
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(f"not registered in manifest: {name}", result.stdout)

    def test_rejects_input_whose_hash_differs_from_manifest(self) -> None:
        mutations = (
            (self.weights / "q.w8pc", "weights.bin"),
            (self.rope, "constants.bin"),
            (self.calibration, "hidden_short.f32"),
            (self.heldout, "hidden_long.f32"),
        )
        for path, name in mutations:
            with self.subTest(name=name):
                self.write_manifest()
                original = path.read_bytes()
                path.write_bytes(original + b"modified")
                try:
                    result = self.run_verify()
                finally:
                    path.write_bytes(original)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(f"input differs from manifest: {name}", result.stdout)

    def test_accepts_inputs_registered_with_matching_hashes(self) -> None:
        self.write_manifest()
        result = self.run_verify()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("input manifest: PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
