import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
VERIFY = ROOT / "tools" / "common" / "verify_bundle.py"


def make_bundle(root: Path) -> None:
    (root / "completed.txt").write_text("smoke short long prefill\n", encoding="utf-8")
    hashes = "a" * 64 + "  decoder_block_host\n"
    (root / "inputs.sha256").write_text(hashes, encoding="utf-8")
    (root / "device-inputs.sha256").write_text(hashes, encoding="utf-8")
    for scene in ("short", "long", "prefill"):
        raw = root / scene / "raw"
        raw.mkdir(parents=True)
        (root / scene / "console.txt").write_text("DECODER_BLOCK_RC=0\n", encoding="utf-8")
        for name in ("steps.tsv", "rep0.y.f32", "rep0.k.f32", "rep0.v.f32"):
            (raw / name).write_bytes(b"x")
        if scene == "long":
            (raw / "rep0.initial_k.f32").write_bytes(b"x")
            (raw / "rep0.initial_v.f32").write_bytes(b"x")
        if scene == "prefill":
            (raw / "rep0.next_y.f32").write_bytes(b"x")


def make_fixed_long_bundle(root: Path) -> None:
    (root / "completed.txt").write_text("formal long\n", encoding="utf-8")
    (root / "build-identity.txt").write_text("route qnn_aligned_fixed_a16_v1\n", encoding="utf-8")
    hashes = "a" * 64 + "  fixed_weights.bin\n"
    (root / "inputs.sha256").write_text(hashes, encoding="utf-8")
    (root / "device-inputs.sha256").write_text(hashes, encoding="utf-8")
    raw = root / "long" / "raw"
    raw.mkdir(parents=True)
    (root / "long" / "console.txt").write_text("DECODER_BLOCK_RC=0\n", encoding="utf-8")
    (raw / "steps.tsv").write_bytes(b"steps")
    for repetition in range(6):
        for tensor in ("hidden_out", "k", "v"):
            (raw / "rep{}.{}.u16".format(repetition, tensor)).write_bytes(b"x")


class VerifyBundleTest(unittest.TestCase):
    def test_registered_source_alias_is_bounded_and_unique(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("manifest_alias_test", VERIFY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
            manifest = Path(directory) / "manifest.sha256"
            manifest.write_text("a" * 64 + "  artifacts/source/run.tar.gz\n")
            self.assertEqual(module.manifest_group(manifest, "source"), {"run.tar.gz": "a" * 64})
            for entries in (
                "a" * 64 + "  artifacts/source/run.tar.gz\n" + "a" * 64 + "  source/run.tar.gz\n",
                "a" * 64 + "  artifacts/source/../run.tar.gz\n",
                "a" * 64 + "  artifacts/fixed/weights.bin\n",
            ):
                manifest.write_text(entries)
                with self.assertRaises(ValueError):
                    module.manifest_entries(manifest)

    def run_verify(self, root: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(VERIFY), str(root)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def test_accepts_complete_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_bundle(root)
            self.assertEqual(self.run_verify(root).returncode, 0)

    def test_accepts_fixed_single_scene_formal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_fixed_long_bundle(root)
            self.assertEqual(self.run_verify(root).returncode, 0)

    def test_rejects_mutations(self) -> None:
        for mutation in ("missing-completed", "empty-output", "hash-mismatch", "symlink"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_bundle(root)
                if mutation == "missing-completed":
                    (root / "completed.txt").unlink()
                elif mutation == "empty-output":
                    (root / "short/raw/steps.tsv").write_bytes(b"")
                elif mutation == "hash-mismatch":
                    (root / "device-inputs.sha256").write_text("b" * 64 + "  decoder_block_host\n")
                else:
                    (root / "short/raw/steps.tsv").unlink()
                    (root / "short/raw/steps.tsv").symlink_to(root / "inputs.sha256")
                self.assertNotEqual(self.run_verify(root).returncode, 0)


if __name__ == "__main__":
    unittest.main()
