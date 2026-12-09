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


class VerifyBundleTest(unittest.TestCase):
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
