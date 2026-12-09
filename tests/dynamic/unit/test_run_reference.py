"""The reference runner cuts the device images exactly and rejects unpinned inputs."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import run_reference


class RunReferenceTest(unittest.TestCase):
    def test_split_covers_both_images(self):
        weights = bytes(sum(o * (w + 4) for _, w, o in run_reference.LINEARS))
        constants = bytes(4 * sum(n for _, n in run_reference.VECTORS) + run_reference.ROPE_BYTES)
        parts = run_reference.split_images(weights, constants)
        self.assertEqual(sum(map(len, parts.values())), len(weights) + len(constants))
        self.assertEqual(len(parts["weights/down.w8pc"]), 896 * 4868)
        with self.assertRaises(ValueError):
            run_reference.split_images(weights + b"x", constants)
        with self.assertRaises(ValueError):
            run_reference.split_images(weights, constants[:-4])

    def test_unpinned_input_creates_nothing(self):
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            tmp = Path(tmp)
            for name in run_reference.INPUTS:
                (tmp / name).write_text(name)
            with self.assertRaises(ValueError):
                run_reference.run(tmp, tmp / "reference")
            self.assertFalse((tmp / "reference").exists())


if __name__ == "__main__":
    unittest.main()
