import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import compare_disassembly


OLD = """00001000 <b1_run>:
 1000: 00 00 00 00 00000000 { allocframe(#0x20) }
 1004: 00 00 00 00 00000000 { call 0x1200 <dot_p3> }
"""
NEW = """00009000 <decoder_block_run>:
 9000: aa bb cc dd aabbccdd { allocframe(#0x20) }
 9004: aa bb cc dd aabbccdd { call 0x9400 <decoder_linear_dot> }
"""


class CompareDisassemblyTest(unittest.TestCase):
    def write(self, root: Path, name: str, value: str) -> Path:
        path = root / name
        path.write_text(value, encoding="utf-8")
        return path

    def test_equivalent_renamed_function(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = compare_disassembly.parse(self.write(root, "old.txt", OLD))
            new = compare_disassembly.parse(self.write(root, "new.txt", NEW))
            differences = compare_disassembly.compare(old, new, {"b1_run": "decoder_block_run"})
            self.assertEqual(differences, [])

    def test_changed_instruction_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = compare_disassembly.parse(self.write(root, "old.txt", OLD))
            changed = NEW.replace("allocframe(#0x20)", "allocframe(#0x40)")
            new = compare_disassembly.parse(self.write(root, "new.txt", changed))
            differences = compare_disassembly.compare(old, new, {"b1_run": "decoder_block_run"})
            self.assertTrue(differences)


if __name__ == "__main__":
    unittest.main()
