"""Stack audit must accept a bounded chain and reject large, indirect and recursive ones."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import stack_audit

TEXT = """00000000 <qcs_decoder_block_skel_handle_invoke>:
  0: { allocframe(#0x40) }
  4: { call 0x100 <work> }
00000100 <work>:
  100: { {frame} }
  104: { {tail} }
"""


class StackAuditTest(unittest.TestCase):
    def audit(self, frame, tail="nop"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.txt"
            path.write_text(TEXT.replace("{frame}", frame).replace("{tail}", tail))
            with contextlib.redirect_stdout(io.StringIO()):
                return stack_audit.main(path)

    def test_bounded(self):
        self.assertEqual(self.audit("allocframe(#0x100)"), 0)

    def test_large_frame(self):
        for frame in ("allocframe(#0x4000)", "r29 = add(r29,#-0x4380)"):
            self.assertEqual(self.audit(frame), 1)

    def test_unbounded(self):
        for tail in ("callr r2", "call 0x0 <qcs_decoder_block_skel_handle_invoke>", "r29 = sub(r29,r3)"):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.audit("allocframe(#0x8)", tail)


if __name__ == "__main__":
    unittest.main()
