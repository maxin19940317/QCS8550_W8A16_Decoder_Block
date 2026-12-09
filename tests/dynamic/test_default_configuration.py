import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "src" / "common"
DSP = ROOT / "src" / "dynamic" / "dsp"


class DefaultConfigurationTest(unittest.TestCase):
    def test_promoted_defaults_are_explicit(self) -> None:
        header = (COMMON / "decoder_block.h").read_text(encoding="utf-8")
        implementation = (DSP / "decoder_block.c").read_text(encoding="utf-8")
        self.assertIn("#define DECODER_BLOCK_GATE_UP_WORKERS 4", header)
        self.assertIn("#define DECODER_BLOCK_DOWN_WORKERS 4", header)
        self.assertIn("#define DECODER_BLOCK_PREFILL_BLOCK 8", header)
        self.assertRegex(header, r"#define DECODER_BLOCK_FFN_WORKERS 4")
        self.assertIn("#define DECODER_BLOCK_ATTN_WORKERS 4", header)
        self.assertIn("#define DECODER_BLOCK_ATTN_PARALLEL_ROWS 64", header)
        self.assertIn("DECODER_BLOCK_ATTN_VECTOR_PREFETCH", implementation)
        self.assertNotRegex(header, re.compile(r"^#define DECODER_BLOCK_FFN_DECODE\b", re.MULTILINE))

    def test_production_sources_have_no_legacy_identifiers(self) -> None:
        forbidden = re.compile(r"B1_|b1_|qcs_w8b1|\bW7\b|Q8_0")
        failures = []
        for path in sorted([*COMMON.glob("*"), *DSP.glob("*")]):
            if path.suffix not in (".c", ".h"):
                continue
            match = forbidden.search(path.read_text(encoding="utf-8"))
            if match:
                failures.append("{}:{}".format(path.name, match.group(0)))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
