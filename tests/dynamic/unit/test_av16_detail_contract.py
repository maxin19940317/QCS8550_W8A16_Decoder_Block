import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "src/common/decoder_block.h"
HOST = ROOT / "src/dynamic/host/profile.c"
BUILD = ROOT / "scripts/build.sh"
FLAG = "DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL"


class DetailContractTest(unittest.TestCase):
    def compile_header(self, flags):
        return subprocess.run(
            ["gcc", "-std=c11", "-fsyntax-only", "-x", "c",
             *["-D" + flag for flag in flags], str(HEADER)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )

    def test_flag_requires_fused_four_worker_profile(self):
        flags = ["DECODER_BLOCK_PROFILE", "DECODER_BLOCK_T512_PREFILL_64",
                 "DECODER_BLOCK_T512_ATTN_BATCH=3", "DECODER_BLOCK_T512_SOFTMAX_HVX",
                 "DECODER_BLOCK_T512_AV16_HMX", "DECODER_BLOCK_T512_AV16_P16_HVX",
                 "DECODER_BLOCK_T512_AV16_FUSED_P16", "DECODER_BLOCK_T512_AV16_TIMING", FLAG]
        self.assertIn("-D" + FLAG, BUILD.read_text())
        self.assertEqual(self.compile_header(flags).returncode, 0)
        for missing in ("DECODER_BLOCK_PROFILE", "DECODER_BLOCK_T512_AV16_TIMING",
                        "DECODER_BLOCK_T512_AV16_FUSED_P16"):
            result = self.compile_header([flag for flag in flags if flag != missing])
            self.assertNotEqual(result.returncode, 0, missing)
        self.assertNotEqual(self.compile_header(flags + ["DECODER_BLOCK_ATTN_WORKERS=1"]).returncode, 0)

    def test_tsv_columns_follow_response_order(self):
        text = HOST.read_text()
        names = re.findall(r"\\t(av16_w[0-3]_[a-z0-9_]+)", text)
        fields = ("max", "short", "prep", "qh", "fallback", "pack", "tail", "total",
                  "rows", "short_rows", "long_rows", "elements", "tail_elements",
                  "fallback_rows", "reserved0", "reserved1")
        self.assertEqual(names, ["av16_w%d_%s" % (worker, field)
                                 for worker in range(4) for field in fields])
        self.assertIn("reply.av16_detail[p][f]", text)


if __name__ == "__main__":
    unittest.main()
