import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "src" / "common"
DSP = ROOT / "src" / "dynamic" / "dsp"


class DefaultConfigurationTest(unittest.TestCase):
    def compile_backend_probe(self, flags, source: str) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "probe.c"
            probe.write_text(source, encoding="utf-8")
            return subprocess.run(
                ["gcc", "-std=c11", "-I", str(COMMON), *flags, "-c", str(probe),
                 "-o", str(Path(directory) / "probe.o")],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )

    def test_dynamic_build_defaults_to_hmx_projections(self) -> None:
        result = self.compile_backend_probe([], """
#include "decoder_block.h"
#ifndef DECODER_BLOCK_HMX
#error dynamic default must enable HMX projections
#endif
_Static_assert(DECODER_BLOCK_BACKEND == DECODER_BLOCK_BACKEND_HMX, "wrong default backend");
""")
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_hvx_projection_reference_requires_an_explicit_switch(self) -> None:
        result = self.compile_backend_probe(["-DDECODER_BLOCK_LINEAR_HVX"], """
#include "decoder_block.h"
#ifdef DECODER_BLOCK_HMX
#error HVX projection reference must disable HMX projections
#endif
_Static_assert(DECODER_BLOCK_BACKEND == DECODER_BLOCK_HVX, "wrong reference backend");
""")
        self.assertEqual(result.returncode, 0, result.stdout)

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
