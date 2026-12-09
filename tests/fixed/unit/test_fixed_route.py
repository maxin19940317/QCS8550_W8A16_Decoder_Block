"""Host tests of the fixed-route C code: integer kernels against the reference, and the block transaction."""
import array
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import prepare_fixed_inputs as fixed
from run_qnn_reference import CONTRACT
from fixed.unit.test_prepare_fixed_inputs import FakeEvidence

FLAGS = ["-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
DSP = ROOT / "src" / "fixed" / "dsp"
COMMON = ROOT / "src" / "common"


class RunnableEvidence(FakeEvidence):
    """Fake evidence whose weights and constants the block accepts."""

    def __init__(self, contract):
        super().__init__(contract)
        o_in_zero = self.tensors["constants", "o_in_zero"]
        o_in_zero[1][:] = array.array("H", [0]) * 896
        o_in_zero[0]["encoding"] = {"scale": 1e-9, "offset": 0}
        for name, _ in fixed.CONSTANTS:
            if name != "o_in_zero":
                self.entry("constants", name)["encoding"] = {"scale": 1e-3, "offset": -100}

    def weight_image(self, projection):
        rng = random.Random(projection)
        for name, rows, width in fixed.PROJECTIONS:
            if name == projection:
                codes = array.array("b", [rng.randint(-127, 127) for _ in range(4099)])
                codes = (codes * (rows * width // 4099 + 1))[:rows * width]
                return codes.tobytes() + array.array("f", [0.002]).tobytes() * rows, [rows, width]
        raise KeyError(projection)


class FixedRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, str(cls.build))

    def kernel_test(self, name, mutation=None):
        flags = ["-DFIXED_MUTATION={}".format(mutation)] if mutation else []
        objects = self.build / (name + ".o")
        subprocess.run(["gcc", "-std=gnu99", *FLAGS, *flags, "-c", str(DSP / "fixed_kernels.c"),
                        "-o", str(objects)], check=True)
        binary = self.build / name
        subprocess.run(["g++", "-std=c++17", *FLAGS, "-I", str(ROOT / "tools/fixed/qnn_fixed"), "-I", str(DSP), "-I", str(COMMON),
                        str(ROOT / "tests/fixed/unit/test_fixed_kernels.cpp"), str(objects), "-o", str(binary)], check=True)
        return subprocess.run([str(binary)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_integer_kernels_give_the_reference_codes(self):
        run = self.kernel_test("kernels")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_missing_rules_are_detected(self):
        for mutation in (1, 2):  # No 256 truncation; no parity term in the K/V conversion.
            with self.subTest(mutation=mutation):
                run = self.kernel_test("mutation{}".format(mutation), mutation)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(b"FAIL", run.stderr)

    def test_block_commits_all_or_nothing(self):
        images = fixed.build(RunnableEvidence(json.loads(CONTRACT.read_text())),
                             json.loads(CONTRACT.read_text()))
        paths = []
        for name in ("fixed_weights.bin", "fixed_c512.bin", "fixed_c4096.bin"):
            (self.build / name).write_bytes(images[name])
            paths.append(str(self.build / name))
        binary = self.build / "block"
        subprocess.run(["gcc", "-std=gnu99", *FLAGS, "-I", str(DSP), "-I", str(COMMON), str(DSP / "fixed_kernels.c"),
                        str(DSP / "fixed_block.c"), str(DSP / "fixed_project.c"),
                        str(DSP / "fixed_attention.c"),
                        str(ROOT / "tests/fixed/unit/test_fixed_block.c"), "-lm",
                        "-o", str(binary)], check=True)
        run = subprocess.run([str(binary), *paths], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
