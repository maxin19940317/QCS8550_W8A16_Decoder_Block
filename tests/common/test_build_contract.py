import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "scripts" / "build.sh"


class BuildContractTest(unittest.TestCase):
    def test_build_identity_and_paths_are_current(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("Hexagon_SDK/6.6.0.0", text)
        self.assertIn("HEXAGON_Tools/19.0.07", text)
        self.assertIn("android-ndk-r25c", text)
        self.assertIn("-mcpu=hexagonv73", text)
        self.assertIn("-fno-fast-math", text)
        self.assertIn("-ffp-contract=off", text)
        self.assertIn("-DDECODER_BLOCK_T512_ATTN_BATCH=[1234]", text)
        self.assertIn("src/common", text)
        self.assertIn("src/$routedir/dsp", text)
        self.assertIn("src/$routedir/host", text)
        self.assertIn("src/$routedir/rpc", text)
        self.assertIn("qcs_decoder_block.idl", text)
        for legacy in ("w7", "b1", "qcs_w8b1", "Q8_0"):
            self.assertIsNone(re.search(rf"(?<![A-Za-z0-9_]){re.escape(legacy)}(?![A-Za-z0-9_])", text))

    def test_default_and_profile_are_separate(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("--profile", text)
        self.assertIn("DECODER_BLOCK_PROFILE", text)
        result = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build")],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("under build", result.stdout)

    def test_t512_softmax_switch_is_explicit_and_dynamic_only(self) -> None:
        flag = "-DDECODER_BLOCK_T512_SOFTMAX_HVX"
        result = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("under build", result.stdout)
        result = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), flag,
             "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage", result.stdout)

    def test_hmx_default_and_hvx_reference_switch_are_mutually_exclusive(self) -> None:
        hvx = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), "-DDECODER_BLOCK_LINEAR_HVX"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        self.assertEqual(hvx.returncode, 2)
        self.assertIn("under build", hvx.stdout)

        conflict = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"),
             "-DDECODER_BLOCK_HMX", "-DDECODER_BLOCK_LINEAR_HVX"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("usage", conflict.stdout)

    def test_the_fixed_route_is_built_alone(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("route=dynamic_a16_v1", text)
        self.assertIn("route=qnn_aligned_fixed_a16_v1", text)
        self.assertIn("performance_profile regression_default\\n", text)
        flag = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        for extra, expected in (((flag,), "under build"), ((flag, "--profile"), "under build"),
                                ((flag, "-DDECODER_BLOCK_MT_AB"), "usage")):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *extra],
                    universal_newlines=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_t512_input_candidates_are_fixed_only(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        scan = "-DDECODER_BLOCK_FIXED_T512_INPUT_HVX"
        parallel = "-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL"
        cases = (((scan,), "usage"), ((fixed, parallel), "usage"),
                 ((fixed, prefill, scan, parallel), "under build"))
        for args, expected in cases:
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *args],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_is_explicit_and_fixed_only(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        flag = "-DDECODER_BLOCK_FIXED_T512"
        self.assertIn(flag, text)
        self.assertIn("fixed_prefill_hmx.c", text)
        self.assertIn("libhexkl_micro.a", text)
        self.assertRegex(text, r"route == qnn_aligned_fixed_a16_v1.*fixed_t512")

        for switches in (
            (flag,),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_T512_SOFTMAX_HVX"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_t512_dump_selects_exactly_one_tensor_and_requires_t512(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("-DDECODER_BLOCK_FIXED_T512_DUMP=[1-9]", text)
        for switches in (
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512_DUMP=1"),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512",
             "-DDECODER_BLOCK_FIXED_T512_DUMP=18"),
        ):
            result = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("usage", result.stdout)

    def test_fixed_next_dump_is_explicit_and_bounded(self) -> None:
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("-DDECODER_BLOCK_FIXED_NEXT_DUMP=[1-9]", text)
        self.assertIn("-DDECODER_BLOCK_FIXED_NEXT_DUMP=1[0-7]", text)
        for switches in (
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_NEXT_DUMP=1"),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512",
             "-DDECODER_BLOCK_FIXED_NEXT_DUMP=18"),
        ):
            result = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("usage", result.stdout)

    def test_diagnostic_idl_method_is_defined_by_the_ordinary_dynamic_service(self) -> None:
        service = (ROOT / "src/dynamic/rpc/service.c").read_text(encoding="utf-8")
        self.assertIn("int qcs_decoder_block_read_dump(", service)
        self.assertRegex(service, r"qcs_decoder_block_read_dump[\s\S]+return AEE_EBADPARM;")


if __name__ == "__main__":
    unittest.main()
