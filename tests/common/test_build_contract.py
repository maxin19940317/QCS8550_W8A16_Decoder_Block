import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "scripts" / "build.sh"


class BuildContractTest(unittest.TestCase):
    def test_projection_chunk_and_producer_profile_require_pipeline(self) -> None:
        for option in (
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=128",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=512",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=64",
            "-DDECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_COPY4",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL",
            "-DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS=2",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS=8",
            "-DDECODER_BLOCK_FIXED_T512_RMS_PROFILE",
            "-DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK",
            "-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK",
            "-DDECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8",
            "-DDECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT",
        ):
            result = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), option],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("usage:", result.stdout)
            self.assertNotIn("under build", result.stdout)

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
        self.assertIn("perf_profile=regression_default", text)
        self.assertIn("perf_profile=qnn_burst_vote", text)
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

    def test_fixed_memory_trace_requires_profile_and_complete_prefill(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        trace = "-DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE"
        for switches, expected in (
            ((route, t512, "--profile", trace), "under build"),
            ((route, t512, trace), "usage"),
            (("--profile", trace), "usage"),
            ((route, t512, "--profile", trace, trace), "usage"),
            ((route, t512, "--profile", trace, "-DDECODER_BLOCK_FIXED_T512_DUMP=1"), "usage"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_fixed_t512_experiments_require_fixed_t512(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        for flag in ("-DDECODER_BLOCK_FIXED_T512_AV_PREFIX",
                     "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
                     "-DDECODER_BLOCK_FIXED_T512_SCORE_LUT",
                     "-DDECODER_BLOCK_FIXED_T512_QK_INTEGER",
                     "-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER",
                     "-DDECODER_BLOCK_FIXED_T512_ROPE_MAP",
                     "-DDECODER_BLOCK_FIXED_T512_ROPE_INPLACE"):
            for switches, expected in (
                ((route, t512, flag), "under build"),
                ((flag,), "usage"),
                ((route, flag), "usage"),
                ((route, t512, flag, flag), "usage"),
            ):
                with self.subTest(switches=switches):
                    result = subprocess.run(
                        ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(expected, result.stdout)

    def test_fixed_t512_rope_integer_requires_map(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        mapping = "-DDECODER_BLOCK_FIXED_T512_ROPE_MAP"
        for flag in ("-DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER",
                     "-DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER"):
            for switches, expected in (
                ((route, t512, mapping, flag), "under build"),
                ((route, t512, flag), "usage"),
                ((route, t512, mapping, flag, flag), "usage"),
            ):
                with self.subTest(switches=switches):
                    result = subprocess.run(
                        ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(expected, result.stdout)

    def test_fixed_t512_kv_panels_require_av_prefix(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        prefix = "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX"
        panels = "-DDECODER_BLOCK_FIXED_T512_KV_PANELS"
        for switches, expected in (
            ((route, t512, prefix, panels), "under build"),
            ((route, t512, panels), "usage"),
            ((route, t512, prefix, panels, panels), "usage"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_fixed_t512_ffn_group_requires_complete_fixed_prefill(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        group = "-DDECODER_BLOCK_FIXED_T512_FFN_GROUP="
        cases = (
            ((fixed, prefill, group + "4"), "under build"),
            ((fixed, prefill, group + "8"), "under build"),
            ((fixed, group + "4"), "usage"),
            ((group + "8",), "usage"),
            ((fixed, prefill, group + "2"), "usage"),
            ((fixed, prefill, group + "4", group + "8"), "usage"),
            ((fixed, prefill, group + "4", "-DDECODER_BLOCK_FIXED_T512_DUMP=7"), "usage"),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_input_candidates_require_their_dependencies(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        scan = "-DDECODER_BLOCK_FIXED_T512_INPUT_HVX"
        encode = "-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL"
        cached_workers = ("-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
                          "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
                          "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
                          "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS")
        for args, expected in (
            ((scan,), "usage"),
            ((fixed, prefill, scan), "under build"),
            ((fixed, prefill, encode), "usage"),
            ((fixed, prefill, *cached_workers, encode), "under build"),
            ((fixed, prefill, *cached_workers, scan, encode), "under build"),
        ):
            with self.subTest(args=args):
                result = subprocess.run(["bash", str(BUILD), str(ROOT / "outside-build"), *args],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_av_panel_is_explicit_and_fixed_only(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        panel = "-DDECODER_BLOCK_FIXED_T512_AV_PANEL"
        for flags, expected in (
            ((panel,), "usage"),
            ((fixed, panel), "usage"),
            ((fixed, prefill, panel), "under build"),
            ((fixed, prefill, panel, panel), "usage"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_qk_block_lookup_requires_integer_qk(self) -> None:
        base = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512")
        lookup = "-DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT"
        integer = "-DDECODER_BLOCK_FIXED_T512_QK_INTEGER"
        cases = (
            ((lookup,), "usage"),
            ((*base, lookup), "usage"),
            ((*base, integer, lookup), "under build"),
            ((*base, integer, lookup, lookup), "usage"),
        )
        for args, expected in cases:
            with self.subTest(args=args):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *args],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_av_block_lookup_is_fixed_t512_only(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        lookup = "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT"
        cases = (
            ((lookup,), "usage"),
            ((fixed, lookup), "usage"),
            ((fixed, prefill, lookup), "under build"),
            ((fixed, prefill, lookup, lookup), "usage"),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_parallel_rows_require_scalar_cached_projection(self) -> None:
        base = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512",
                "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE", "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER")
        parallel = "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS"
        cached = "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED"
        for extra, expected in (
            ((parallel,), "usage"),
            ((cached, parallel), "under build"),
            ((cached, parallel, "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX"), "usage"),
            ((cached, parallel, "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX",
              "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"), "under build"),
            ((cached, parallel, "--profile", "-DDECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE"), "usage"),
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *base, *extra],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_parallel_swiglu_requires_integer_and_workers(self) -> None:
        base = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512")
        workers = ("-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
                   "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS")
        integer = "-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER"
        parallel = "-DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL"
        for flags, expected in (
            ((parallel,), "usage"),
            ((*base, parallel), "usage"),
            ((*base, *workers, parallel), "usage"),
            ((*base, integer, parallel), "usage"),
            ((*base, *workers, integer, parallel), "under build"),
            ((*base, *workers, integer, parallel, parallel), "usage"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_integer_requires_precompute(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        precompute = "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE"
        integer = "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER"
        for switches, expected in (
            ((route, t512, precompute, integer), "under build"),
            ((route, t512, integer), "usage"),
            ((route, t512, precompute, integer, integer), "usage"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_fixed_t512_wide_av_lookup_requires_block_lookup(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        lookup = "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT"
        wide = "-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE"
        cases = (
            ((wide,), "usage"),
            ((fixed, prefill, wide), "usage"),
            ((fixed, prefill, lookup, wide, wide), "usage"),
            ((fixed, prefill, lookup, wide), "under build"),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_direct_softmax_lookup_is_fixed_t512_only(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        direct = "-DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP"
        cases = (
            ((direct,), "usage"),
            ((fixed, direct), "usage"),
            ((fixed, prefill, direct, direct), "usage"),
            ((fixed, prefill, direct), "under build"),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_av_zero_offset_requires_prefix_and_block_lookup(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        prefix = "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX"
        lookup = "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT"
        zp0 = "-DDECODER_BLOCK_FIXED_T512_AV_ZP0"
        for flags, expected in (
            ((zp0,), "usage"),
            ((fixed, prefill, prefix, zp0), "usage"),
            ((fixed, prefill, lookup, zp0), "usage"),
            ((fixed, prefill, prefix, lookup, zp0, zp0), "usage"),
            ((fixed, prefill, prefix, lookup, zp0), "under build"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_int32_projection_blocks_requires_cached_non_direct(self) -> None:
        fixed = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        prefill = "-DDECODER_BLOCK_FIXED_T512"
        precompute = "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE"
        integer = "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER"
        cached = "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED"
        direct = "-DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT"
        blocks = "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"
        for flags, expected in (
            ((blocks,), "usage"),
            ((fixed, prefill, precompute, integer, blocks), "usage"),
            ((fixed, prefill, precompute, integer, cached, direct, blocks), "usage"),
            ((fixed, prefill, precompute, integer, cached,
              "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX", blocks), "under build"),
            ((fixed, prefill, precompute, integer, cached, blocks, blocks), "usage"),
            ((fixed, prefill, precompute, integer, cached, blocks), "under build"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_fixed_t512_projection_cache_hvx_and_detail_require_dependencies(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        precompute = "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE"
        integer = "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER"
        cache = "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED"
        hvx = "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX"
        detail = "-DDECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE"
        for switches, expected in (
            ((route, t512, precompute, integer, cache, hvx), "under build"),
            ((route, t512, precompute, integer, hvx), "usage"),
            ((route, t512, precompute, cache), "usage"),
            ((route, t512, precompute, integer, cache, hvx, hvx), "usage"),
            ((route, t512, precompute, detail), "usage"),
            (("--profile", route, t512, precompute, detail), "under build"),
            (("--profile", route, t512, detail), "usage"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_fixed_t512_direct_projection_requires_cached_scalar_path(self) -> None:
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        t512 = "-DDECODER_BLOCK_FIXED_T512"
        precompute = "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE"
        integer = "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER"
        cached = "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED"
        direct = "-DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT"
        hvx = "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX"
        for switches, expected in (
            ((direct,), "usage"),
            ((route, t512, direct), "usage"),
            ((route, t512, precompute, integer, direct), "usage"),
            ((route, t512, precompute, integer, cached, direct), "under build"),
            ((route, t512, precompute, integer, cached, direct, hvx), "usage"),
            ((route, t512, precompute, integer, cached, direct, direct), "usage"),
        ):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stdout)

    def test_fixed_decode_hmx_projection_is_explicit_and_incompatible_with_t512(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_HMX_PROJ"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, "-DDECODER_BLOCK_FIXED_T512")):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_burst_vote_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_PERF_BURST"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_softmax_lut_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_SOFTMAX_LUT"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("perf_profile+='_softmax_lut'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag,
             "-DDECODER_BLOCK_FIXED_PERF_BURST"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_softmax_lut_max_hvx_requires_lut_and_fixed_route(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        lut = "-DDECODER_BLOCK_FIXED_SOFTMAX_LUT"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn("perf_profile+='_softmax_lut_max_hvx'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, lut, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag), (route, lut, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_attention_lut_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_attn_scale_mask_lut'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag,
             "-DDECODER_BLOCK_FIXED_PERF_BURST"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_qk_fast_code_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_QK_FAST_CODE"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_qk_fast_code'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag,
             "-DDECODER_BLOCK_FIXED_PERF_BURST"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_qk_unroll4_is_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_QK_UNROLL4"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_qk_reduce4_requires_unroll4_and_fixed_route(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_QK_REDUCE4"
        unroll4 = "-DDECODER_BLOCK_FIXED_QK_UNROLL4"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, unroll4, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag), (route, flag, unroll4, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_qk_headpair_requires_reduce4_and_fixed_route(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_QK_HEADPAIR"
        reduce4 = "-DDECODER_BLOCK_FIXED_QK_REDUCE4"
        unroll4 = "-DDECODER_BLOCK_FIXED_QK_UNROLL4"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, unroll4, reduce4, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, unroll4, flag), (route, unroll4, reduce4, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_proj_fast_code_is_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_PROJ_FAST_CODE"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_proj_multiplier_cache_is_fixed_only_and_not_hmx(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        hmx = "-DDECODER_BLOCK_FIXED_HMX_PROJ"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_proj_multiplier_cache'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag), (route, flag, hmx)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_softmax_fast_code_requires_the_lut_and_is_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        softmax_lut = "-DDECODER_BLOCK_FIXED_SOFTMAX_LUT"
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag, softmax_lut],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag), (route, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_softmax_reciprocal_sum_requires_fast_lut_and_is_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        softmax_lut = "-DDECODER_BLOCK_FIXED_SOFTMAX_LUT"
        softmax_fast = "-DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_softmax_recip_sum'", text)
        for switches in ((flag,), (route, flag), (route, softmax_lut, softmax_fast, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_qk_prefetch_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_QK_PREFETCH"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_qk_prefetch'", text)
        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("usage", result.stdout)

    def test_fixed_rope_mul_cache_is_explicit_and_fixed_only(self) -> None:
        flag = "-DDECODER_BLOCK_FIXED_ROPE_MUL_CACHE"
        route = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        text = BUILD.read_text(encoding="utf-8")
        self.assertIn(flag, text)
        self.assertIn("perf_profile+='_rope_mul_cache'", text)
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), route, flag],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)

        for switches in ((flag,), (route, flag, flag)):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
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

    def test_fixed_t512_proj_weight_dma_switches_are_explicit_and_mutually_exclusive(self) -> None:
        sync_flag = "-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC"
        async_flag = "-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC"
        base = (
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16",
            "-DDECODER_BLOCK_FIXED_T512",
            "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE",
        )
        for flag in (sync_flag, async_flag):
            accepted = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *base, flag],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(accepted.returncode, 2)
            self.assertIn("under build", accepted.stdout)
        # Mutual exclusion and missing pipeline dependency must fail with usage
        for switches in (
            (*base, sync_flag, async_flag),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512", sync_flag),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512", async_flag),
        ):
            rejected = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("usage", rejected.stdout)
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

    def test_fixed_t512_swiglu_vtcm_lut_contract(self) -> None:
        vtcm = "-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT"
        lut8 = "-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8"
        base = (
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16",
            "-DDECODER_BLOCK_FIXED_T512",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
            "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
            "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT",
            "-DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL",
        )
        accepted = subprocess.run(
            ["bash", str(BUILD), str(ROOT / "outside-build"), *base, vtcm],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        self.assertEqual(accepted.returncode, 2)
        self.assertIn("under build", accepted.stdout)
        for switches in (
            (*base, vtcm, lut8),
            (*base, lut8, vtcm),
            ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512", vtcm),
        ):
            rejected = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *switches],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("usage", rejected.stdout)

    def test_fixed_t512_r13_softmax_vtcm_and_av_epilogue_opt_dependencies(self) -> None:
        t512 = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512")
        sm_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_AV_PANEL", "-DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT")
        sm_vtcm = "-DDECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT"
        sm_direct = "-DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP"
        av_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX", "-DDECODER_BLOCK_FIXED_T512_AV_ZP0",
                   "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT", "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX")
        av_opt = "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT"
        for ok_flags in ((*sm_base, sm_vtcm), (*av_base, av_opt)):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *ok_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("under build", res.stdout)
        for bad_flags in (
            (*sm_base, sm_vtcm, sm_direct),
            (*t512, sm_vtcm),
            (*t512, av_opt),
        ):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *bad_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("usage", res.stdout)

    def test_fixed_t512_r14_hotspot_experiment_dependencies(self) -> None:
        t512 = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512")
        rms_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS",
                    "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE", "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
                    "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
                    "-DDECODER_BLOCK_FIXED_T512_RMS_HVX", "-DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM",
                    "-DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD", "-DDECODER_BLOCK_FIXED_T512_RMS_OPT",
                    "-DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK", "-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK")
        rms_opt = "-DDECODER_BLOCK_FIXED_T512_RMS_FALLBACK_OPT"
        qk_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE", "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED", "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_HVX", "-DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE",
                   "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA", "-DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE",
                   "-DDECODER_BLOCK_FIXED_T512_SCORE_LUT", "-DDECODER_BLOCK_FIXED_T512_QK_INTEGER",
                   "-DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT", "-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE",
                   "-DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT", "-DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT",
                   "-DDECODER_BLOCK_FIXED_T512_QK_PIPELINE")
        qk_opt = "-DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT"
        av_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX", "-DDECODER_BLOCK_FIXED_T512_AV_ZP0",
                   "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT", "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX")
        av_opt = "-DDECODER_BLOCK_FIXED_T512_AV_ROW64_OPT"
        for ok_flags in ((*rms_base, rms_opt), (*qk_base, qk_opt), (*av_base, av_opt)):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *ok_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("under build", res.stdout)
        for bad_flags in (
            (*t512, rms_opt),
            (*t512, qk_opt),
            (*t512, av_opt),
            (*av_base, av_opt, "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT"),
        ):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *bad_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("usage", res.stdout)

    def test_fixed_t512_r15_commit_and_av_requant_merge_dependencies(self) -> None:
        t512 = ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512")
        par_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE",
                    "-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER",
                    "-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED",
                    "-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS")
        commit_opt = "-DDECODER_BLOCK_FIXED_T512_COMMIT_OPT"
        av_base = (*t512, "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX", "-DDECODER_BLOCK_FIXED_T512_AV_ZP0",
                   "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT", "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX")
        av_merge = "-DDECODER_BLOCK_FIXED_T512_AV_REQUANT_MERGE"
        for ok_flags in ((*par_base, commit_opt), (*av_base, av_merge)):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *ok_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("under build", res.stdout)
        for bad_flags in (
            (*t512, commit_opt),
            (*t512, av_merge),
            (*av_base, av_merge, "-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT"),
            (*av_base, av_merge, "-DDECODER_BLOCK_FIXED_T512_AV_ROW64_OPT"),
        ):
            res = subprocess.run(
                ["bash", str(BUILD), str(ROOT / "outside-build"), *bad_flags],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("usage", res.stdout)

    def test_diagnostic_idl_method_is_defined_by_the_ordinary_dynamic_service(self) -> None:
        service = (ROOT / "src/dynamic/rpc/service.c").read_text(encoding="utf-8")
        self.assertIn("int qcs_decoder_block_read_dump(", service)
        self.assertRegex(service, r"qcs_decoder_block_read_dump[\s\S]+return AEE_EBADPARM;")


if __name__ == "__main__":
    unittest.main()
