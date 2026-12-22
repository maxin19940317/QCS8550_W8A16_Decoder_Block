import unittest

from replay_t512_av_zp0 import identity


class ReplayAvZeroOffsetTest(unittest.TestCase):
    def test_build_identity_accepts_relocated_source_paths(self):
        data = (b"dsp_flags -mhmx -DDECODER_BLOCK_FIXED_T512_AV_ZP0\n"
                + b"a" * 64 + b"  /other/worktree/src/fixed/dsp/fixed_prefill_hmx.c\n"
                + b"b" * 64 + b"  /other/worktree/scripts/build.sh\n"
                + b"c" * 64 + b"  decoder_block_host\n")
        flags, sources, hashes = identity(data)
        self.assertIn("-DDECODER_BLOCK_FIXED_T512_AV_ZP0", flags)
        self.assertEqual(sources["src/fixed/dsp/fixed_prefill_hmx.c"], "a" * 64)
        self.assertEqual(sources["scripts/build.sh"], "b" * 64)
        self.assertEqual(hashes["decoder_block_host"], "c" * 64)

    def test_build_identity_rejects_missing_sources(self):
        with self.assertRaisesRegex(ValueError, "missing source hashes"):
            identity(b"dsp_flags -mhmx\n" + b"a" * 64 + b"  decoder_block_host\n")


if __name__ == "__main__":
    unittest.main()
