import unittest

from replay_t512_proj_blocks import flags


class ReplayProjectionBlocksTest(unittest.TestCase):
    def test_flags_preserve_order_and_duplicate(self):
        identity = b"route x\ndsp_flags -mhmx -DTEST -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32\n"
        self.assertEqual(flags(identity),
                         ["-mhmx", "-DTEST", "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"])


if __name__ == "__main__":
    unittest.main()
