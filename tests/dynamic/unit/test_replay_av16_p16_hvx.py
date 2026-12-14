import unittest
from pathlib import Path
from unittest.mock import patch

import replay_av16_p16_hvx


class P16ReplayTest(unittest.TestCase):
    def test_unregistered_evidence_is_rejected(self):
        with patch.object(replay_av16_p16_hvx, "hashes", return_value={}), \
                patch.object(Path, "read_bytes", return_value=b"unregistered"):
            with self.assertRaisesRegex(ValueError, "archive identity"):
                replay_av16_p16_hvx.replay(Path("candidate.tar.gz"), Path("reference.tar.gz"),
                                           Path("baseline.tar.gz"))


if __name__ == "__main__":
    unittest.main()
