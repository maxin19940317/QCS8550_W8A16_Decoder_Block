import io
from pathlib import Path
import tarfile
import unittest
from unittest import mock

from replay_av16 import accuracy, read_archive, replay


class ReplayAv16Test(unittest.TestCase):
    def test_bad_archive_hash_rejected_before_open(self):
        manifest = b"abc  source/file.tar.gz\n"
        with mock.patch("pathlib.Path.read_bytes", side_effect=[manifest, b"wrong"]), \
                mock.patch("replay_av16.read_archive") as read:
            with self.assertRaisesRegex(ValueError, "archive manifest"):
                replay(Path("file.tar.gz"), Path("ref.tar.gz"))
            read.assert_not_called()

    def test_wrong_hidden_shape_rejected(self):
        with self.assertRaisesRegex(ValueError, "hidden shape"):
            accuracy(b"\0" * 4, b"\0" * 4)

    def test_duplicate_archive_entry_rejected(self):
        content = io.BytesIO()
        with tarfile.open(fileobj=content, mode="w:gz") as archive:
            for value in (b"one", b"two"):
                member = tarfile.TarInfo("duplicate")
                member.size = len(value)
                archive.addfile(member, io.BytesIO(value))
        with mock.patch("tarfile.open", side_effect=lambda *a, **k: tarfile.TarFile.open(
                fileobj=io.BytesIO(content.getvalue()), mode="r:gz")):
            with self.assertRaisesRegex(ValueError, "duplicate member"):
                read_archive(Path("ignored.tar.gz"))


if __name__ == "__main__":
    unittest.main()
