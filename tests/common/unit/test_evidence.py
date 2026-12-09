"""Device evidence counts only when the manifest lists it and it still passes when judged again."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import evidence
import summarize
from verify_bundle import manifest_group, manifest_inputs
from common.unit import test_summarize as fixture


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        fixture.fake_run(self.root)
        self.assertTrue(fixture.judge(self.root)[0])
        self.manifest = self.root / "manifest.sha256"

    def pack(self, name="a.tar.gz", listed=True):
        archive = self.root / name
        line = evidence.pack(self.root / "run", self.root / "out", archive)
        self.manifest.write_text(line + "\n" if listed else "0" * 64 + "  weights.bin\n")
        return archive

    def verify(self, archive):
        with mock.patch.object(evidence, "MANIFEST", self.manifest), \
                mock.patch.dict(summarize.SCENES, fixture.SCENES, clear=True), \
                contextlib.redirect_stdout(io.StringIO()):
            evidence.verify(archive, self.root / "ref")

    def test_listed_archive_verifies_and_is_reproducible(self):
        first = self.pack("b.tar.gz").read_bytes()
        (self.root / "b.tar.gz").unlink()
        archive = self.pack("b.tar.gz")
        self.assertEqual(archive.read_bytes(), first)
        self.verify(archive)

    def test_unlisted_or_changed_archive_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.verify(self.pack(listed=False))
        archive = self.pack("c.tar.gz")
        archive.write_bytes(archive.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.verify(archive)

    def test_listed_archive_with_edited_table_is_rejected(self):
        fixture.replace(self.root / "out/timing.tsv", "short", "SHORT")
        with self.assertRaisesRegex(ValueError, "timing.tsv"):
            self.verify(self.pack())

    def test_failed_run_cannot_be_archived(self):
        fixture.replace(self.root / "out/verdict.tsv", "acceptance\tPASS", "acceptance\tFAIL")
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.pack()

    def test_interrupted_pack_leaves_no_archive(self):
        add = evidence.tarfile.TarFile.add
        for error in (OSError("disk full"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                calls = []

                def fail_second(tar, *args, **kwargs):
                    calls.append(args)
                    if len(calls) > 1:
                        raise error
                    add(tar, *args, **kwargs)

                with mock.patch.object(evidence.tarfile.TarFile, "add", fail_second):
                    with self.assertRaises(type(error)):
                        self.pack()
                self.assertEqual(len(calls), 2)
                self.assertFalse((self.root / "a.tar.gz").exists())

    def test_existing_archive_is_kept(self):
        (self.root / "a.tar.gz").write_bytes(b"earlier")
        with self.assertRaises(FileExistsError):
            self.pack()
        self.assertEqual((self.root / "a.tar.gz").read_bytes(), b"earlier")

    def test_evidence_entries_are_not_inputs(self):
        self.manifest.write_text("0" * 64 + "  weights.bin\n" + "1" * 64 + "  evidence/run.tar.gz\n")
        self.assertEqual(list(manifest_inputs(self.manifest)), ["weights.bin"])
        self.manifest.write_text("0" * 64 + "  other/run.tar.gz\n")
        with self.assertRaises(ValueError):
            manifest_inputs(self.manifest)

    def test_manifest_namespaces_are_disjoint(self):
        self.manifest.write_text(
            "0" * 64 + "  weights.bin\n" +
            "1" * 64 + "  evidence/formal.tar.gz\n" +
            "2" * 64 + "  source/model.safetensors\n" +
            "3" * 64 + "  qnn-evidence/boundaries.tar.gz\n" +
            "4" * 64 + "  fixed/fixed_c512.bin\n")
        self.assertEqual(manifest_inputs(self.manifest), {"weights.bin": "0" * 64})
        self.assertEqual(manifest_group(self.manifest, "source"), {"model.safetensors": "2" * 64})
        self.assertEqual(manifest_group(self.manifest, "qnn-evidence"), {"boundaries.tar.gz": "3" * 64})
        self.assertEqual(manifest_group(self.manifest, "fixed"), {"fixed_c512.bin": "4" * 64})
        with self.assertRaises(ValueError):
            manifest_group(self.manifest, "other")
        for bad in ("source/a/b", "qnn-evidence/", "sources/a"):
            self.manifest.write_text("0" * 64 + "  " + bad + "\n")
            with self.assertRaises(ValueError):
                manifest_inputs(self.manifest)
        self.manifest.write_text(("0" * 64 + "  source/a\n") * 2)
        with self.assertRaises(ValueError):
            manifest_group(self.manifest, "source")


if __name__ == "__main__":
    unittest.main()
