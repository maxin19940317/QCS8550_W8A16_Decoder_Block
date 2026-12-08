"""Raw QNN evidence counts only when the manifest lists the archive and every record in it checks out."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import qnn_evidence
from run_device import digest


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payloads():
    return {"graph/context.bin": b"graph",
            "tensors/short_stateful/q_matmul_split.u16": b"\x00\x80" * 896,
            "tensors/weights/q.s8": b"\x01" * 8,
            "tensors/weights/q.scales.f32": b"\x00" * 8}


def metadata():
    return {
        "version": 1,
        "source_commit": "52aae82b78f806693c5601d2700bf591087a5c32",
        "graph_id": "decoder_layer_12",
        "graph_version": "qnn-context-binary-v1",
        "graph_file": "graph/context.bin",
        "graph_sha256": sha(b"graph"),
        "device": {"product": "kalama", "fingerprint": "qti/kalama/fake"},
        "inputs": {"model.safetensors": "f" * 64, "hidden_short.f32": "5" * 64},
        "tensors": [
            {"scenario": "short_stateful", "name": "q_matmul_split",
             "file": "tensors/short_stateful/q_matmul_split.u16", "shape": [1, 896],
             "dtype": "UFIXED_POINT_16", "encoding": {"scale": 0.0001, "offset": -32768}},
            {"scenario": "weights", "name": "q_weight", "file": "tensors/weights/q.s8", "shape": [2, 4],
             "dtype": "SFIXED_POINT_8", "encoding": {"scale_file": "tensors/weights/q.scales.f32"}},
        ],
    }


class QnnEvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.sha256"

    def build(self, meta=None, files=None, hashes=None, extra=(), prefix="qnn-evidence"):
        files = payloads() if files is None else files
        meta = metadata() if meta is None else meta
        content = dict(files, **{"metadata.json": json.dumps(meta).encode()})
        if hashes is None:
            hashes = "".join("{}  {}\n".format(sha(d), n) for n, d in content.items())
        content["files.sha256"] = hashes.encode()
        archive = self.root / "q.tar.gz"
        with tarfile.open(str(archive), "w:gz") as tar:
            for name, data in content.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            for info in extra:
                tar.addfile(info)
        self.manifest.write_text("{}  {}/q.tar.gz\n".format(digest(archive), prefix))
        return archive

    def rejected(self, message, **options):
        with self.assertRaisesRegex(ValueError, message):
            qnn_evidence.verify(self.build(**options), self.manifest)

    def test_complete_archive_returns_its_metadata(self):
        self.assertEqual(qnn_evidence.verify(self.build(), self.manifest), metadata())

    def test_archive_must_be_listed_and_unchanged(self):
        self.rejected("manifest", prefix="evidence")
        archive = self.build()
        archive.write_bytes(archive.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "manifest"):
            qnn_evidence.verify(archive, self.manifest)

    def test_unsafe_members_are_rejected(self):
        link = tarfile.TarInfo("link")
        link.type, link.linkname = tarfile.SYMTYPE, "metadata.json"
        directory = tarfile.TarInfo("tensors")
        directory.type = tarfile.DIRTYPE
        for member in (link, directory, tarfile.TarInfo("../escape"), tarfile.TarInfo("/absolute"),
                       tarfile.TarInfo("metadata.json")):
            with self.subTest(name=member.name):
                self.rejected("unsafe|duplicate", extra=[member])

    def test_hash_list_must_match_the_payloads(self):
        good = "".join("{}  {}\n".format(sha(d), n) for n, d in payloads().items())
        meta = "{}  metadata.json\n".format(sha(json.dumps(metadata()).encode()))
        self.rejected("hash list", hashes=good + good + meta)
        self.rejected("differ", hashes=good + meta + "0" * 64 + "  missing.bin\n")
        self.rejected("differ", hashes=good)
        self.rejected("hash differs", hashes=good.replace(sha(b"graph"), "0" * 64) + meta)

    def test_bad_metadata_is_rejected(self):
        def mutate(change):
            meta = metadata()
            change(meta)
            return meta

        tensor = lambda m: m["tensors"][0]
        cases = {
            "missing field": ("metadata field", lambda m: m.pop("graph_version")),
            "no inputs": ("input", lambda m: m.update(inputs={})),
            "bad input hash": ("input", lambda m: m["inputs"].update({"model.safetensors": "F" * 64})),
            "graph hash": ("graph", lambda m: m.update(graph_sha256="a" * 64)),
            "graph file": ("graph", lambda m: m.update(graph_file="none")),
            "absent graph with null hash": ("graph", lambda m: m.update(graph_file="none", graph_sha256=None)),
            "null graph": ("graph", lambda m: m.update(graph_file=None, graph_sha256=None)),
            "graph file list": ("graph", lambda m: m.update(graph_file=["graph/context.bin"])),
            "duplicate tensor": ("duplicate tensor", lambda m: m["tensors"].append(dict(tensor(m)))),
            "zero dimension": ("shape", lambda m: tensor(m).update(shape=[0, 896])),
            "boolean dimension": ("shape", lambda m: tensor(m).update(shape=[True, 896])),
            "dtype": ("dtype", lambda m: tensor(m).update(dtype="FLOAT_16")),
            "no encoding": ("tensor field", lambda m: tensor(m).pop("encoding")),
            "no offset": ("encoding", lambda m: tensor(m).update(encoding={"scale": 0.1})),
            "zero scale": ("encoding", lambda m: tensor(m).update(encoding={"scale": 0, "offset": 0})),
            "unlisted tensor": ("not listed", lambda m: tensor(m).update(file="tensors/other.u16")),
            "unlisted scales": ("not listed", lambda m: m["tensors"][1].update(encoding={"scale_file": "x"})),
            "size": ("size", lambda m: tensor(m).update(shape=[1, 895])),
        }
        for name, (message, change) in cases.items():
            with self.subTest(name=name):
                self.rejected(message, meta=mutate(change))


if __name__ == "__main__":
    unittest.main()
