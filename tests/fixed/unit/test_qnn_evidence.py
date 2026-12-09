"""Raw QNN evidence counts only when the manifest lists the archive, every payload is anchored in a
pinned committed record and every record in it checks out."""
import array
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import qnn_evidence
from run_device import digest


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tar_of(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


WEIGHT = b"\x01" * 8
GRAPH = tar_of({"q_weight.raw": WEIGHT})
NET = json.dumps({"graph": {"tensors": {"q_weight": {"quant_params": {"axis_scale_offset": {
    "scale_offsets": [{"scale": 0.5}, {"scale": 0.25}]}}}}}}).encode()
SCALES = array.array("f", [0.5, 0.25]).tobytes()
OUTPUT = b"\x00\x80" * 896
LIST = "{}  g/graph.bin\n{}  g/graph_net.json\n".format(sha(GRAPH), sha(NET)).encode()
FREEZE = "source {} build/graphs/identity.txt\n{}  out.u16\n".format(sha(LIST), sha(OUTPUT)).encode()
ROOTS = {"docs/freeze.txt": sha(FREEZE)}


def payloads():
    return {"committed/freeze.txt": FREEZE, "identity.txt": LIST, "g/graph.bin": GRAPH,
            "g/graph_net.json": NET, "out.u16": OUTPUT, "q.s8": WEIGHT, "q.scales.f32": SCALES}


def metadata():
    return {
        "version": 2,
        "source_commit": qnn_evidence.SOURCE_COMMIT,
        "graphs": [{"id": "g", "file": "g/graph.bin", "net": "g/graph_net.json", "sha256": sha(GRAPH)}],
        "device": {"product": "kalama", "fingerprint": "qti/kalama/fake"},
        "inputs": {"hidden_short.f32": "5" * 64},
        "chain": [
            {"payload": "committed/freeze.txt", "root": "docs/freeze.txt"},
            {"payload": "identity.txt", "listed_in": "committed/freeze.txt", "name": "build/graphs/identity.txt"},
            {"payload": "g/graph.bin", "listed_in": "identity.txt", "name": "g/graph.bin"},
            {"payload": "g/graph_net.json", "listed_in": "identity.txt", "name": "g/graph_net.json"},
            {"payload": "out.u16", "listed_in": "committed/freeze.txt", "name": "out.u16"},
            {"payload": "q.s8", "member_of": "g/graph.bin", "name": "q_weight.raw"},
            {"payload": "q.scales.f32", "scales_of": "g/graph_net.json", "name": "q_weight"},
        ],
        "tensors": [
            {"scenario": "short", "name": "hidden_out", "file": "out.u16", "shape": [1, 896], "graph": "g",
             "dtype": "UFIXED_POINT_16", "encoding": {"scale": 0.0001, "offset": -32768}},
            {"scenario": "constants", "name": "q_weight", "file": "q.s8", "shape": [2, 4], "graph": "g",
             "dtype": "SFIXED_POINT_8", "encoding": {"scale_file": "q.scales.f32"}},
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
            qnn_evidence.verify(self.build(**options), self.manifest, ROOTS)

    def test_complete_archive_returns_its_metadata(self):
        self.assertEqual(qnn_evidence.verify(self.build(), self.manifest, ROOTS), metadata())

    def test_archive_must_be_listed_and_unchanged(self):
        self.rejected("manifest", prefix="evidence")
        archive = self.build()
        archive.write_bytes(archive.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "manifest"):
            qnn_evidence.verify(archive, self.manifest, ROOTS)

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
        content = dict(payloads(), **{"metadata.json": json.dumps(metadata()).encode()})
        good = "".join("{}  {}\n".format(sha(d), n) for n, d in content.items())
        self.rejected("hash list", hashes=good + good)
        self.rejected("differ", hashes=good + "0" * 64 + "  missing.bin\n")
        self.rejected("differ", hashes=good.split("\n", 1)[1])
        self.rejected("hash differs", hashes=good.replace(sha(OUTPUT), "0" * 64))

    def test_every_payload_needs_a_sound_chain(self):
        def changed(name, data):
            return dict(payloads(), **{name: data})

        # A payload that no longer matches the committed record.
        self.rejected("not listed", files=changed("out.u16", b"\x01" + OUTPUT[1:]))
        self.rejected("root", files=changed("committed/freeze.txt", FREEZE + b"\n"))
        self.rejected("tar member", files=changed("q.s8", b"\x02" * 8))
        self.rejected("graph scales", files=changed("q.scales.f32", b"\0" * 8))

        def mutate(change):
            meta = metadata()
            change(meta["chain"])
            return meta

        cases = {
            "unchained": ("without an identity chain", lambda c: c.pop()),
            "no anchor": ("without an anchor", lambda c: c[4].pop("listed_in")),
            "self root": ("root", lambda c: c[4].update(root="out.u16")),
            "cycle": ("cycle", lambda c: c[1].update(listed_in="g/graph.bin")),
            "wrong name": ("not listed", lambda c: c[4].update(name="other.u16")),
            "missing member": ("not a member", lambda c: c[5].update(name="none.raw")),
        }
        for name, (message, change) in cases.items():
            with self.subTest(name=name):
                self.rejected(message, meta=mutate(change))

    def test_bad_metadata_is_rejected(self):
        def mutate(change):
            meta = metadata()
            change(meta)
            return meta

        tensor = lambda m: m["tensors"][0]
        graph = lambda m: m["graphs"][0]
        cases = {
            "missing field": ("metadata field", lambda m: m.pop("chain")),
            "commit": ("source commit", lambda m: m.update(source_commit="0" * 40)),
            "no inputs": ("input", lambda m: m.update(inputs={})),
            "bad input hash": ("input", lambda m: m["inputs"].update({"hidden_short.f32": "F" * 64})),
            "graph hash": ("graph", lambda m: graph(m).update(sha256="a" * 64)),
            "graph file": ("graph", lambda m: graph(m).update(file="none", sha256=None)),
            "graph file list": ("graph", lambda m: graph(m).update(file=["g/graph.bin"])),
            "graph id": ("graph id", lambda m: graph(m).update(id=None)),
            "unknown graph": ("unknown graph", lambda m: tensor(m).update(graph="h")),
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
