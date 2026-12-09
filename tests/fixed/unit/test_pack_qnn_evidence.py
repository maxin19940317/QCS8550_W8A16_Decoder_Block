"""Packing copies only files anchored in committed records and writes reproducible archives."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import pack_qnn_evidence as pack
import qnn_evidence


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PackTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "sibling"
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            info = tarfile.TarInfo("w.raw")
            info.size = 4
            tar.addfile(info, io.BytesIO(b"\1\2\3\4"))
        row = {"data_type": 0x308, "quant_params": {"axis_scale_offset": {
            "axis": 0, "scale_offsets": [{"scale": 0.5, "offset": 0}] * 2}}, "dims": [2, 2]}
        u16 = {"data_type": 0x416, "quant_params": {"scale_offset": {"scale": 0.1, "offset": -1}}, "dims": [1, 2]}
        net = json.dumps({"graph": {"tensors": dict({n: u16 for n in pack.OUTPUTS + ("past_k", "past_v")}, w=row)}})
        files = {"g/g1/graph.bin": buffer.getvalue(), "g/g1/graph_net.json": net.encode()}
        listing = "".join("{}  {}\n".format(sha(d), n[2:]) for n, d in files.items()).encode()
        files["g/identity.txt"] = listing
        for name in pack.OUTPUTS:
            files["out/P1/rep0.{}.u16".format(name)] = name.encode().ljust(4, b"x")[:4]
        files["freeze/k.u16"] = b"abcd"
        freeze = "source {} g/identity.txt\n{}  k.u16\n{}  hidden_P1.f32\n".format(
            sha(listing), sha(b"abcd"), "5" * 64)
        outputs = "".join("{}  {}\n".format(sha(d), n[len("out/P1/"):])
                          for n, d in files.items() if n.startswith("out/"))
        for name, data in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_bytes(data)
        (self.repo / "docs").mkdir()
        (self.repo / "docs/freeze.txt").write_text(freeze)
        (self.repo / "docs/P1.sha256").write_text(outputs)
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.check_call(git + ["init", "-q"])
        subprocess.check_call(git + ["add", "docs"])
        subprocess.check_call(git + ["commit", "-q", "-m", "records"])
        commit = subprocess.check_output(git + ["rev-parse", "HEAD"], universal_newlines=True).strip()
        self.roots = {"docs/freeze.txt": sha(freeze.encode()), "docs/P1.sha256": sha(outputs.encode())}
        self.plan = dict(
            pack.PLAN, commit=commit, roots={"freeze": "docs/freeze.txt", "P1": "docs/P1.sha256"},
            graphs=("g1",), constants=("w",), constants_graph="g1", graph_dir="g/", output_dir="out/{}/",
            freeze_dir="freeze/", units={"P1": ("short", "g1", 1)}, prefix_graph="g1",
            shapes={n: [2] for n in pack.OUTPUTS}, prefix={"past_k": ("k.u16", [1, 2], "[a][b]")},
            inputs={"hidden_short.f32": "hidden_P1.f32"})

    def run_pack(self):
        return pack.pack(self.repo, self.root / "a.tar.gz", self.plan, self.roots)

    def test_archive_is_reproducible_and_verifies(self):
        line = self.run_pack()
        first = (self.root / "a.tar.gz").read_bytes()
        (self.root / "a.tar.gz").unlink()
        self.assertEqual(self.run_pack(), line)
        self.assertEqual((self.root / "a.tar.gz").read_bytes(), first)
        (self.root / "manifest").write_text(line + "\n")
        metadata = qnn_evidence.verify(self.root / "a.tar.gz", self.root / "manifest", self.roots)
        self.assertEqual(metadata["inputs"], {"hidden_short.f32": "5" * 64})

    def test_changed_or_missing_file_leaves_no_archive(self):
        (self.repo / "out/P1/rep0.k_out.u16").write_bytes(b"zzzz")
        with self.assertRaisesRegex(ValueError, "not listed"):
            self.run_pack()
        (self.repo / "out/P1/rep0.k_out.u16").unlink()
        with self.assertRaises(OSError):
            self.run_pack()
        self.assertFalse((self.root / "a.tar.gz").exists())

    def test_existing_archive_is_kept(self):
        (self.root / "a.tar.gz").write_bytes(b"earlier")
        with self.assertRaises(FileExistsError):
            self.run_pack()
        self.assertEqual((self.root / "a.tar.gz").read_bytes(), b"earlier")


if __name__ == "__main__":
    unittest.main()
