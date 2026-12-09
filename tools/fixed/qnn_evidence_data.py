"""Read tensors out of a registered qnn-evidence archive. No other source of QNN data is used."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import array
import contextlib
import json
import tempfile
from pathlib import Path

import qnn_evidence
from run_device import digest

TYPECODES = {"SFIXED_POINT_8": "b", "UFIXED_POINT_8": "B", "UFIXED_POINT_16": "H", "SFIXED_POINT_32": "i",
             "INDEX": "i"}


class Evidence:
    def __init__(self, root, metadata, sha256):
        self.root, self.metadata, self.sha256 = root, metadata, sha256
        self.tensors = {(t["scenario"], t["name"]): t for t in metadata["tensors"]}

    def entry(self, scenario, name):
        if (scenario, name) not in self.tensors:
            raise ValueError("EVIDENCE_MISSING: {}/{}".format(scenario, name))
        return self.tensors[scenario, name]

    def codes(self, scenario, name):
        entry = self.entry(scenario, name)
        values = array.array(TYPECODES[entry["dtype"]])
        values.frombytes((self.root / entry["file"]).read_bytes())
        return values

    def values(self, scenario, name):
        """Dequantized FP64 values of a per-tensor encoded entry."""
        e = self.entry(scenario, name)["encoding"]
        return [e["scale"] * (code + e["offset"]) for code in self.codes(scenario, name)]

    def epsilon(self):
        """The RmsNorm epsilon shared by every archived graph."""
        found = set()
        for graph in self.metadata["graphs"]:
            net = json.loads((self.root / graph["net"]).read_text(encoding="utf-8"))
            for node in net.get("graph", net)["nodes"].values():
                if node["type"] == "RmsNorm":
                    found.add(next(iter(node["scalar_params"]["epsilon"].values())))
        if len(found) != 1:
            raise ValueError("RmsNorm epsilon is not unique: {}".format(found))
        return found.pop()

    def weight_image(self, projection):
        """One projection in the reference layout: INT8 codes followed by FP32 row scales."""
        entry = self.entry("constants", projection + "_weight")
        scales = (self.root / entry["encoding"]["scale_file"]).read_bytes()
        return (self.root / entry["file"]).read_bytes() + scales, entry["shape"]

    def prefix_rows(self, side, rows):
        """The first rows of the QNN initial KV as [row][kv_head][head_dim]."""
        codes = self.codes("long_prefix", "past_" + side)
        layout = self.entry("long_prefix", "past_" + side)["layout"]
        shape = self.entry("long_prefix", "past_" + side)["shape"]
        result = array.array("H")
        if layout == "[kv][head_dim][capacity]":
            heads, dim, capacity = shape
            for row in range(rows):
                for head in range(heads):
                    start = head * dim * capacity + row
                    result.extend(codes[start:start + dim * capacity:capacity])
        elif layout == "[kv][capacity][head_dim]":
            heads, capacity, dim = shape
            for row in range(rows):
                for head in range(heads):
                    start = (head * capacity + row) * dim
                    result.extend(codes[start:start + dim])
        else:
            raise ValueError("unknown KV layout: {}".format(layout))
        return result


@contextlib.contextmanager
def opened(archive, manifest=qnn_evidence.MANIFEST, roots=None):
    with tempfile.TemporaryDirectory() as tmp:
        metadata = qnn_evidence.open_archive(Path(archive), manifest, Path(tmp), roots)
        yield Evidence(Path(tmp), metadata, digest(Path(archive)))
