#!/usr/bin/env python3
"""Check the identity and internal integrity of a raw QNN evidence archive.

Every payload must be reachable from a committed record of the sibling repository whose hash is pinned
here: listed in a document that is itself reachable, or cut out of a payload that is. This does not
judge any number: an archive that verifies here is not an accepted device result."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
import math
import re
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from run_device import digest
from verify_bundle import manifest_group, parse_hashes

MANIFEST = Path(__file__).resolve().parents[2] / "artifacts" / "manifest.sha256"
SOURCE_COMMIT = "52aae82b78f806693c5601d2700bf591087a5c32"
FORMAL = "docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/"
# x86 boundary capture, committed in the sibling repository on branch qnn-boundary-capture.
CAPTURE_COMMIT = "0afc96d21921a6f05276caea3e86b48e55c0f8d9"
CAPTURE = "docs/validation/2026-12-08-qnn-boundary-capture/"
# Committed records at SOURCE_COMMIT that an archive may be anchored to.
ROOTS = {
    FORMAL + "freeze.txt": "7697e053d3636ff7f9012da5789568cefc1999719743785b61b04e3168f26f12",
    FORMAL + "P1-sequence/rep-outputs.sha256": "21ae227cb99675ec9170d2638d026a307427834ab6ea458191ce6994a0497b36",
    FORMAL + "P2-sequence/rep-outputs.sha256": "80b9aeb1c438ff625c2be20926ac6778391cb0bc4d32d3aacbe0eafd583b543c",
    CAPTURE + "identity.txt": "c0897acc66f155332c9986d564ae7c644695eb40b326437ef67bb88b76d35f0a",
}
ITEM_BYTES = {"SFIXED_POINT_8": 1, "UFIXED_POINT_8": 1, "UFIXED_POINT_16": 2, "SFIXED_POINT_32": 4, "INDEX": 4}
FIELDS = ("version", "source_commit", "graphs", "device", "inputs", "chain", "tensors")
TENSOR_FIELDS = ("scenario", "name", "file", "shape", "dtype", "encoding", "graph")
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def extract(archive: Path, target: Path) -> None:
    """Write the regular files of the archive under target; reject anything else."""
    with tarfile.open(str(archive), "r:gz") as tar:
        seen = set()
        for member in tar.getmembers():
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts,
                    "unsafe archive member: {}".format(member.name))
            require(name not in seen, "duplicate archive member: {}".format(member.name))
            seen.add(name)
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(member).read())


def graph_tensors(path: Path) -> dict:
    net = json.loads(path.read_text(encoding="utf-8"))
    return net.get("graph", net)["tensors"]


def check_chain(chain, listed, root: Path, roots) -> None:
    """Every payload but the metadata is anchored in exactly one way, without cycles."""
    require(isinstance(chain, list) and chain, "missing identity chain")
    entries = {}
    for entry in chain:
        require(isinstance(entry, dict) and entry.get("payload") in listed, "chain names an unlisted payload")
        require(entry["payload"] not in entries, "duplicate chain entry")
        entries[entry["payload"]] = entry
    require(set(entries) == set(listed) - {"metadata.json"}, "payload without an identity chain")

    def anchored(payload, seen):
        require(payload not in seen, "identity chain cycle")
        require(payload in entries, "broken identity chain: {}".format(payload))
        entry = entries[payload]
        if "root" in entry:
            require(roots.get(entry["root"]) == listed[payload], "unknown or changed root: {}".format(payload))
        elif "listed_in" in entry:
            parent, name = entry["listed_in"], entry.get("name")
            anchored(parent, seen | {payload})
            lines = [line.split() for line in (root / parent).read_text(encoding="utf-8").splitlines()]
            require(any(f and f[-1] == name and listed[payload] in f for f in lines),
                    "{} is not listed in {}".format(payload, parent))
        elif "member_of" in entry:
            parent = entry["member_of"]
            anchored(parent, seen | {payload})
            with tarfile.open(str(root / parent)) as tar:
                try:
                    data = tar.extractfile(str(entry.get("name"))).read()
                except (KeyError, AttributeError):
                    raise ValueError("{} is not a member of {}".format(payload, parent))
            require(data == (root / payload).read_bytes(), "{} differs from its tar member".format(payload))
        elif "scales_of" in entry:
            parent = entry["scales_of"]
            anchored(parent, seen | {payload})
            rows = graph_tensors(root / parent)[entry["name"]]["quant_params"]["axis_scale_offset"]["scale_offsets"]
            require(array.array("f", [r["scale"] for r in rows]).tobytes() == (root / payload).read_bytes(),
                    "{} differs from the graph scales".format(payload))
        else:
            raise ValueError("chain entry without an anchor: {}".format(payload))

    for payload in entries:
        anchored(payload, frozenset())


def check_tensor(entry, listed, root: Path, graphs) -> None:
    require(isinstance(entry, dict) and all(f in entry for f in TENSOR_FIELDS), "missing tensor field")
    label = "{}/{}".format(entry["scenario"], entry["name"])
    shape, dtype, encoding = entry["shape"], entry["dtype"], entry["encoding"]
    require(isinstance(shape, list) and shape and all(type(d) is int and d > 0 for d in shape),
            "{}: invalid shape".format(label))
    require(dtype in ITEM_BYTES, "{}: unsupported dtype".format(label))
    require(entry["file"] in listed, "{}: file is not listed in files.sha256".format(label))
    require(entry["graph"] in graphs, "{}: unknown graph".format(label))
    require(entry.get("layout") is None or isinstance(entry["layout"], str), "{}: invalid layout".format(label))
    count = 1
    for dimension in shape:
        count *= dimension
    require((root / entry["file"]).stat().st_size == count * ITEM_BYTES[dtype],
            "{}: file size differs from the shape".format(label))
    if dtype == "INDEX":
        require(encoding is None, "{}: INDEX tensors have no encoding".format(label))
        return
    require(isinstance(encoding, dict), "{}: missing encoding".format(label))
    if "scale_file" in encoding:  # Per-row weights: one FP32 scale per output row, zero point 0.
        require(dtype == "SFIXED_POINT_8", "{}: unexpected per-row encoding".format(label))
        require(encoding["scale_file"] in listed, "{}: scale file is not listed".format(label))
        require((root / encoding["scale_file"]).stat().st_size == 4 * shape[0],
                "{}: scale file size differs from the shape".format(label))
        return
    scale, offset = encoding.get("scale"), encoding.get("offset")
    require(type(scale) in (int, float) and math.isfinite(scale) and scale > 0 and type(offset) is int,
            "{}: invalid encoding".format(label))


def check_metadata(metadata, listed, root: Path, roots) -> None:
    require(isinstance(metadata, dict) and all(f in metadata for f in FIELDS), "missing metadata field")
    require(metadata["version"] == 2, "unknown metadata version")
    require(metadata["source_commit"] in (SOURCE_COMMIT, CAPTURE_COMMIT), "unexpected source commit")
    device = metadata["device"]
    require(isinstance(device, dict) and device.get("product") and device.get("fingerprint"),
            "missing device metadata field")
    inputs = metadata["inputs"]
    require(isinstance(inputs, dict) and inputs and
            all(isinstance(v, str) and SHA256.fullmatch(v) for v in inputs.values()),
            "invalid input hashes")
    require(isinstance(metadata["graphs"], list) and metadata["graphs"], "missing graph records")
    graphs = {}
    for graph in metadata["graphs"]:
        require(isinstance(graph, dict) and isinstance(graph.get("id"), str) and graph["id"],
                "invalid graph id")
        require(graph["id"] not in graphs, "duplicate graph")
        for field in ("file", "net"):
            require(isinstance(graph.get(field), str) and graph[field] in listed,
                    "graph file is not listed in files.sha256")
        require(listed[graph["file"]] == graph.get("sha256"), "graph hash differs")
        graphs[graph["id"]] = graph
    check_chain(metadata["chain"], listed, root, roots)
    require(isinstance(metadata["tensors"], list) and metadata["tensors"], "missing tensor records")
    seen = set()
    for entry in metadata["tensors"]:
        check_tensor(entry, listed, root, graphs)
        key = (entry["scenario"], entry["name"])
        require(key not in seen, "duplicate tensor: {}/{}".format(*key))
        seen.add(key)


def load(root: Path, roots=None) -> dict:
    """Check an extracted archive and return its metadata."""
    listed = parse_hashes(root / "files.sha256")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(present - {"files.sha256"} == set(listed), "files.sha256 and the payloads differ")
    for name, value in listed.items():
        require(digest(root / name) == value, "payload hash differs: {}".format(name))
    require("metadata.json" in listed, "missing metadata.json")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    check_metadata(metadata, listed, root, ROOTS if roots is None else roots)
    return metadata


def open_archive(archive: Path, manifest: Path, target: Path, roots=None) -> dict:
    """Extract a registered archive into target and return its checked metadata."""
    require(manifest_group(manifest, "qnn-evidence").get(archive.name) == digest(archive),
            "archive is not registered in the manifest")
    extract(archive, target)
    return load(target, roots)


def verify(archive: Path, manifest: Path, roots=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return open_archive(archive, manifest, Path(tmp), roots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify").add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        verify(args.archive, MANIFEST)
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, "{}\n".format(error))
    print("qnn evidence integrity: OK")


if __name__ == "__main__":
    main()
