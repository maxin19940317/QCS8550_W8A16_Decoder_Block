#!/usr/bin/env python3
"""Check the identity and internal integrity of a raw QNN evidence archive.

This does not judge any number: an archive that verifies here is not an accepted device result."""
import argparse
import json
import math
import re
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from run_device import digest
from verify_bundle import manifest_group, parse_hashes

MANIFEST = Path(__file__).resolve().parents[1] / "artifacts" / "manifest.sha256"
ITEM_BYTES = {"SFIXED_POINT_8": 1, "UFIXED_POINT_8": 1, "UFIXED_POINT_16": 2, "SFIXED_POINT_32": 4, "INDEX": 4}
FIELDS = ("version", "source_commit", "graph_id", "graph_version", "graph_file", "graph_sha256",
          "device", "inputs", "tensors")
TENSOR_FIELDS = ("scenario", "name", "file", "shape", "dtype", "encoding")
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


def check_tensor(entry, listed, root: Path) -> None:
    require(isinstance(entry, dict) and all(f in entry for f in TENSOR_FIELDS), "missing tensor field")
    label = "{}/{}".format(entry["scenario"], entry["name"])
    shape, dtype, encoding = entry["shape"], entry["dtype"], entry["encoding"]
    require(isinstance(shape, list) and shape and all(type(d) is int and d > 0 for d in shape),
            "{}: invalid shape".format(label))
    require(dtype in ITEM_BYTES, "{}: unsupported dtype".format(label))
    require(entry["file"] in listed, "{}: file is not listed in files.sha256".format(label))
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


def check_metadata(metadata, listed, root: Path) -> None:
    require(isinstance(metadata, dict) and all(f in metadata for f in FIELDS), "missing metadata field")
    require(metadata["version"] == 1, "unknown metadata version")
    require(re.fullmatch(r"[0-9a-f]{40}", str(metadata["source_commit"])), "invalid source commit")
    device = metadata["device"]
    require(isinstance(device, dict) and device.get("product") and device.get("fingerprint"),
            "missing device metadata field")
    inputs = metadata["inputs"]
    require(isinstance(inputs, dict) and inputs and
            all(isinstance(v, str) and SHA256.fullmatch(v) for v in inputs.values()),
            "invalid input hashes")
    graph = metadata["graph_file"]
    require(isinstance(graph, str) and graph in listed, "graph file is not listed in files.sha256")
    require(listed[graph] == metadata["graph_sha256"], "graph hash differs")
    require(isinstance(metadata["tensors"], list) and metadata["tensors"], "missing tensor records")
    seen = set()
    for entry in metadata["tensors"]:
        check_tensor(entry, listed, root)
        key = (entry["scenario"], entry["name"])
        require(key not in seen, "duplicate tensor: {}/{}".format(*key))
        seen.add(key)


def verify(archive: Path, manifest: Path) -> dict:
    require(manifest_group(manifest, "qnn-evidence").get(archive.name) == digest(archive),
            "archive is not registered in the manifest")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        extract(archive, root)
        listed = parse_hashes(root / "files.sha256")
        present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        require(present - {"files.sha256"} == set(listed), "files.sha256 and the payloads differ")
        for name, value in listed.items():
            require(digest(root / name) == value, "payload hash differs: {}".format(name))
        require("metadata.json" in listed, "missing metadata.json")
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        check_metadata(metadata, listed, root)
        return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify").add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        verify(args.archive, MANIFEST)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, "{}\n".format(error))
    print("qnn evidence integrity: OK")


if __name__ == "__main__":
    main()
