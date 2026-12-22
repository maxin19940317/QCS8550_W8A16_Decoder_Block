#!/usr/bin/env python3
"""Replay the fixed T512 INT32 projection A/B/B/A evidence."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

from replay_t512_g3 import parse_hashes, read_archive, require


FLAG = "-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"
REFERENCE_ID = "6b95c3fc8436db43c8e118d1a9764680d612f2d1ad1d6fcdcb81def57f6a0ff4"
ROOT = Path(__file__).resolve().parents[2]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def flags(data):
    return next(line for line in data.decode().splitlines()
                if line.startswith("dsp_flags ")).split()[1:]


def replay(archive, manifest_path):
    data = read_archive(archive)
    manifest = parse_hashes(manifest_path.read_text())
    require(digest(archive.read_bytes()) ==
            manifest.get("source/" + archive.name),
            "archive manifest identity")
    reference_identity = data["reference/identity.json"]
    require(digest(reference_identity) == REFERENCE_ID, "reference identity")
    meta = json.loads(reference_identity)["tensors"]
    expected = {}
    for phase in ("prefill", "next"):
        for tensor in ("hidden_out", "k", "v"):
            name = phase + "." + tensor
            payload = data["reference/final." + name + ".u16"]
            shape = meta["final." + name]["shape"]
            count = 1
            for dimension in shape:
                count *= dimension
            require(len(payload) == count * 2 and digest(payload) ==
                    meta["final." + name]["sha256"], "reference tensor: " + name)
            expected[name] = payload

    control_flags = flags(data["build/control/build-identity.txt"])
    candidate_flags = flags(data["build/candidate/build-identity.txt"])
    require(FLAG not in control_flags and candidate_flags.count(FLAG) == 1 and
            [item for item in candidate_flags if item != FLAG] == control_flags,
            "AB flags")
    control_hashes = parse_hashes(
        "\n".join(line for line in
                  data["build/control/build-identity.txt"].decode().splitlines()
                  if "  " in line))
    candidate_hashes = parse_hashes(
        "\n".join(line for line in
                  data["build/candidate/build-identity.txt"].decode().splitlines()
                  if "  " in line))
    for arm, hashes in (("control", control_hashes), ("candidate", candidate_hashes)):
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            require(digest(data["build/" + arm + "/" + name]) == hashes[name],
                    "build binary: " + arm + "/" + name)

    pools = {"a": [], "b": []}
    for run in ("a1", "b1", "b2", "a2"):
        base = "runs/" + run + "/"
        arm = "control" if run[0] == "a" else "candidate"
        require(data[base + "build-identity.txt"] ==
                data["build/" + arm + "/build-identity.txt"], "run build identity")
        inputs = parse_hashes(data[base + "inputs.sha256"])
        require(inputs == parse_hashes(data[base + "device-inputs.sha256"]),
                "device inputs")
        for file_name, entry in {
                "fixed_weights.bin": "fixed/fixed_weights.bin",
                "fixed_t512.bin": "source/fixed-t512-profile-20261215.bin",
                "hidden_short.f32": "hidden_short.f32",
                "hidden_next.f32": "hidden_next.f32"}.items():
            require(inputs[file_name] == manifest[entry], "registered input: " + file_name)
        rows = list(csv.DictReader(io.StringIO(data[base + "prefill/raw/steps.tsv"].decode()),
                                   delimiter="\t"))
        require(len(rows) == 12, "step count")
        for row in rows:
            require((row["transport"], row["status"], row["backend"], row["workers"], row["ok"]) ==
                    ("0", "0", "2", "4", "1"), "call status")
            require(int(row["length"]) == (512 if row["T"] == "512" else 513), "length")
            if int(row["rep"]) and row["L"] == "0" and row["T"] == "512":
                pools[run[0]].append((int(row["end_ns"]) - int(row["start_ns"])) / 1e6)
        for rep in range(6):
            for name, payload in expected.items():
                require(data[base + "prefill/raw/rep%d.%s.u16" % (rep, name)] == payload,
                        "output mismatch")
    require(len(pools["a"]) == len(pools["b"]) == 10, "sample count")
    return {
        arm: {"p50_ms": statistics.median(values), "min_ms": min(values),
              "max_ms": max(values)}
        for arm, values in pools.items()
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: replay_t512_proj_blocks.py ARCHIVE")
    print(json.dumps(replay(Path(sys.argv[1]), ROOT / "artifacts/manifest.sha256"),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
