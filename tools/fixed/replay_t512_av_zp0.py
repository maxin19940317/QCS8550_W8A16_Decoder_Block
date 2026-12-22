#!/usr/bin/env python3
"""Recompute the fixed T512 AV zero-offset experiment."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

from replay_t512_g3 import parse_hashes, read_archive, replay, require


ROOT = Path(__file__).resolve().parents[2]
FLAG = "-DDECODER_BLOCK_FIXED_T512_AV_ZP0"
REFERENCE_ID = "6b95c3fc8436db43c8e118d1a9764680d612f2d1ad1d6fcdcb81def57f6a0ff4"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def registered(path, manifest, name):
    require(digest(path.read_bytes()) == manifest.get(name), "archive identity: " + name)


def identity(data):
    lines = data.decode().splitlines()
    flags = next(line for line in lines if line.startswith("dsp_flags ")).split()[1:]
    sources = {}
    for line in lines:
        if "  " not in line:
            continue
        sha, path = line.split("  ", 1)
        for marker in ("/src/", "/scripts/", "/tools/"):
            if marker in path:
                sources[marker[1:] + path.split(marker, 1)[1]] = sha
                break
    require(sources, "missing source hashes")
    return flags, sources, parse_hashes("\n".join(line for line in lines if "  " in line))


def verify(archive, g3_archive, previous, manifest_path):
    manifest = parse_hashes(manifest_path.read_text())
    registered(archive, manifest, "source/t512-review-av-zp0-abba-20261217.tar.gz")
    registered(g3_archive, manifest, "source/t512-review-av-zp0-g3-20261217.tar.gz")
    registered(previous, manifest, "source/t512-swiglu-parallel-abba-20261217-evidence.tar.gz")
    data = read_archive(archive)
    old = read_archive(previous)
    reference_identity = old["reference/identity.json"]
    require(digest(reference_identity) == REFERENCE_ID, "reference identity")
    tensors = json.loads(reference_identity)["tensors"]
    reference = {}
    for phase in ("prefill", "next"):
        for tensor in ("hidden_out", "k", "v"):
            name = phase + "." + tensor
            value = old["reference/" + name + ".u16"]
            meta = tensors["final." + name]
            count = 1
            for dimension in meta["shape"]:
                count *= dimension
            require(len(value) == 2 * count and digest(value) == meta["sha256"],
                    "reference tensor: " + name)
            reference[name] = value

    flags_a, source_a, hashes_a = identity(data["build/control/build-identity.txt"])
    flags_b, source_b, hashes_b = identity(data["build/candidate/build-identity.txt"])
    require(FLAG not in flags_a and flags_b.count(FLAG) == 1 and
            [f for f in flags_b if f != FLAG] == flags_a, "control/candidate flags")
    require(source_a == source_b, "control/candidate source identity")
    for name, sha in source_a.items():
        require(digest(data["source/" + name]) == sha, "source snapshot: " + name)
    for arm, hashes in (("control", hashes_a), ("candidate", hashes_b)):
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            require(digest(data["build/" + arm + "/" + name]) == hashes[name],
                    "build artifact: " + arm + "/" + name)

    g3 = read_archive(g3_archive)
    require(FLAG in next(line for line in g3["build/build-identity.txt"].decode().splitlines()
                         if line.startswith("dsp_flags ")), "G3 candidate flag")
    g3_hmx = next(line.split()[0] for line in g3["build/build-identity.txt"].decode().splitlines()
                  if line.endswith("src/fixed/dsp/fixed_prefill_hmx.c"))
    require(g3_hmx == source_b["src/fixed/dsp/fixed_prefill_hmx.c"], "G3 HMX source identity")
    replay(g3_archive, manifest_path, ROOT / "contracts/dynamic/acceptance.json")

    device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
    fixed_inputs = {
        "fixed_weights.bin": "fixed/fixed_weights.bin",
        "fixed_t512.bin": "source/fixed-t512-profile-20261215.bin",
        "hidden_short.f32": "hidden_short.f32",
        "hidden_next.f32": "hidden_next.f32",
    }
    pools = {"a": [], "b": []}
    for run in ("a1", "b1", "b2", "a2"):
        base = "runs/" + run + "/"
        build = "control" if run[0] == "a" else "candidate"
        require(data[base + "build-identity.txt"] == data["build/" + build + "/build-identity.txt"],
                "run build identity: " + run)
        require(data[base + "device.txt"].decode().splitlines() ==
                [device[k] for k in ("product", "fingerprint", "arch")], "device: " + run)
        require(data[base + "serial.sha256"].decode().strip() == device["serial_sha256"],
                "serial: " + run)
        inputs = parse_hashes(data[base + "inputs.sha256"])
        require(inputs == parse_hashes(data[base + "device-inputs.sha256"]), "device inputs: " + run)
        for file_name, entry in fixed_inputs.items():
            require(inputs[file_name] == manifest[entry], "registered input: " + file_name)
        hashes = hashes_a if run[0] == "a" else hashes_b
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            require(inputs[name] == hashes[name], "executed binary: " + name)
        rows = list(csv.DictReader(io.StringIO(data[base + "prefill/raw/steps.tsv"].decode()),
                                   delimiter="\t"))
        require(len(rows) == 12, "step count: " + run)
        observed = set()
        for row in rows:
            rep = int(row["rep"])
            key = (rep, int(row["L"]), int(row["T"]))
            require(key not in observed and 0 <= rep <= 5, "duplicate step: " + run)
            observed.add(key)
            require((row["transport"], row["status"], row["backend"], row["workers"], row["ok"]) ==
                    ("0", "0", "2", "4", "1"), "call status: " + run)
            require((key[1:], int(row["length"])) in (((0, 512), 512), ((512, 1), 513)),
                    "call length: " + run)
            start, end = int(row["start_ns"]), int(row["end_ns"])
            require(end > start, "call timing: " + run)
            if rep and key[1:] == (0, 512):
                pools[run[0]].append((end - start) / 1e6)
        require(len(observed) == 12, "call coverage: " + run)
        for rep in range(6):
            for name, expected in reference.items():
                require(data[base + "prefill/raw/rep%d.%s.u16" % (rep, name)] == expected,
                        "output mismatch: %s rep%d %s" % (run, rep, name))
    require(all(len(samples) == 10 for samples in pools.values()), "sample count")
    return {arm: {"p50_ms": statistics.median(samples), "min_ms": min(samples),
                  "max_ms": max(samples)} for arm, samples in pools.items()}


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: replay_t512_av_zp0.py ABBA_ARCHIVE G3_ARCHIVE PREVIOUS_ARCHIVE")
    result = verify(*(Path(arg) for arg in sys.argv[1:]), ROOT / "artifacts/manifest.sha256")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
