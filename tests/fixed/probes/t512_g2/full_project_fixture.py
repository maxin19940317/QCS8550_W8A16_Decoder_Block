#!/usr/bin/env python3
"""Prepare full T512 projection inputs from registered exact-reference evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools/common"), str(ROOT / "tools/fixed")]

from compare_fixed_t512 import validate_reference_tensors
from generate_fixed_prefill_fixture import verify_bound_inputs
from run_qnn_prefill_candidate import Graph, rope_rows
from verify_bundle import manifest_entries


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def generate(trial, hidden, weights, reference, archive, output):
    import numpy as np

    output = output.resolve()
    require(output != ROOT / "build" and ROOT / "build" in output.parents and
            output.parent.is_dir() and not output.exists(), "output must be new and inside build/")
    entries = manifest_entries(ROOT / "artifacts/manifest.sha256")
    require(digest(archive) == entries["source/t512-av-prefix-abba-20261216.tar.gz"],
            "reference archive identity mismatch")
    with tarfile.open(archive, "r:gz") as evidence:
        member = evidence.getmember("t512-av-prefix-reference-20261216/identity.json")
        require(member.isfile(), "reference identity archive member is not a file")
        archived_identity = evidence.extractfile(member).read()
    require((reference / "identity.json").read_bytes() == archived_identity,
            "reference identity differs from registered archive")
    reference_names = ("prefill.rms1", "prefill.av", "prefill.rms2", "prefill.silu_product")
    validate_reference_tensors(reference, reference_names)
    sources = verify_bound_inputs(trial, hidden)
    require(digest(weights) == entries["fixed/fixed_weights.bin"], "weight image identity mismatch")
    graph = Graph(trial)
    hidden_values = np.fromfile(hidden, dtype="<f4").reshape(512, 896)
    cos, sin = rope_rows()
    mask = np.where(np.arange(512)[None, :] > np.arange(512)[:, None], -100.0, 0.0)
    graph.run({"hidden_in": hidden_values, "cos": cos[:512], "sin": sin[:512], "mask": mask[None]})
    ops = (
        ("q", "rms1", "q_matmul_split", 896, 896, "prefill.rms1"),
        ("k", "rms1", "k_matmul_split", 896, 128, "prefill.rms1"),
        ("v", "rms1", "v_matmul_split", 896, 128, "prefill.rms1"),
        ("o", "o_in_2d", "o", 896, 896, "prefill.av"),
        ("gate", "rms2", "gate", 896, 4864, "prefill.rms2"),
        ("up", "rms2", "up", 896, 4864, "prefill.rms2"),
        ("down", "silu_product", "down", 4864, 896, "prefill.silu_product"),
    )
    output.mkdir()
    products = {}
    records = []
    for name, in_name, out_name, width, outputs, tensor in ops:
        data = np.fromfile(reference / (tensor + ".u16"), dtype="<u2")
        if tensor == "prefill.av":
            data = data.reshape(14, 512, 64).transpose(1, 0, 2).copy()
        data = np.ascontiguousarray(data.reshape(512, width))
        require(np.array_equal(data, graph.values[in_name]), "projection input differs: " + name)
        target = output / (name + ".input.u16")
        data.tofile(target)
        products[target.name] = digest(target)
        expected = np.asarray(graph.values[out_name], dtype="<u2").reshape(512, outputs)
        target = output / (name + ".expected.u16")
        expected.tofile(target)
        products[target.name] = digest(target)
        in_encoding, out_encoding = graph.enc(in_name), graph.enc(out_name)
        records.append(struct.pack("<IIdiIdiI", width, outputs, in_encoding[0], in_encoding[1],
                                   0, out_encoding[0], out_encoding[1], 0))
    shutil.copyfile(weights, output / "fixed_weights.bin")
    products["fixed_weights.bin"] = digest(output / "fixed_weights.bin")
    (output / "meta.bin").write_bytes(struct.pack("<4sIIIII", b"FPF1", 1, 7, 512, 0, 0) +
                                      b"".join(records))
    products["meta.bin"] = digest(output / "meta.bin")
    identity = {"scope": "seven full-shape fixed T512 projection inputs",
                "reference_archive_sha256": digest(archive),
                "reference_identity_sha256": hashlib.sha256(archived_identity).hexdigest(),
                "sources": sources, "fixed_weights_sha256": digest(weights), "products": products}
    (output / "identity.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "hidden", "weights", "reference", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        generate(args.trial.resolve(), args.hidden.resolve(), args.weights.resolve(),
                 args.reference.resolve(), args.archive.resolve(), args.output)
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, "full projection fixture: {}\n".format(error))


if __name__ == "__main__":
    main()
