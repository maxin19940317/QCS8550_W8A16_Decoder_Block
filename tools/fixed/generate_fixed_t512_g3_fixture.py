#!/usr/bin/env python3
"""Generate the manifest-bound exact-code fixture for the fixed T512 G3 probe."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "common"))
from verify_bundle import manifest_entries
from run_qnn_prefill_candidate import Graph, graph_files, rope_rows

ROWS, HIDDEN, HEADS, KV_HEADS, DIM = 512, 896, 14, 2, 64
SCOPE = "full-shape fixed T512 G3 exact-code fixture"
TRIAL_IDENTITY = "source/q3-t512-reset-range-trial-identity.txt"
FIXTURE_IDENTITY = "source/fixed-t512-g3-fixture-identity.json"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bound_identity_bytes(identity, manifest):
    encoded = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
    require(sha256(encoded).hexdigest() == manifest[FIXTURE_IDENTITY],
            "G3 fixture identity mismatch")
    return encoded


def write_product(directory, products, name, value):
    path = directory / name
    np.asarray(value).tofile(path)
    products[name] = digest(path)


def generate(trial, hidden, output):
    require(not output.exists() and output.parent.is_dir(), "output must be new")
    manifest = manifest_entries(ROOT / "artifacts" / "manifest.sha256")
    graph_files(trial, trial / "identity.txt", manifest[TRIAL_IDENTITY])
    require(digest(hidden) == manifest["hidden_short.f32"], "hidden identity mismatch")

    graph = Graph(trial)
    cos, sin = rope_rows()
    causal = np.arange(ROWS)[None, :] <= np.arange(ROWS)[:, None]
    graph.run({"hidden_in": np.fromfile(hidden, "<f4").reshape(ROWS, HIDDEN),
               "cos": cos[:ROWS], "sin": sin[:ROWS],
               "mask": np.where(causal, 0.0, -100.0)[None]})

    query = np.asarray(graph.values["q_rope"].transpose(1, 0, 2).reshape(ROWS, HIDDEN), dtype="<u2")
    key_expanded = np.asarray(graph.values["k_expand_converted_UFIXED_POINT_8"], dtype="u1")
    value_expanded = np.asarray(graph.values["v_expand_converted_UFIXED_POINT_8"], dtype="u1")
    require(key_expanded.shape == (HEADS, DIM, ROWS), "unexpected K8 layout")
    require(value_expanded.shape == (HEADS, ROWS, DIM), "unexpected V8 layout")
    require(all(np.array_equal(key_expanded[h], key_expanded[(h // 7) * 7]) for h in range(HEADS)),
            "Q heads do not share K8 by KV group")
    require(all(np.array_equal(value_expanded[h], value_expanded[(h // 7) * 7]) for h in range(HEADS)),
            "Q heads do not share V8 by KV group")
    key = np.stack((key_expanded[0].T, key_expanded[7].T), axis=1).reshape(ROWS, KV_HEADS * DIM)
    value = np.stack((value_expanded[0], value_expanded[7]), axis=1).reshape(ROWS, KV_HEADS * DIM)
    key_sum = key.reshape(ROWS, KV_HEADS, DIM).astype(np.int32).sum(axis=2).astype("<i4")
    qk = np.asarray(graph.values["qk"], dtype="<u2")
    score = np.asarray(graph.values["masked_qk_ncf"], dtype="<u2")
    probability = np.asarray(graph.values["attention_probs"], dtype="<u2")
    av = np.asarray(graph.values["av"].transpose(1, 0, 2).reshape(ROWS, HIDDEN), dtype="<u2")
    require(not np.any(probability[:, ~causal]), "invisible P16 codes are nonzero")

    output.mkdir()
    products = {}
    write_product(output, products, "query.u16", query)
    write_product(output, products, "key.u8", key)
    write_product(output, products, "key_sum.i32", key_sum)
    write_product(output, products, "qk.u16", qk)
    write_product(output, products, "score.u16", score)
    write_product(output, products, "probability.u16", probability)
    write_product(output, products, "value.u8", value)
    write_product(output, products, "av.u16", av)
    encodings = [graph.enc(name) for name in
                 ("q_rope", "k_expand_converted_UFIXED_POINT_8", "qk",
                  "masked_qk_ncf", "attention_probs", "v_expand_converted_UFIXED_POINT_8", "av")]
    meta = struct.pack("<4sIII", b"G3FX", 1, len(encodings), 0)
    for scale, offset in encodings:
        meta += struct.pack("<diI", scale, offset, 0)
    (output / "meta.bin").write_bytes(meta)
    products["meta.bin"] = digest(output / "meta.bin")
    identity = {
        "scope": SCOPE,
        "trial_identity_sha256": digest(trial / "identity.txt"),
        "hidden_short_sha256": digest(hidden),
        "products": products,
    }
    (output / "identity.json").write_bytes(bound_identity_bytes(identity, manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("hidden", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        generate(args.trial, args.hidden, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, "fixed T512 G3 fixture: {}\n".format(error))


if __name__ == "__main__":
    main()
