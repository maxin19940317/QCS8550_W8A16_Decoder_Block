#!/usr/bin/env python3
"""Generate the manifest-bound exact-code fixture for the fixed T512 G3 probe."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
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
DETERMINISTIC_IDENTITY = "source/fixed-t512-g3-deterministic-identity.json"
DETERMINISTIC_CONTRACT = "source/fixed-t512-g3-contract.json"
PRODUCTS = {"query.u16", "key.u8", "key_sum.i32", "qk.u16", "score.u16",
            "probability.u16", "value.u8", "av.u16", "meta.bin"}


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


def quantize(real, encoding):
    code = np.floor(real / encoding["scale"] - encoding["offset"] + 0.5)
    return np.clip(code, 0, 65535).astype("<u2")


def product_codes(product, weight_sum, input_offset, multiplier, output):
    acc = ((product >> 8) + ((weight_sum * input_offset + 127) >> 8)) * 256
    code = np.floor(np.floor(acc.astype(np.float64) * multiplier * 256 + 0.5) / 256 + 0.5)
    return np.clip(code - output["offset"], 0, 65535).astype("<u2")


def encoding_real(codes, encoding):
    return (codes.astype(np.float64) + encoding["offset"]) * encoding["scale"]


def deterministic(contract_path, output):
    require(not output.exists() and output.parent.is_dir(), "output must be new")
    manifest = manifest_entries(ROOT / "artifacts" / "manifest.sha256")
    require(digest(contract_path) == manifest[DETERMINISTIC_CONTRACT], "G3 contract mismatch")
    contract = json.loads(contract_path.read_text())
    require(contract.get("schema") == 1 and contract.get("seed") == 20261215, "G3 contract schema mismatch")
    require((contract.get("rows"), contract.get("heads"), contract.get("kv_heads"), contract.get("head_dim")) ==
            (ROWS, HEADS, KV_HEADS, DIM), "G3 contract dimensions mismatch")
    enc = contract["encodings"]
    require(set(enc) == {"query", "key", "qk", "attention_scale", "scaled_qk", "scaled_qk_nfc",
                         "mask", "mask_nfc", "masked_qk", "score", "probability", "value", "av"},
            "G3 contract encodings mismatch")
    require(all(math.isfinite(item["scale"]) and item["scale"] > 0 and isinstance(item["offset"], int)
                for item in enc.values()), "G3 contract encoding invalid")

    row = np.arange(ROWS, dtype=np.uint64)[:, None, None]
    head = np.arange(HEADS, dtype=np.uint64)[None, :, None]
    dim = np.arange(DIM, dtype=np.uint64)[None, None, :]
    query = ((row * 131 + head * 977 + dim * 37 + ((row + head + dim) % 17) * 123 + 2048) % 65536).astype("<u2")
    group = np.arange(KV_HEADS, dtype=np.uint64)[None, :, None]
    key = ((row[:, :KV_HEADS] * 29 + group * 71 + dim * 11 + ((row[:, :KV_HEADS] + dim) % 13) * 7) % 256).astype("u1")
    value = ((row[:, :KV_HEADS] * 43 + group * 17 + dim * 19 + ((row[:, :KV_HEADS] + group + dim) % 11) * 5) % 256).astype("u1")
    key_sum = key.astype(np.int64).sum(axis=2).astype("<i4")

    qk = np.empty((HEADS, ROWS, ROWS), dtype="<u2")
    q_multiplier = enc["query"]["scale"] * enc["key"]["scale"] / enc["qk"]["scale"]
    for h in range(HEADS):
        g = h // 7
        q = query[:, h].astype(np.float64)
        k = key[:, g].astype(np.float64)
        product = (q @ k.T).astype(np.int64)
        product += enc["key"]["offset"] * query[:, h].astype(np.int64).sum(axis=1)[:, None]
        weight_sum = key_sum[:, g].astype(np.int64) + DIM * enc["key"]["offset"]
        qk[h] = product_codes(product, weight_sum[None, :], enc["query"]["offset"], q_multiplier, enc["qk"])

    attention_scale = (contract["attention_scale_code"] + enc["attention_scale"]["offset"]) * enc["attention_scale"]["scale"]
    scaled = quantize(encoding_real(qk, enc["qk"]) * attention_scale, enc["scaled_qk"])
    scaled_nfc = quantize(encoding_real(scaled, enc["scaled_qk"]), enc["scaled_qk_nfc"])
    mask = int(quantize(np.asarray(0.0), enc["mask"]))
    mask_nfc = int(quantize(np.asarray((mask + enc["mask"]["offset"]) * enc["mask"]["scale"]), enc["mask_nfc"]))
    ma = enc["scaled_qk_nfc"]["scale"] / enc["masked_qk"]["scale"]
    mb = enc["mask_nfc"]["scale"] / enc["masked_qk"]["scale"]
    exponent = math.frexp(max(ma, mb))[1]
    shift = 15 - exponent
    ia, ib = (math.floor(math.ldexp(multiplier, shift) + 0.5) for multiplier in (ma, mb))
    total = (scaled_nfc.astype(np.int64) + enc["scaled_qk_nfc"]["offset"]) * ia
    total += (mask_nfc + enc["mask_nfc"]["offset"]) * ib
    mixed = (total + (1 << (shift - 1))) >> shift
    masked = np.clip(mixed - enc["masked_qk"]["offset"], 0, 65535).astype("<u2")
    score = quantize(encoding_real(masked, enc["masked_qk"]), enc["score"])

    table = np.asarray([math.floor(math.exp(-delta * enc["score"]["scale"]) * 32768)
                        for delta in range(65536)], dtype=np.uint16)
    probability = np.zeros((HEADS, ROWS, ROWS), dtype="<u2")
    for h in range(HEADS):
        for r in range(ROWS):
            visible = r + 1
            codes = score[h, r, :visible]
            weights = table[codes.max().astype(np.int64) - codes.astype(np.int64)].astype(np.uint64)
            total_weight = int(weights.sum())
            reciprocal = (2**32 - 1) // total_weight
            numerator = weights << 16
            result = (numerator * reciprocal) >> 32
            result += (result + 1) * total_weight <= numerator
            probability[h, r, :visible] = np.minimum(result, 65535).astype("<u2")

    av = np.empty((ROWS, HEADS, DIM), dtype="<u2")
    av_multiplier = enc["probability"]["scale"] * enc["value"]["scale"] / enc["av"]["scale"]
    visible = np.arange(1, ROWS + 1, dtype=np.int64)[:, None]
    for h in range(HEADS):
        g = h // 7
        p = probability[h].astype(np.float64)
        v = value[:, g].astype(np.float64)
        product = (p @ v).astype(np.int64)
        p_total = probability[h].astype(np.int64).sum(axis=1)
        product += enc["value"]["offset"] * p_total[:, None]
        column = np.cumsum(value[:, g].astype(np.int64), axis=0)
        weight_sum = column + visible * enc["value"]["offset"]
        av[:, h] = product_codes(product, weight_sum, enc["probability"]["offset"], av_multiplier, enc["av"])

    output.mkdir()
    try:
        products = {}
        write_product(output, products, "query.u16", query.reshape(ROWS, HIDDEN))
        write_product(output, products, "key.u8", key.reshape(ROWS, KV_HEADS * DIM))
        write_product(output, products, "key_sum.i32", key_sum)
        write_product(output, products, "qk.u16", qk)
        write_product(output, products, "score.u16", score)
        write_product(output, products, "probability.u16", probability)
        write_product(output, products, "value.u8", value.reshape(ROWS, KV_HEADS * DIM))
        write_product(output, products, "av.u16", av.reshape(ROWS, HIDDEN))
        names = ("query", "key", "qk", "attention_scale", "scaled_qk", "scaled_qk_nfc", "mask",
                 "mask_nfc", "masked_qk", "score", "probability", "value", "av")
        meta = struct.pack("<4sIII", b"G3FX", 2, len(names), 0)
        for name in names:
            meta += struct.pack("<diI", enc[name]["scale"], enc[name]["offset"], 0)
        meta += struct.pack("<HHI", contract["attention_scale_code"], 0, 0)
        (output / "meta.bin").write_bytes(meta)
        products["meta.bin"] = digest(output / "meta.bin")
        identity = {"scope": "manifest-bound deterministic fixed T512 G3 exact-code fixture",
                    "contract_sha256": digest(contract_path), "generator_sha256": digest(Path(__file__)),
                    "products": products}
        encoded = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
        require(sha256(encoded).hexdigest() == manifest[DETERMINISTIC_IDENTITY],
                "G3 deterministic identity mismatch")
        (output / "identity.json").write_bytes(encoded)
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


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
    encoding_names = ("q_rope", "k_expand_converted_UFIXED_POINT_8", "qk", "attention_scale",
                      "scaled_qk", "scaled_qk_nfc", "mask", "mask_nfc", "masked_qk",
                      "masked_qk_ncf", "attention_probs", "v_expand_converted_UFIXED_POINT_8", "av")
    encodings = [graph.enc(name) for name in encoding_names]
    meta = struct.pack("<4sIII", b"G3FX", 2, len(encodings), 0)
    for scale, offset in encodings:
        meta += struct.pack("<diI", scale, offset, 0)
    attention_scale_code = int(np.asarray(graph.values["attention_scale"]).reshape(-1)[0])
    meta += struct.pack("<HHI", attention_scale_code, 0, 0)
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
    parser.add_argument("--deterministic", type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        if args.deterministic:
            require(len(args.paths) == 1, "deterministic mode requires output")
            deterministic(args.deterministic, args.paths[0])
        else:
            require(len(args.paths) == 3, "generation mode requires trial, hidden, and output")
            generate(*args.paths)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.exit(1, "fixed T512 G3 fixture: {}\n".format(error))


if __name__ == "__main__":
    main()
