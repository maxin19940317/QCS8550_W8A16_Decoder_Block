#!/usr/bin/env python3
"""Build the fixed-route device images from the registered QNN evidence and the numeric contract.

fixed_weights.bin        q/k/v/o/gate/up/down as INT8 codes followed by FP32 row scales
fixed_c512.bin, _c4096   one encoding profile each (layout below)
fixed_prefix_k/v.u16     the archived initial KV of the long scene, [row][kv_head][head_dim]

Profile layout, little-endian:
  header    "QFX1", u32 version, capacity, rope_first, rope_rows, encodings, constants, 0; f64 epsilon
  encoding  char name[32]; f64 scale; i32 offset; u32 graph (0 stateful, 1 L0)
  constant  char name[32]; u32 dtype (1 u8, 2 u16, 3 s32), count; f64 scale; i32 offset; u32 0;
            the codes, zero padded to 8 bytes
  RoPE      u16 cos[rope_rows][64] then u16 sin[rope_rows][64]

Nothing is written unless every item is present and consistent."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import hashlib
import json
import shutil
import struct
from pathlib import Path

from run_device import is_within
from run_qnn_reference import CONTRACT, DIMENSIONS, PREFIX_ROWS

ROOT = Path(__file__).resolve().parents[2]
MAGIC, VERSION = b"QFX1", 1
HEADER, ENCODING, CONSTANT = struct.Struct("<4s7Id"), struct.Struct("<32sdiI"), struct.Struct("<32sIIdiI")
DTYPES = {"UFIXED_POINT_8": (1, "B"), "UFIXED_POINT_16": (2, "H"), "SFIXED_POINT_32": (3, "i")}
CONSTANTS = (("rms1_gamma", 896), ("rms2_gamma", 896), ("q_bias", 896), ("k_bias", 128), ("v_bias", 128),
             ("rope_sign", 64), ("attention_scale", 1), ("o_in_zero", 896), ("rms1_bias_reshape", 896),
             ("rms2_bias_reshape", 896))
PROJECTIONS = (("q", 896, 896), ("k", 128, 896), ("v", 128, 896), ("o", 896, 896), ("gate", 4864, 896),
               ("up", 4864, 896), ("down", 896, 4864))
# capacity: (evidence scene, first RoPE position, rows, graphs as (graph id, contract scenario))
PROFILES = {512: ("short", 0, 512, ((0, "short_stateful"), (1, "short_l0"))),
            4096: ("long", PREFIX_ROWS, 128, ((0, "long_stateful"),))}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same_encoding(a, b):
    return a["scale"] == b["scale"] and a["offset"] == b["offset"]


def name_field(name):
    data = name.encode("ascii")
    require(len(data) < 32, "name too long: " + name)
    return data


def weight_image(evidence):
    parts = []
    for name, rows, width in PROJECTIONS:
        image, shape = evidence.weight_image(name)
        require(list(shape) == [rows, width] and len(image) == rows * (width + 4), "bad weight shape: " + name)
        parts.append(image)
    return b"".join(parts)


def profile_image(evidence, contract, capacity):
    scene, first, rows, graphs = PROFILES[capacity]
    encodings = []
    for graph, scenario in graphs:
        tensors = contract["activation_encodings"][scenario]["tensors"]
        encodings += [(name, tensors[name], graph) for name in sorted(tensors)]
    kv8 = contract["converted_kv"]["c{}".format(capacity)]
    encodings += [(side + "_kv8", kv8[side], 0) for side in ("k", "v")]
    blocks = []
    for name, entry, graph in encodings:
        blocks.append(ENCODING.pack(name_field(name), entry["scale"], entry["offset"], graph))
    for name, count in CONSTANTS:
        entry = evidence.entry("constants", name)
        require(entry["dtype"] in DTYPES, "unexpected constant type: " + name)
        dtype, typecode = DTYPES[entry["dtype"]]
        codes = evidence.codes("constants", name)
        require(codes.typecode == typecode and len(codes) == count, "bad constant: " + name)
        e = entry["encoding"]
        data = codes.tobytes()
        blocks.append(CONSTANT.pack(name_field(name), dtype, count, e["scale"], e["offset"], 0))
        blocks.append(data + bytes(-len(data) % 8))
    for name in ("cos", "sin"):
        entry = evidence.entry(scene, name)
        # One RoPE table serves every graph of the profile, so all of them must encode it alike.
        for _, scenario in graphs:
            require(same_encoding(contract["activation_encodings"][scenario]["tensors"][name], entry["encoding"]),
                    "RoPE encoding differs from the contract: " + name)
        codes = evidence.codes(scene, name)
        require(codes.typecode == "H" and len(codes) == rows * DIMENSIONS["head_dim"], "bad RoPE size: " + name)
        blocks.append(codes.tobytes())
    header = HEADER.pack(MAGIC, VERSION, capacity, first, rows, len(encodings), len(CONSTANTS), 0,
                         evidence.epsilon())
    return header + b"".join(blocks)


def prefix_image(evidence, contract, side):
    stored = contract["activation_encodings"]["long_stateful"]["tensors"][side + "_out"]
    require(same_encoding(stored, evidence.entry("long_prefix", "past_" + side)["encoding"]),
            "initial KV encoding differs from the contract: " + side)
    codes = evidence.prefix_rows(side, PREFIX_ROWS)
    require(codes.typecode == "H" and len(codes) == PREFIX_ROWS * DIMENSIONS["kv_heads"] * DIMENSIONS["head_dim"],
            "bad initial KV size: " + side)
    return codes.tobytes()


def build(evidence, contract):
    """Every image by file name."""
    images = {"fixed_weights.bin": weight_image(evidence)}
    for capacity in PROFILES:
        images["fixed_c{}.bin".format(capacity)] = profile_image(evidence, contract, capacity)
    for side in ("k", "v"):
        images["fixed_prefix_{}.u16".format(side)] = prefix_image(evidence, contract, side)
    return images


def read_profile(data):
    """Parse a profile image; reject truncated or trailing bytes."""
    offset = 0

    def take(size):
        nonlocal offset
        require(offset + size <= len(data), "truncated profile")
        part = data[offset:offset + size]
        offset += size
        return part

    magic, version, capacity, first, rows, encodings, constants, _, epsilon = HEADER.unpack(take(HEADER.size))
    require(magic == MAGIC and version == VERSION, "not a fixed-route profile")
    result = {"capacity": capacity, "rope_first": first, "rope_rows": rows, "epsilon": epsilon,
              "encodings": {}, "constants": {}}
    for _ in range(encodings):
        name, scale, shift, graph = ENCODING.unpack(take(ENCODING.size))
        result["encodings"][graph, name.rstrip(b"\0").decode()] = (scale, shift)
    typecodes = dict(DTYPES.values())
    for _ in range(constants):
        name, dtype, count, scale, shift, _ = CONSTANT.unpack(take(CONSTANT.size))
        require(dtype in typecodes, "unknown constant type")
        codes = array.array(typecodes[dtype])
        size = count * codes.itemsize
        codes.frombytes(take(size))
        take(-size % 8)
        result["constants"][name.rstrip(b"\0").decode()] = (codes, scale, shift)
    for name in ("cos", "sin"):
        result[name] = array.array("H", take(rows * DIMENSIONS["head_dim"] * 2))
    require(offset == len(data), "trailing bytes in profile")
    return result


def write(images, output):
    output = output.resolve()
    require(is_within(output, ROOT / "build"), "output directory must be inside build/")
    output.mkdir()
    try:
        for name, data in images.items():
            (output / name).write_bytes(data)
    except OSError:
        shutil.rmtree(str(output))
        raise
    return ["{}  fixed/{}".format(hashlib.sha256(data).hexdigest(), name) for name, data in images.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        import qnn_evidence_data
        with qnn_evidence_data.opened(args.archive) as evidence:
            images = build(evidence, json.loads(CONTRACT.read_text()))
        print("\n".join(write(images, args.output)))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
