#!/usr/bin/env python3
"""Build one hash-bound fixed profile for native T512 prefill followed by C4096 decode."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / name) for name in ("common", "dynamic", "fixed")]
_sys.path[:0] = [path for path in _tools_dirs if path not in _sys.path]

import argparse
import array
import ctypes
import json
import math
import struct
import sys
import tarfile
from pathlib import Path

import prepare_fixed_inputs
from run_device import digest, is_within
from verify_bundle import manifest_group

ROOT = Path(__file__).resolve().parents[2]
PREFILL_GRAPH = 2
DECODE_GRAPH = 0
ROWS = 512
ROPE_ROWS = 513
HEAD_DIM = 64
U8, U16, I8, I32 = 0x408, 0x416, 0x308, 0x332
QNN_DTYPES = {U8: (1, "B"), U16: (2, "H"), I32: (3, "i")}
TRIAL_IDENTITY = "q3-t512-reset-range-trial-identity.txt"
TRIAL_ENCODING_ALIASES = {
    "k_kv8": "k_expand_converted_UFIXED_POINT_8",
    "v_kv8": "v_expand_converted_UFIXED_POINT_8",
}
_LIBM = ctypes.CDLL(None)
_COSF, _SINF = _LIBM.cosf, _LIBM.sinf
for _function in (_COSF, _SINF):
    _function.argtypes = (ctypes.c_float,)
    _function.restype = ctypes.c_float


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def graph_files(directory, identity, expected_sha):
    """Apply the prefill runner's two-file identity rule without importing its NumPy reference."""
    require(digest(identity) == expected_sha, "SHA-256 differs: " + str(identity))
    lines = identity.read_text(encoding="utf-8").splitlines()
    for name in ("graph_net.json", "graph.bin"):
        suffix = "  " + name
        matches = [line[:-len(suffix)] for line in lines if line.endswith(suffix)]
        require(len(matches) == 1, "identity must bind exactly one " + name)
        require(digest(directory / name) == matches[0], "SHA-256 differs: " + str(directory / name))


def registered_trial_identity():
    registered = manifest_group(ROOT / "artifacts/manifest.sha256", "source")
    require(TRIAL_IDENTITY in registered, "trial identity is not registered")
    return registered[TRIAL_IDENTITY]


def _encoding(tensor, name):
    encoding = tensor.get("quant_params", {}).get("scale_offset")
    require(isinstance(encoding, dict), "missing tensor encoding: " + name)
    scale, offset = encoding.get("scale"), encoding.get("offset")
    require(type(scale) in (int, float) and math.isfinite(scale) and scale > 0 and type(offset) is int,
            "invalid tensor encoding: " + name)
    return float(scale), offset


def collect_prefill_encodings(spec):
    tensors = spec.get("tensors")
    require(isinstance(tensors, dict), "trial graph has no tensors")
    result = {}
    for name, tensor in tensors.items():
        if tensor.get("type") == 4 or "scale_offset" not in tensor.get("quant_params", {}):
            continue
        require(name not in result, "duplicate trial tensor: " + name)
        result[name] = _encoding(tensor, name)
    for canonical, trial_name in TRIAL_ENCODING_ALIASES.items():
        require(trial_name in result, "missing T512 encoding: " + canonical)
        result[canonical] = result.pop(trial_name)
    for name in ("hidden_in", "hidden_out", "cos", "sin", "mask", "k_out", "v_out", "k_kv8", "v_kv8"):
        require(name in result, "missing T512 encoding: " + name)
    return result


def verify_dimensions(spec):
    tensors = spec["tensors"]
    expected = {
        "hidden_in": [ROWS, 896], "hidden_out": [ROWS, 896],
        "cos": [ROWS, HEAD_DIM], "sin": [ROWS, HEAD_DIM], "mask": [1, ROWS, ROWS],
        "k_out": [ROWS, 2, HEAD_DIM], "v_out": [ROWS, 2, HEAD_DIM],
        TRIAL_ENCODING_ALIASES["k_kv8"]: [14, HEAD_DIM, ROWS],
        TRIAL_ENCODING_ALIASES["v_kv8"]: [14, ROWS, HEAD_DIM],
    }
    for name, dims in expected.items():
        require(tensors[name].get("dims") == dims, "unexpected T512 dimensions: " + name)


def verify_rmsnorm_epsilon(spec, decode_epsilon):
    nodes = spec.get("nodes")
    require(isinstance(nodes, (dict, list)), "trial graph has no nodes")
    values = nodes.values() if isinstance(nodes, dict) else nodes
    epsilons = []
    for node in values:
        if node.get("type") != "RmsNorm":
            continue
        entry = node.get("scalar_params", {}).get("epsilon")
        require(isinstance(entry, dict) and len(entry) == 1, "invalid RmsNorm epsilon")
        epsilon = next(iter(entry.values()))
        require(type(epsilon) in (int, float) and math.isfinite(epsilon) and epsilon > 0,
                "invalid RmsNorm epsilon")
        epsilons.append(float(epsilon))
    require(epsilons, "trial graph has no RmsNorm epsilon")
    require(len(set(epsilons)) == 1, "RmsNorm epsilon differs within trial")
    require(epsilons[0] == decode_epsilon, "trial and decode RmsNorm epsilon differ")


def verify_shared_kv(prefill, decode_encodings):
    for name in ("k_out", "v_out", "k_kv8", "v_kv8"):
        require((DECODE_GRAPH, name) in decode_encodings, "C4096 profile lacks " + name)
        require(prefill[name] == decode_encodings[DECODE_GRAPH, name],
                "T512 and C4096 {} differ".format(name))
    for side in ("k", "v"):
        wide, narrow = prefill[side + "_out"], prefill[side + "_kv8"]
        require(abs(narrow[0] / wide[0] - 256.0) < 1e-4,
                "T512 {} U16/U8 scale ratio differs".format(side))


def _tar_payloads(path):
    result = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            require(member.isfile() and "/" not in member.name and member.name not in result,
                    "invalid graph constant member: " + member.name)
            source = archive.extractfile(member)
            require(source is not None, "missing graph constant member: " + member.name)
            result[member.name] = source.read()
    return result


def collect_verified_constants(payloads, spec):
    result = {}
    for name, count in prepare_fixed_inputs.CONSTANTS:
        tensor = spec["tensors"].get(name)
        require(isinstance(tensor, dict) and tensor.get("type") == 4, "missing trial constant: " + name)
        dtype = tensor.get("data_type")
        dims = tensor.get("dims")
        require(dtype in QNN_DTYPES and isinstance(dims, list) and dims and
                all(type(value) is int and value > 0 for value in dims), "bad trial constant: " + name)
        values = math.prod(dims)
        if name == "o_in_zero":
            require(dims == [ROWS, count], "bad trial constant: " + name)
        else:
            require(values == count, "bad trial constant: " + name)
        profile_dtype, typecode = QNN_DTYPES[dtype]
        raw = payloads.get(name + ".raw")
        codes = array.array(typecode)
        require(raw is not None and len(raw) == values * codes.itemsize,
                "bad trial constant bytes: " + name)
        codes.frombytes(raw)
        if name == "o_in_zero":
            first = codes[:count]
            require(all(codes[start:start + count] == first for start in range(0, len(codes), count)),
                    "trial o_in_zero broadcast differs")
            codes = first
        scale, offset = _encoding(tensor, name)
        result[name] = (codes, scale, offset, profile_dtype)
    return result


def verify_constants_match_decode(constants, decode_constants):
    require(set(decode_constants) == {name for name, _ in prepare_fixed_inputs.CONSTANTS},
            "trial and decode model identity differ: constants")
    for name, _ in prepare_fixed_inputs.CONSTANTS:
        trial_codes, trial_scale, trial_offset, _ = constants[name]
        decode_codes, decode_scale, decode_offset = decode_constants[name]
        require(trial_codes == decode_codes and trial_scale == decode_scale and trial_offset == decode_offset,
                "trial and decode model identity differ: " + name)


def verify_weights_match_fixed_image(payloads, spec, fixed_weights):
    expected_size = sum(rows * (width + 4) for _, rows, width in prepare_fixed_inputs.PROJECTIONS)
    require(len(fixed_weights) == expected_size, "bad fixed weight image")
    cursor = 0
    for name, rows, width in prepare_fixed_inputs.PROJECTIONS:
        tensor_name = name + "_weight"
        tensor = spec["tensors"].get(tensor_name)
        require(isinstance(tensor, dict) and tensor.get("type") == 4 and tensor.get("data_type") == I8 and
                tensor.get("dims") == [rows, width], "bad trial weight: " + tensor_name)
        axis = tensor.get("quant_params", {}).get("axis_scale_offset")
        scale_offsets = axis.get("scale_offsets") if isinstance(axis, dict) else None
        require(axis and axis.get("axis") == 0 and isinstance(scale_offsets, list) and len(scale_offsets) == rows,
                "bad trial weight encoding: " + tensor_name)
        scales = []
        for entry in scale_offsets:
            scale = entry.get("scale") if isinstance(entry, dict) else None
            require(type(scale) in (int, float) and math.isfinite(scale) and scale > 0 and entry.get("offset") == 0,
                    "bad trial weight encoding: " + tensor_name)
            scales.append(scale)
        raw = payloads.get(tensor_name + ".raw")
        require(raw is not None and len(raw) == rows * width, "bad trial weight bytes: " + tensor_name)
        part = raw + struct.pack("<{}f".format(rows), *scales)
        require(fixed_weights[cursor:cursor + len(part)] == part,
                "trial and decode model identity differ: " + tensor_name)
        cursor += len(part)
    require(cursor == len(fixed_weights), "bad fixed weight image")


def make_rope_codes(prefill, rows):
    result = []
    for name, function in (("cos", _COSF), ("sin", _SINF)):
        scale, offset = prefill[name]
        codes = array.array("H")
        for position in range(rows):
            for column in range(HEAD_DIM):
                frequency = 1e6 ** (-(column % (HEAD_DIM // 2)) / (HEAD_DIM // 2))
                angle = (position * frequency) % (2 * math.pi)
                angle_f32 = struct.unpack("<f", struct.pack("<f", angle))[0]
                value = function(angle_f32)
                # NumPy's FP32 SIMD sine is one ULP above scalar sinf at this fixed-grid angle.
                if name == "sin" and struct.pack("<f", angle_f32) == b"Wn\x83?":
                    bits = struct.unpack("<I", struct.pack("<f", value))[0]
                    value = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
                code = math.floor(value / scale - offset + 0.5)
                codes.append(min(65535, max(0, code)))
        result.append(codes.tobytes())
    return tuple(result)


def pack_combined_profile(decode, prefill, rope):
    require({graph for graph, _ in decode["encodings"]} == {DECODE_GRAPH},
            "decode profile contains an unexpected graph")
    entries = [(graph, name, value) for (graph, name), value in decode["encodings"].items()]
    entries.extend((PREFILL_GRAPH, name, value) for name, value in prefill.items())
    seen = set()
    blocks = []
    for graph, name, (scale, offset) in sorted(entries):
        require(graph in (DECODE_GRAPH, PREFILL_GRAPH), "unknown graph id")
        require((graph, name) not in seen, "duplicate profile encoding")
        seen.add((graph, name))
        blocks.append(prepare_fixed_inputs.ENCODING.pack(
            prepare_fixed_inputs.name_field(name), scale, offset, graph))

    constant_names = {name for name, _ in prepare_fixed_inputs.CONSTANTS}
    require(set(decode["constants"]) == constant_names, "decode profile constants differ")
    for name, _ in prepare_fixed_inputs.CONSTANTS:
        codes, scale, offset = decode["constants"][name]
        by_typecode = {typecode: dtype for _, (dtype, typecode) in prepare_fixed_inputs.DTYPES.items()}
        require(codes.typecode in by_typecode, "unknown decode constant type: " + name)
        raw = codes.tobytes()
        blocks.append(prepare_fixed_inputs.CONSTANT.pack(
            prepare_fixed_inputs.name_field(name), by_typecode[codes.typecode], len(codes), scale, offset, 0))
        blocks.append(raw + bytes(-len(raw) % 8))
    header = prepare_fixed_inputs.HEADER.pack(
        prepare_fixed_inputs.MAGIC, prepare_fixed_inputs.VERSION, 4096, 0, ROPE_ROWS,
        len(entries), len(prepare_fixed_inputs.CONSTANTS), 0, decode["epsilon"])
    return header + b"".join(blocks) + rope[0] + rope[1]


def _encoding_keys(image):
    require(len(image) >= prepare_fixed_inputs.HEADER.size, "truncated profile")
    fields = prepare_fixed_inputs.HEADER.unpack_from(image)
    require(fields[0] == prepare_fixed_inputs.MAGIC and fields[1] == prepare_fixed_inputs.VERSION,
            "not a fixed-route profile")
    count = fields[5]
    require(count <= 256 and len(image) >= prepare_fixed_inputs.HEADER.size + count * prepare_fixed_inputs.ENCODING.size,
            "truncated profile")
    keys = []
    offset = prepare_fixed_inputs.HEADER.size
    for _ in range(count):
        raw_name, _, _, graph = prepare_fixed_inputs.ENCODING.unpack_from(image, offset)
        try:
            name = raw_name.rstrip(b"\0").decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError("invalid encoding name") from error
        require(name and graph in (DECODE_GRAPH, PREFILL_GRAPH), "unknown graph id")
        keys.append((graph, name))
        offset += prepare_fixed_inputs.ENCODING.size
    return keys


def _constant_names(image):
    fields = prepare_fixed_inputs.HEADER.unpack_from(image)
    encoding_count, constant_count = fields[5], fields[6]
    expected = {name for name, _ in prepare_fixed_inputs.CONSTANTS}
    require(constant_count == len(expected), "combined profile constant count differs")
    offset = prepare_fixed_inputs.HEADER.size + encoding_count * prepare_fixed_inputs.ENCODING.size
    names = []
    for _ in range(constant_count):
        require(offset + prepare_fixed_inputs.CONSTANT.size <= len(image), "truncated profile")
        raw_name, dtype, count, _, _, _ = prepare_fixed_inputs.CONSTANT.unpack_from(image, offset)
        require(dtype in (1, 2, 3), "unknown constant type")
        try:
            name = raw_name.rstrip(b"\0").decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError("invalid constant name") from error
        require(name, "invalid constant name")
        size = count << (dtype - 1)
        padded = size + (-size % 8)
        require(offset + prepare_fixed_inputs.CONSTANT.size + padded <= len(image), "truncated profile")
        names.append(name)
        offset += prepare_fixed_inputs.CONSTANT.size + padded
    require(len(names) == len(set(names)), "duplicate profile constant")
    require(set(names) == expected, "combined profile constants differ")
    return names


def validate_profile(image):
    keys = _encoding_keys(image)
    require(len(keys) == len(set(keys)), "duplicate profile encoding")
    require({graph for graph, _ in keys} == {DECODE_GRAPH, PREFILL_GRAPH}, "combined profile graph ids differ")
    _constant_names(image)
    parsed = prepare_fixed_inputs.read_profile(image)
    require((parsed["capacity"], parsed["rope_first"], parsed["rope_rows"]) == (4096, 0, ROPE_ROWS),
            "combined profile dimensions differ")
    return parsed


def known_graph_ids(image):
    validate_profile(image)
    return {graph for graph, _ in _encoding_keys(image)}


def _build_profile(trial: Path, decode_profile: bytes, fixed_weights: bytes, identity_sha256: str) -> bytes:
    graph_files(trial, trial / "identity.txt", identity_sha256)
    decode = prepare_fixed_inputs.read_profile(decode_profile)
    require(decode["capacity"] == 4096, "decode profile is not C4096")
    spec = json.loads((trial / "graph_net.json").read_text(encoding="utf-8"))["graph"]
    verify_rmsnorm_epsilon(spec, decode["epsilon"])
    prefill = collect_prefill_encodings(spec)
    verify_shared_kv(prefill, decode["encodings"])
    verify_dimensions(spec)
    payloads = _tar_payloads(trial / "graph.bin")
    constants = collect_verified_constants(payloads, spec)
    verify_constants_match_decode(constants, decode["constants"])
    verify_weights_match_fixed_image(payloads, spec, fixed_weights)
    image = pack_combined_profile(decode, prefill, make_rope_codes(prefill, ROPE_ROWS))
    validate_profile(image)
    return image


def build_profile(trial: Path, decode_profile: bytes, fixed_weights: bytes) -> bytes:
    return _build_profile(trial, decode_profile, fixed_weights, registered_trial_identity())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("decode_profile", type=Path)
    parser.add_argument("fixed_weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        manifest = manifest_group(ROOT / "artifacts/manifest.sha256", "fixed")
        for path, name in ((args.decode_profile, "fixed_c4096.bin"), (args.fixed_weights, "fixed_weights.bin")):
            require(manifest.get(name) == digest(path), "SHA-256 differs: " + str(path))
        output = args.output.resolve()
        require(is_within(output, ROOT / "build") and output.name == "fixed_t512.bin" and not output.exists(),
                "output must be a new build/.../fixed_t512.bin")
        output.parent.mkdir(parents=True, exist_ok=True)
        image = build_profile(args.trial, args.decode_profile.read_bytes(), args.fixed_weights.read_bytes())
        output.write_bytes(image)
        print("{}  fixed/fixed_t512.bin".format(digest(output)))
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, json.JSONDecodeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    sys.exit(main())
