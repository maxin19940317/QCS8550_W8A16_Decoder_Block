#!/usr/bin/env python3
"""Derive weight and constant candidates from the registered FP32 model and audit the current weights.

The results are candidates: reproducing a documented count does not qualify any QNN rounding rule."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import contextlib
import json
import math
import struct
from pathlib import Path

from run_device import digest, is_within
from verify_bundle import manifest_group, manifest_inputs

ROOT = Path(__file__).resolve().parents[2]
PROJECTIONS = (("q", "self_attn.q_proj", 896, 896), ("k", "self_attn.k_proj", 896, 128),
               ("v", "self_attn.v_proj", 896, 128), ("o", "self_attn.o_proj", 896, 896),
               ("gate", "mlp.gate_proj", 896, 4864), ("up", "mlp.up_proj", 896, 4864),
               ("down", "mlp.down_proj", 4864, 896))
ENCODED = (("rms1_gamma", "input_layernorm.weight", 896, 255),
           ("rms2_gamma", "post_attention_layernorm.weight", 896, 255),
           ("q_bias", "self_attn.q_proj.bias", 896, 65535),
           ("k_bias", "self_attn.k_proj.bias", 128, 65535),
           ("v_bias", "self_attn.v_proj.bias", 128, 65535))


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def half_away(value):
    magnitude = abs(value)
    whole = math.floor(magnitude)
    if magnitude - whole >= 0.5:
        whole += 1
    return whole if value >= 0 else -whole


def quantize_weight(values, rows, width):
    """Spec section 6: FP32 scale, FP64 direct ratio, half away from zero, [-127, 127]."""
    if len(values) != rows * width:
        raise ValueError("bad weight shape")
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite weight")
    codes, scales = array.array("b", bytes(rows * width)), array.array("f", bytes(4 * rows))
    for n in range(rows):
        row = values[n * width:(n + 1) * width]
        amax = max(map(abs, row))
        scale = fp32(amax / 127.0)
        if amax == 0 or scale == 0:
            continue
        scales[n] = scale
        codes[n * width:(n + 1) * width] = array.array(
            "b", [max(-127, min(127, half_away(w * 127.0 / amax))) for w in row])
    return codes, scales


def affine_candidate(values, qmax):
    """Min/max affine encoding with zero included in the range."""
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite constant")
    low, high = min(min(values), 0.0), max(max(values), 0.0)
    if high == low:
        raise ValueError("constant has an empty range")
    scale = (high - low) / qmax
    offset = half_away(low / scale)
    codes = [max(0, min(qmax, half_away(v / scale - offset))) for v in values]
    return scale, offset, codes


class Model:
    def __init__(self, path):
        self.file = path.open("rb")
        count = struct.unpack("<Q", self.file.read(8))[0]
        self.header, self.base = json.loads(self.file.read(count)), 8 + count

    def close(self):
        self.file.close()

    def tensor(self, name, shape):
        entry = self.header["model.layers.12." + name]
        begin, end = entry["data_offsets"]
        count = 1
        for dimension in shape:
            count *= dimension
        if entry["dtype"] != "BF16" or entry["shape"] != shape or end - begin != 2 * count:
            raise ValueError("bad dtype or shape: " + name)
        self.file.seek(self.base + begin)
        data = self.file.read(end - begin)
        if len(data) != end - begin:
            raise ValueError("short tensor: " + name)
        wide = bytearray(4 * count)  # BF16 is the upper half of little-endian FP32.
        wide[2::4], wide[3::4] = data[0::2], data[1::2]
        values = array.array("f")
        values.frombytes(bytes(wide))
        return values


def derive(model_path, weights_path, output, summaries, projections=PROJECTIONS, encoded=ENCODED):
    with contextlib.closing(Model(model_path)) as model:
        derive_from(model, weights_path, output, summaries, projections, encoded)


def derive_from(model, weights_path, output, summaries, projections, encoded):
    current = weights_path.read_bytes()
    if len(current) != sum(rows * (width + 4) for _, _, width, rows in projections):
        raise ValueError("bad weight image length")
    image, table, offset = [], ["projection\tscale_diff\tcode_diff\tmax_code_diff\tcodes"], 0
    for name, key, width, rows in projections:
        codes, scales = quantize_weight(model.tensor(key + ".weight", [rows, width]), rows, width)
        old_codes = array.array("b", current[offset:offset + rows * width])
        old_scales = current[offset + rows * width:offset + rows * (width + 4)]
        offset += rows * (width + 4)
        scale_diff = sum(scales[n:n + 1].tobytes() != old_scales[4 * n:4 * n + 4] for n in range(rows))
        differences = [abs(a - b) for a, b in zip(codes, old_codes) if a != b]
        table.append("{}\t{}\t{}\t{}\t{}".format(name, scale_diff, len(differences),
                                                 max(differences, default=0), rows * width))
        image += [codes.tobytes(), scales.tobytes()]
    constants, files = {}, {}
    for name, key, count, qmax in encoded:
        scale, zero, codes = affine_candidate(model.tensor(key, [count]), qmax)
        if float("{:.4g}".format(scale)) != float(summaries[name]):
            raise ValueError("{}: scale {} differs from the committed summary {}".format(
                name, scale, summaries[name]))
        constants[name] = {"status": "DERIVED_CANDIDATE", "scale": scale, "offset": zero,
                           "qmax": qmax, "codes_file": name + ".codes"}
        files[name + ".codes"] = array.array("B" if qmax == 255 else "H", codes).tobytes()
    for name, value in (("rms1_bias_reshape", 0.0), ("rms2_bias_reshape", 0.0), ("rope_sign", [-1.0, 1.0]),
                        ("attention_scale", 0.125), ("o_in_zero", 0.0)):
        constants[name] = {"status": "EXACT_VALUE_ENCODING_UNKNOWN", "value": value}
    output.mkdir()
    (output / "weights_candidate.bin").write_bytes(b"".join(image))
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "weight_diff.tsv").write_text("\n".join(table) + "\n")
    (output / "constants.json").write_text(json.dumps(constants, indent=2, sort_keys=True) + "\n")


def run(model, weights, output, manifest=ROOT / "artifacts" / "manifest.sha256"):
    output = output.resolve()
    if not is_within(output, ROOT / "build"):
        raise ValueError("output directory must be inside build/")
    if digest(model) != manifest_group(manifest, "source").get("model.safetensors"):
        raise ValueError("model differs from the manifest")
    if digest(weights) != manifest_inputs(manifest).get("weights.bin"):
        raise ValueError("weights differ from the manifest")
    contract = json.loads((ROOT / "contracts" / "fixed" / "qnn_aligned_numeric.json").read_text())
    derive(model, weights, output, contract["constant_summaries"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        run(args.model, args.weights, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
