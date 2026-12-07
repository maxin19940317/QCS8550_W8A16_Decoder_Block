"""Assemble fixed decoder-block device inputs from model and FP32 archives."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_ID = ROOT / "docs/validation/2026-12-03-w8pc-linear-device-probe/sim-identity.txt"
HIDDEN_ID = ROOT / "docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/freeze.txt"
HIDDEN_STRIDE = 896 * 4
TENSORS = (("input_layernorm.weight", 896), ("post_attention_layernorm.weight", 896),
           ("self_attn.q_proj.bias", 896), ("self_attn.k_proj.bias", 128),
           ("self_attn.v_proj.bias", 128))


def hashes(path):
    entries = {}
    for line in path.read_text().splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and len(fields[0]) == 64:
            entries[Path(fields[1]).name] = fields[0]
    return entries


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"hash differs: {path}")
    return data


def constants(model):
    expected = next(s.partition("=")[2] for s in WEIGHT_ID.read_text().splitlines()
                    if s.startswith("model_sha256="))
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("model differs from the recorded safetensors")
        f.seek(0)
        count = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(count))
        for name, n in TENSORS:
            entry = header["model.layers.12." + name]
            begin, end = entry["data_offsets"]
            if entry["dtype"] != "BF16" or entry["shape"] != [n] or end - begin != 2 * n:
                raise ValueError(f"bad dtype or shape: {name}")
            f.seek(8 + count + begin)
            bf = f.read(end - begin)
            if len(bf) != end - begin:
                raise ValueError(f"short tensor: {name}")
            yield b"".join(b"\0\0" + bf[i:i + 2] for i in range(0, len(bf), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "weights", "rope", "hidden", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    weight_hashes = hashes(WEIGHT_ID)
    w = b"".join(pinned(args.weights / (name + ".w8pc"), weight_hashes[name + ".w8pc"])
                 for name in ("q", "k", "v", "o", "gate", "up", "down"))
    rope = args.rope.read_bytes()
    if len(rope) != 4608 * 64 * 4:
        raise ValueError("bad RoPE table length")
    c = b"".join(constants(args.model)) + rope
    hidden_hashes = hashes(HIDDEN_ID)
    h = {name: pinned(args.hidden / name, hidden_hashes[name]) for name in
         ("hidden_short.f32", "hidden_long.f32")}
    if len(h["hidden_short.f32"]) != 512 * HIDDEN_STRIDE or len(h["hidden_long.f32"]) != 4096 * HIDDEN_STRIDE:
        raise ValueError("bad hidden state shape")
    args.output.mkdir()
    files = {"weights.bin": w, "constants.bin": c, **h,
             "hidden_next.f32": h["hidden_long.f32"][512 * HIDDEN_STRIDE:513 * HIDDEN_STRIDE]}
    for name, data in files.items():
        (args.output / name).write_bytes(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {name}")


if __name__ == "__main__":
    main()
