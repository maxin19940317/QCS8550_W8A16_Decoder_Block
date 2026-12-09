"""Assemble fixed decoder-block device inputs from model and FP32 archives."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_IDENTITIES = ROOT / "artifacts" / "input-sources.sha256"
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


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"hash differs: {path}")
    return data


def constants(model, expected):
    with model.open("rb") as f:
        if digest(model) != expected:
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
    expected = hashes(SOURCE_IDENTITIES)
    w = b"".join(pinned(args.weights / (name + ".w8pc"), expected[name + ".w8pc"])
                 for name in ("q", "k", "v", "o", "gate", "up", "down"))
    rope = args.rope.read_bytes()
    if len(rope) != 4608 * 64 * 4:
        raise ValueError("bad RoPE table length")
    c = b"".join(constants(args.model, expected["model.safetensors"])) + rope
    h = {name: pinned(args.hidden / name, expected[name]) for name in
         ("hidden_short.f32", "hidden_long.f32")}
    if len(h["hidden_short.f32"]) != 512 * HIDDEN_STRIDE or len(h["hidden_long.f32"]) != 4096 * HIDDEN_STRIDE:
        raise ValueError("bad hidden state shape")
    args.output.mkdir()
    files = {"weights.bin": w, "constants.bin": c, **h,
             "hidden_next.f32": h["hidden_long.f32"][512 * HIDDEN_STRIDE:513 * HIDDEN_STRIDE]}
    for name, data in files.items():
        if name in expected and hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"assembled artifact differs: {name}")
        (args.output / name).write_bytes(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {name}")


if __name__ == "__main__":
    main()
