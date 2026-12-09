"""Build the CPU reference and run the three scenes from the pinned device images."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import subprocess
from pathlib import Path

from run_device import digest, is_within
from verify_bundle import parse_hashes

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools" / "dynamic" / "decoder_block_ref.cpp"
INPUTS = ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")
LINEARS = (("q", 896, 896), ("k", 896, 128), ("v", 896, 128), ("o", 896, 896),
           ("gate", 896, 4864), ("up", 896, 4864), ("down", 4864, 896))
VECTORS = (("input_layernorm_weight", 896), ("post_attention_layernorm_weight", 896),
           ("self_attn_q_proj_bias", 896), ("self_attn_k_proj_bias", 128),
           ("self_attn_v_proj_bias", 128))
ROPE_BYTES = 4608 * 64 * 4


def split_images(weights, constants):
    """Return the reference input files cut out of the two device images."""
    parts, offset = {}, 0
    for name, width, outputs in LINEARS:
        size = outputs * (width + 4)
        parts[f"weights/{name}.w8pc"] = weights[offset:offset + size]
        offset += size
    if offset != len(weights):
        raise ValueError("bad weight image length")
    offset = 0
    for name, count in VECTORS:
        parts[f"constants/model_layers_12_{name}.f32"] = constants[offset:offset + 4 * count]
        offset += 4 * count
    if len(constants) - offset != ROPE_BYTES:
        raise ValueError("bad constant image length")
    parts["rope.f32"] = constants[offset:]
    return parts


def run(inputs, output):
    output = output.resolve()
    if not is_within(output, ROOT / "build"):
        raise ValueError("output directory must be inside build/")
    manifest = parse_hashes(ROOT / "artifacts" / "manifest.sha256")
    for name in INPUTS:
        if digest(inputs / name) != manifest[name]:
            raise ValueError(f"input differs from the manifest: {name}")
    output.mkdir()
    work = output / "work"
    (work / "weights").mkdir(parents=True)
    (work / "constants").mkdir()
    for name, data in split_images((inputs / "weights.bin").read_bytes(),
                                   (inputs / "constants.bin").read_bytes()).items():
        (work / name).write_bytes(data)
    (work / "hidden_prefill.f32").write_bytes(
        (inputs / "hidden_short.f32").read_bytes() + (inputs / "hidden_next.f32").read_bytes())
    binary = work / "decoder_block_ref"
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", str(SOURCE), "-o", str(binary)], check=True)
    outputs = []
    for scene, hidden, batch in (("short", inputs / "hidden_short.f32", 1),
                                 ("long", inputs / "hidden_long.f32", 1),
                                 ("prefill", work / "hidden_prefill.f32", 512)):
        subprocess.run([str(binary), str(work / "weights"), str(work / "constants"), str(work / "rope.f32"),
                        str(hidden), str(batch), str(output / scene)], check=True)
        outputs += [f"{scene}/{tensor}.f32" for tensor in ("y", "k", "v")]
    lines = [f"{digest(SOURCE)}  decoder_block_ref.cpp"]
    lines += [f"{manifest[name]}  {name}" for name in INPUTS]
    lines += [f"{digest(output / name)}  {name}" for name in outputs]
    (output / "reference.sha256").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.inputs, args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
