#!/usr/bin/env python3
"""Generate Task 3 exact fixtures from manifest-bound trial inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/common"), str(ROOT / "tools/fixed")]

from verify_bundle import manifest_entries


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_bound_inputs(trial, hidden, manifest_path=ROOT / "artifacts/manifest.sha256"):
    entries = manifest_entries(manifest_path)
    expected_hidden = entries.get("hidden_short.f32")
    expected_identity = entries.get("source/q3-t512-reset-range-trial-identity.txt")
    require(expected_hidden is not None and digest(hidden) == expected_hidden,
            "SHA-256 differs: hidden_short.f32")
    identity = trial / "identity.txt"
    require(expected_identity is not None and digest(identity) == expected_identity,
            "SHA-256 differs: trial identity.txt")
    lines = identity.read_text(encoding="utf-8").splitlines()
    result = {"hidden_short.f32": expected_hidden, "trial_identity": expected_identity}
    for name in ("graph_net.json", "graph.bin"):
        suffix = "  " + name
        matches = [line[:-len(suffix)] for line in lines if line.endswith(suffix)]
        require(len(matches) == 1, "identity must bind exactly one " + name)
        path = trial / name
        require(digest(path) == matches[0], "SHA-256 differs: " + name)
        result[name] = matches[0]
    return result


def is_within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def generate(trial, hidden, output):
    import numpy as np
    from run_qnn_prefill_candidate import Graph, encode_real, mix_add, rope_rows

    output = output.resolve()
    require(is_within(output, (ROOT / "build").resolve()) and output != (ROOT / "build").resolve(),
            "output must be inside build/")
    require(not output.exists() and output.parent.is_dir(), "output must be new")
    sources = verify_bound_inputs(trial, hidden)

    values = np.fromfile(hidden, dtype="<f4")
    require(values.size == 512 * 896, "hidden_short.f32 element count differs")
    graph = Graph(trial)
    cos, sin = rope_rows()
    mask = np.where(np.arange(512)[None, :] > np.arange(512)[:, None], -100.0, 0.0)
    graph.run({"hidden_in": values.reshape(512, 896), "cos": cos[:512], "sin": sin[:512],
               "mask": mask[None]})

    def host_codes(real, encoding):
        scale, offset = encoding
        low = np.float32(offset * scale)
        high = (65535 + offset) * scale
        span = np.float32(high) - low
        return np.clip(np.floor(65535 * (real.astype(np.float64) - low) / span + 0.5),
                       0, 65535).astype("<u2")

    def node_codes(real, encoding):
        return np.clip(encode_real(real, encoding), 0, 65535).astype("<u2")

    def rope_at_512(prefix, heads, cos_code, sin_code):
        x = graph.values[prefix + "_heads"][:, 511, :]
        input_encoding = graph.enc(prefix)
        input_real = (x.astype(np.float64) + input_encoding[1]) * input_encoding[0]
        swapped_real = np.concatenate((input_real[:, 32:], input_real[:, :32]), axis=1)
        swapped = node_codes(swapped_real, graph.enc(prefix + "_rope_swap"))
        swapped_encoding = graph.enc(prefix + "_rope_swap")
        signed = node_codes((swapped.astype(np.float64) + swapped_encoding[1]) * swapped_encoding[0] *
                            graph.real("rope_sign"), graph.enc(prefix + "_rope_signed"))
        signed_encoding = graph.enc(prefix + "_rope_signed")
        cos_real = (cos_code.astype(np.float64) + graph.enc("cos")[1]) * graph.enc("cos")[0]
        sin_real = (sin_code.astype(np.float64) + graph.enc("sin")[1]) * graph.enc("sin")[0]
        by_cos = node_codes(input_real * cos_real, graph.enc(prefix + "_rope_cos"))
        by_sin = node_codes((signed.astype(np.float64) + signed_encoding[1]) * signed_encoding[0] * sin_real,
                            graph.enc(prefix + "_rope_sin"))
        result = mix_add(by_cos, graph.enc(prefix + "_rope_cos"), by_sin,
                         graph.enc(prefix + "_rope_sin"), graph.enc(prefix + "_rope"))
        return x.reshape(1, heads, 64), np.clip(result, 0, 65535).astype("<u2")

    cos_512 = host_codes(cos[512], graph.enc("cos"))
    sin_512 = host_codes(sin[512], graph.enc("sin"))
    q_512, q_rope_512 = rope_at_512("q", 14, cos_512, sin_512)
    k_512, k_rope_512 = rope_at_512("k", 2, cos_512, sin_512)

    output.mkdir()
    arrays = {
        "hidden_expected.u16": graph.values["hidden_in"],
        "q.u16": graph.values["q"],
        "k.u16": graph.values["k"],
        "cos.u16": graph.values["cos"],
        "sin.u16": graph.values["sin"],
        "rope_sign.f32": graph.real("rope_sign").astype("<f4"),
        "q_rope.u16": graph.values["q_rope"],
        "k_out.u16": graph.values["k_out"],
        "cos_position512.u16": cos_512,
        "sin_position512.u16": sin_512,
        "q_position512.u16": q_512,
        "q_rope_position512.u16": q_rope_512.reshape(14, 1, 64),
        "k_position512.u16": k_512,
        "k_out_position512.u16": k_rope_512.reshape(1, 2, 64),
        "swiglu_gate.u16": np.asarray(graph.values["gate"], dtype="<u2").reshape(-1)[:4096],
        "swiglu_up.u16": np.asarray(graph.values["up"], dtype="<u2").reshape(-1)[:4096],
        "swiglu_product.u16": np.asarray(graph.values["silu_product"], dtype="<u2").reshape(-1)[:4096],
    }
    products = {}
    for name, array in arrays.items():
        path = output / name
        array.tofile(path)
        products[name] = {"shape": list(array.shape), "sha256": digest(path)}
    generator = Path(__file__).resolve()
    identity = {
        "generator": str(generator.relative_to(ROOT)),
        "generator_sha256": digest(generator),
        "sources": sources,
        "products": products,
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
    print("fixed prefill fixture: PASS")
    print("hidden codes: 458752")
    print("q_rope codes: 458752")
    print("k_out codes: 65536")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("hidden", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.trial.resolve(), args.hidden.resolve(), args.output)


if __name__ == "__main__":
    main()
