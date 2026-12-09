#!/usr/bin/env python3
"""Run the fixed-encoding host reference for the short and long scenes.

Every result is advisory: rounding, constant encodings and QNN tensors are unresolved, so the block
status stays NOT_READY whatever the numbers are."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
import subprocess
from pathlib import Path

from run_device import digest, is_within
from verify_bundle import manifest_inputs

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts" / "fixed" / "qnn_aligned_numeric.json"
SOURCES = ("tools/fixed/qnn_fixed_ref.cpp", "tools/fixed/qnn_fixed/codec.hpp", "tools/fixed/qnn_fixed/linear.hpp",
           "tools/fixed/qnn_fixed/block.hpp")
POLICIES = ("fp64_combined_half_away", "fp64_combined_half_even", "fp64_split_half_away",
            "fp32_combined_half_away")
ASSUMPTIONS = ("node_output_fp64", "masked_slots_not_evaluated", "rope_cos_sin_repeated_halves",
               "derived_candidate_constants", "documented_candidate_weights")
PREFIX_ROWS = 3968
DIMENSIONS = {"hidden": 896, "heads": 14, "kv_heads": 2, "head_dim": 64, "ffn": 4864}
INPUTS = ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32")
ROPE_BYTES = 4608 * 64 * 4
UNRESOLVED_EXIT = 3


def write_spec(directory, name, dimensions, graph, encodings, kv8, weights, constants, epsilon=1e-6):
    """Write one spec file; constants are written beside it as FP64 values."""
    lines = ["dim {hidden} {heads} {kv_heads} {head_dim} {ffn}".format(**dimensions),
             "epsilon {!r}".format(epsilon)]
    for tensor, e in sorted(encodings.items()):
        lines.append("enc {} {!r} {}".format(tensor, e["scale"], e["offset"]))
    for side, e in sorted(kv8.items()):
        lines.append("kv8 {} {!r} {}".format(side, e["scale"], e["offset"]))
    for weight, (path, rows, width) in sorted(weights.items()):
        lines.append("weight {} {} {} {}".format(weight, path, rows, width))
    for constant, values in sorted(constants.items()):
        (directory / (constant + ".f64")).write_bytes(array.array("d", values).tobytes())
        lines.append("const {0} {0}.f64".format(constant))
    for node in graph["nodes"]:
        lines.append(" ".join(["node", node["output"], node["op"]] + node["inputs"]))
    path = directory / (name + ".spec")
    path.write_text("\n".join(lines) + "\n")
    return path


def compile_reference(binary):
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-I", str(ROOT / "tools" / "fixed" / "qnn_fixed"), str(ROOT / "tools" / "fixed" / "qnn_fixed_ref.cpp"),
                    "-o", str(binary)], check=True)


def candidate_constants(candidates):
    """Dequantized candidate constants, plus the exact values of those without a known encoding."""
    described = json.loads((candidates / "constants.json").read_text())
    values = {}
    for name, entry in described.items():
        if entry["status"] == "DERIVED_CANDIDATE":
            codes = array.array("B" if entry["qmax"] == 255 else "H",
                                (candidates / entry["codes_file"]).read_bytes())
            values[name] = [entry["scale"] * (code + entry["offset"]) for code in codes]
    half = DIMENSIONS["head_dim"] // 2
    sign = described["rope_sign"]["value"]
    values["rope_sign"] = [sign[0]] * half + [sign[1]] * half
    values["attention_scale"] = [described["attention_scale"]["value"]]
    for name in ("o_in_zero", "rms1_bias_reshape", "rms2_bias_reshape"):
        values[name] = [described[name]["value"]] * DIMENSIONS["hidden"]
    return values


def split_weights(image, directory):
    h, k, ffn = DIMENSIONS["hidden"], DIMENSIONS["kv_heads"] * DIMENSIONS["head_dim"], DIMENSIONS["ffn"]
    shapes = (("q", h, h), ("k", k, h), ("v", k, h), ("o", h, h), ("gate", ffn, h), ("up", ffn, h),
              ("down", h, ffn))
    if len(image) != sum(rows * (width + 4) for _, rows, width in shapes):
        raise ValueError("bad weight image length")
    result, offset = {}, 0
    for name, rows, width in shapes:
        size = rows * (width + 4)
        (directory / (name + ".w8pc")).write_bytes(image[offset:offset + size])
        result[name + "_weight"] = (name + ".w8pc", rows, width)
        offset += size
    return result


def summarize_traces(traces, output):
    """Aggregate saturation per tensor over the executed steps."""
    totals = {}
    for scenario, trace in traces:
        for line in trace.read_text().splitlines()[1:]:
            position, tensor, _, _, low, high, count = line.split("\t")
            entry = totals.setdefault((scenario, tensor), [0, 0, 0, None])
            entry[0] += int(low)
            entry[1] += int(high)
            entry[2] += int(count)
            if (int(low) or int(high)) and entry[3] is None:
                entry[3] = int(position)
    rows = ["scenario\ttensor\tlow\thigh\tcount\tfirst_saturated_position"]
    for (scenario, tensor), (low, high, count, first) in sorted(totals.items()):
        rows.append("{}\t{}\t{}\t{}\t{}\t{}".format(scenario, tensor, low, high, count,
                                                    "none" if first is None else first))
    (output / "summary.tsv").write_text("\n".join(rows) + "\n")


def prefix_plan(prefix_row0):
    """Calls that build the long prefix: (output name, scenario, graph, first, steps).

    Position 0 uses the C4096 L0 graph, as the short scene does: the stateful encodings clip it heavily.
    "stateful" is kept only to reproduce that comparison."""
    if prefix_row0 == "stateful":
        return [("long_prefix", "long_stateful", "stateful", 0, PREFIX_ROWS)]
    if prefix_row0 != "l0":
        raise ValueError("unknown prefix row 0 graph")
    return [("long_row0", "long_l0_control", "l0", 0, 1),
            ("long_prefix", "long_stateful", "stateful", 1, PREFIX_ROWS - 1)]


def evidence_model(evidence, directory):
    """Weights and constants from the archive, in the form the candidate path produces."""
    weights = {}
    for name in ("q", "k", "v", "o", "gate", "up", "down"):
        image, (rows, width) = evidence.weight_image(name)
        (directory / (name + ".w8pc")).write_bytes(image)
        weights[name + "_weight"] = (name + ".w8pc", rows, width)
    constants = {name: evidence.values("constants", name) for name in
                 ("rms1_gamma", "rms2_gamma", "q_bias", "k_bias", "v_bias", "rope_sign", "attention_scale",
                  "o_in_zero", "rms1_bias_reshape", "rms2_bias_reshape")}
    return weights, constants


def bias_encodings(candidates, evidence=None):
    """Encodings of the bias constants: BiasAdd works on their codes, not only on their values."""
    names = ("q_bias", "k_bias", "v_bias")
    if evidence is not None:
        return {name: evidence.entry("constants", name)["encoding"] for name in names}
    described = json.loads((candidates / "constants.json").read_text())
    return {name: described[name] for name in names}


def evidence_rope(evidence, scene, table):
    """Replace the table rows of the scene with the cos/sin inputs the device was fed."""
    first, rows = (0, 512) if scene == "short" else (PREFIX_ROWS, 128)
    half = DIMENSIONS["head_dim"] // 2
    values = array.array("f", table)
    tensors = {name: evidence.entry(scene, name)["encoding"] for name in ("cos", "sin")}
    codes = {name: evidence.codes(scene, name) for name in tensors}
    for row in range(rows):
        for column, name in enumerate(("cos", "sin")):
            start = row * 2 * half
            low, high = codes[name][start:start + half], codes[name][start + half:start + 2 * half]
            if low != high:
                raise ValueError("{} halves differ at row {}".format(name, row))
            e = tensors[name]
            offset = (first + row) * 2 * half + column * half
            values[offset:offset + half] = array.array("f", [e["scale"] * (c + e["offset"]) for c in low])
    return values.tobytes()


def run(inputs, candidates, output, policy, scene, prefix_row0="l0", evidence=None, qnn_prefix=False):
    if policy not in POLICIES:
        raise ValueError("unknown rounding policy")
    output = output.resolve()
    if not is_within(output, ROOT / "build"):
        raise ValueError("output directory must be inside build/")
    manifest = manifest_inputs(ROOT / "artifacts" / "manifest.sha256")
    for name in INPUTS:
        if digest(inputs / name) != manifest[name]:
            raise ValueError("input differs from the manifest: " + name)
    contract = json.loads(CONTRACT.read_text())
    output.mkdir()
    work = output / "work"
    work.mkdir()
    if qnn_prefix and (evidence is None or scene != "long"):
        raise ValueError("the QNN prefix needs the evidence archive and the long scene")
    if evidence is None:
        weights = split_weights((candidates / "weights_candidate.bin").read_bytes(), work)
        constants = candidate_constants(candidates)
    else:
        weights, constants = evidence_model(evidence, work)
    biases = bias_encodings(candidates, evidence)
    constants_image = (inputs / "constants.bin").read_bytes()
    rope = constants_image[-ROPE_BYTES:]
    epsilon = 1e-6
    if evidence is not None:
        rope = evidence_rope(evidence, scene, rope)
        epsilon = evidence.epsilon()
    (work / "rope.f32").write_bytes(rope)
    binary = work / "qnn_fixed_ref"
    compile_reference(binary)

    capacity = "c512" if scene == "short" else "c4096"
    kv8 = contract["converted_kv"][capacity]

    def spec(scenario, graph):
        return write_spec(work, scenario, DIMENSIONS, contract["graphs"][graph],
                          dict(contract["activation_encodings"][scenario]["tensors"], **biases), kv8, weights,
                          constants,
                          epsilon)

    def call(scenario, graph, first, steps, out, kv=None, prefix=False):
        command = [str(binary), "--policy", policy, "--spec", str(spec(scenario, graph)),
                   "--hidden", str(inputs / "hidden_{}.f32".format(scene)), "--rope", str(work / "rope.f32"),
                   "--first", str(first), "--steps", str(steps), "--out", str(out)]
        command += ["--kv-in", str(kv)] if kv else []
        command += ["--prefix"] if prefix else []
        subprocess.run(command, check=True)
        return out

    identity = [("scene", scene), ("policy", policy), ("block_status", "NOT_READY")]
    replaced = ("derived_candidate_constants", "documented_candidate_weights") if evidence else ()
    identity += [("assumption", name) for name in ASSUMPTIONS if name not in replaced]
    identity += [("model_source", "qnn_evidence " + evidence.sha256 if evidence else "candidates")]
    identity += [("contract_sha256", digest(CONTRACT))]
    identity += [("source_sha256 " + name, digest(ROOT / name)) for name in SOURCES + (
        "tools/fixed/run_qnn_reference.py", "tools/fixed/qnn_candidates.py")]
    if evidence is None:
        identity += [("candidate_sha256 " + p.name, digest(p))
                     for p in sorted(candidates.iterdir()) if p.is_file()]
    identity += [("input_sha256 " + name, manifest[name]) for name in INPUTS]

    traces = []
    if scene == "short":
        head = call("short_l0", "l0", 0, 1, output / "short_l0")
        main = call("short_stateful", "stateful", 1, 511, output / "short_stateful", kv=head)
        traces = [("short_l0", head / "trace.tsv"), ("short_stateful", main / "trace.tsv")]
        parts = [head, main]
    else:
        # The prefix rows are produced by this reference, not captured from QNN.
        prefix = None
        if qnn_prefix:
            prefix = output / "long_prefix"
            prefix.mkdir()
            for side in ("k", "v"):
                (prefix / (side + ".u16")).write_bytes(evidence.prefix_rows(side, PREFIX_ROWS).tobytes())
        else:
            for name, scenario, graph, first, steps in prefix_plan(prefix_row0):
                prefix = call(scenario, graph, first, steps, output / name, kv=prefix, prefix=True)
                traces.append((name, prefix / "trace.tsv"))
        main = call("long_stateful", "stateful", PREFIX_ROWS, 128, output / "long_stateful", kv=prefix)
        traces.append(("long_stateful", main / "trace.tsv"))
        if not qnn_prefix:
            identity.append(("prefix_row0_graph", prefix_row0))
        parts = [main]
        identity.append(("prefix_origin", "qnn_evidence" if qnn_prefix else "generated_by_this_reference"))
        identity.append(("prefix_rows", str(PREFIX_ROWS)))
        tensors = contract["activation_encodings"]["long_stateful"]["tensors"]
        for side in ("k", "v"):
            e = tensors[side + "_out"]
            identity.append(("prefix_encoding {}_out".format(side),
                             "UFIXED_POINT_16 scale={!r} offset={}".format(e["scale"], e["offset"])))
            identity.append(("prefix_sha256 {}.u16".format(side), digest(prefix / (side + ".u16"))))
    for name in ("hidden_out.u16", "hidden_out.f32"):
        (output / name).write_bytes(b"".join((part / name).read_bytes() for part in parts))
    for name in ("k.u16", "v.u16"):
        (output / name).write_bytes((main / name).read_bytes())
    identity += [("output_sha256 " + name, digest(output / name))
                 for name in ("hidden_out.u16", "hidden_out.f32", "k.u16", "v.u16")]
    summarize_traces(traces, output)
    (output / "identity.tsv").write_text("".join("{}\t{}\n".format(k, v) for k, v in identity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "candidates", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--scene", required=True, choices=("short", "long", "prefill"))
    parser.add_argument("--prefix-row0", default="l0", choices=("l0", "stateful"),
                        help="long only; stateful is a diagnostic that reproduces the clipped row 0")
    parser.add_argument("--evidence", type=Path, help="take weights and constants from this registered archive")
    parser.add_argument("--qnn-prefix", action="store_true", help="long only: use the archived initial KV")
    args = parser.parse_args()
    if args.scene == "prefill":
        parser.exit(UNRESOLVED_EXIT, "ENCODING_UNRESOLVED: no T512 encoding table is committed\n")
    try:
        if args.evidence:
            import qnn_evidence_data
            with qnn_evidence_data.opened(args.evidence) as evidence:
                run(args.inputs, args.candidates, args.output, args.policy, args.scene, args.prefix_row0,
                    evidence, args.qnn_prefix)
        else:
            run(args.inputs, args.candidates, args.output, args.policy, args.scene, args.prefix_row0,
                None, args.qnn_prefix)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
