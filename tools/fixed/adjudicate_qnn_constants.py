#!/usr/bin/env python3
"""Compare the archived QNN weights, constants, encodings and RoPE inputs with this repository."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
from pathlib import Path

import qnn_evidence_data
from qnn_candidates import half_away
from run_qnn_reference import CONTRACT, POLICIES, ROPE_BYTES

PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")
ENCODED = ("rms1_gamma", "rms2_gamma", "q_bias", "k_bias", "v_bias")
GRAPH_SCENARIOS = {"c512_stateful": "short_stateful", "c512_l0": "short_l0",
                   "c4096_stateful": "long_stateful", "c4096_l0": "long_l0_control"}
# Where each FP32 constant sits in constants.bin: name -> (first element, count).
FP32_CONSTANTS = {"rms1_gamma": (0, 896), "rms2_gamma": (896, 896), "q_bias": (1792, 896),
                  "k_bias": (2688, 128), "v_bias": (2816, 128)}


def quantize(value, scale, offset, qmax, policy):
    if policy == "fp64_combined_half_even":
        code = round(value / scale - offset)
    elif policy == "fp64_split_half_away":
        code = half_away(value / scale) - offset
    elif policy == "fp32_combined_half_away":
        narrow = array.array("f", [value, scale, offset])
        ratio = array.array("f", [narrow[0] / narrow[1]])[0]
        code = half_away(array.array("f", [ratio - narrow[2]])[0])
    else:
        code = half_away(value / scale - offset)
    return max(0, min(qmax, int(code)))


def weights_table(evidence, candidate_image):
    rows, offset = ["projection\tcodes\tcode_diff\tscales\tscale_diff"], 0
    for name in PROJECTIONS:
        image, (n, k) = evidence.weight_image(name)
        candidate = candidate_image[offset:offset + len(image)]
        offset += len(image)
        code_diff = sum(a != b for a, b in zip(image[:n * k], candidate[:n * k]))
        scale_diff = sum(image[i:i + 4] != candidate[i:i + 4] for i in range(n * k, n * k + 4 * n, 4))
        rows.append("{}\t{}\t{}\t{}\t{}".format(name, n * k, code_diff, n, scale_diff))
    if offset != len(candidate_image):
        raise ValueError("candidate weight image length differs")
    return rows


def constants_tables(evidence, candidates, constants_image):
    described = json.loads((candidates / "constants.json").read_text())
    fp32 = array.array("f", constants_image[:4 * 2944])
    table = ["constant\tqnn_scale\tqnn_offset\tcandidate_scale\tcandidate_offset\tcodes\tcode_diff"]
    requantized = ["constant\tpolicy\tcodes\tdiff_from_qnn"]
    for name in ENCODED:
        entry = evidence.entry("constants", name)
        e, codes = entry["encoding"], evidence.codes("constants", name)
        mine = array.array("B" if described[name]["qmax"] == 255 else "H",
                           (candidates / described[name]["codes_file"]).read_bytes())
        table.append("{}\t{!r}\t{}\t{!r}\t{}\t{}\t{}".format(
            name, e["scale"], e["offset"], described[name]["scale"], described[name]["offset"], len(codes),
            sum(a != b for a, b in zip(codes, mine))))
        first, count = FP32_CONSTANTS[name]
        for policy in POLICIES:
            found = [quantize(v, e["scale"], e["offset"], described[name]["qmax"], policy)
                     for v in fp32[first:first + count]]
            requantized.append("{}\t{}\t{}\t{}".format(name, policy, count,
                                                       sum(a != b for a, b in zip(found, codes))))
    exact = ["constant\tdtype\tscale\toffset\tminimum\tmaximum"]
    for name in ("rope_sign", "attention_scale", "o_in_zero", "rms1_bias_reshape", "rms2_bias_reshape"):
        entry = evidence.entry("constants", name)
        values = evidence.values("constants", name)
        exact.append("{}\t{}\t{!r}\t{}\t{!r}\t{!r}".format(
            name, entry["dtype"], entry["encoding"]["scale"], entry["encoding"]["offset"], min(values), max(values)))
    return table, requantized, exact


def encodings_table(evidence, contract):
    """Every contract activation encoding against the archived graph description."""
    rows = ["graph\ttensors\tmismatched\tconverted_mismatched\tepsilon"]
    nets = {g["id"]: g["net"] for g in evidence.metadata["graphs"]}
    for graph, scenario in GRAPH_SCENARIOS.items():
        net = json.loads((evidence.root / nets[graph]).read_text())
        net = net.get("graph", net)

        def encoding(name):
            e = net["tensors"][name]["quant_params"]["scale_offset"]
            return e["scale"], e["offset"]

        wanted = contract["activation_encodings"][scenario]["tensors"]
        wrong = [n for n, e in wanted.items() if n not in net["tensors"] or
                 abs(encoding(n)[0] - e["scale"]) > 1e-6 * e["scale"] or encoding(n)[1] != e["offset"]]
        capacity = graph.split("_")[0]
        converted = 0
        for side, e in contract["converted_kv"][capacity].items():
            found = encoding(side + "_expand_converted_UFIXED_POINT_8")
            converted += abs(found[0] - e["scale"]) > 1e-6 * e["scale"] or found[1] != e["offset"]
        epsilons = sorted({next(iter(n["scalar_params"]["epsilon"].values()))
                           for n in net["nodes"].values() if n["type"] == "RmsNorm"})
        rows.append("{}\t{}\t{}\t{}\t{}".format(graph, len(wanted), ",".join(wrong) or "0", converted,
                                               ",".join(map(repr, epsilons))))
    return rows


def rope_table(evidence, contract, rope):
    rows = ["scene\tpolicy\ttensor\tcodes\tdiff_from_qnn"]
    for scene, first, count in (("short", 0, 512), ("long", 3968, 128)):
        e = contract["activation_encodings"][scene + "_stateful"]["tensors"]
        for name, half in (("cos", 0), ("sin", 32)):
            codes = evidence.codes(scene, name)
            for policy in POLICIES:
                found = [quantize(rope[(first + p) * 64 + half + i % 32], e[name]["scale"], e[name]["offset"],
                                  65535, policy) for p in range(count) for i in range(64)]
                rows.append("{}\t{}\t{}\t{}\t{}".format(scene, policy, name, len(codes),
                                                       sum(a != b for a, b in zip(found, codes))))
    return rows


def run(evidence, candidates, constants_image, output):
    contract = json.loads(CONTRACT.read_text())
    rope = array.array("f", constants_image[-ROPE_BYTES:])
    table, requantized, exact = constants_tables(evidence, candidates, constants_image)
    tables = {"weights": weights_table(evidence, (candidates / "weights_candidate.bin").read_bytes()),
              "constants": table, "constants_requantized": requantized, "constants_exact": exact,
              "encodings": encodings_table(evidence, contract), "rope_inputs": rope_table(evidence, contract, rope)}
    output.mkdir()
    for name, rows in tables.items():
        (output / (name + ".tsv")).write_text("\n".join(rows) + "\n")
    (output / "identity.tsv").write_text("archive_sha256\t{}\n".format(evidence.sha256))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "candidates", "constants_bin", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        with qnn_evidence_data.opened(args.archive) as evidence:
            run(evidence, args.candidates, args.constants_bin.read_bytes(), args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
