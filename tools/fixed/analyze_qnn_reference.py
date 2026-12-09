#!/usr/bin/env python3
"""Tables for the fixed-reference report. Report only: nothing here is a gate or picks a policy."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
import math
from pathlib import Path
from statistics import median

from run_device import digest
from run_qnn_reference import CONTRACT, POLICIES

HIDDEN, KV = 896, 128
SCENES = {"short": (0, 512), "long": (3968, 4096), "long-statefulrow0": (3968, 4096)}
LARGE = 0.05  # Only used to list positions; it is not a gate.


def load(path, kind):
    values = array.array(kind)
    values.frombytes(path.read_bytes())
    return values


def relative_l2(measured, expected):
    """One value per row; a zero-norm reference row gives the absolute L2."""
    if len(measured) != len(expected) or len(measured) % HIDDEN:
        raise ValueError("output shapes differ")
    result = []
    for start in range(0, len(measured), HIDDEN):
        m, e = measured[start:start + HIDDEN], expected[start:start + HIDDEN]
        error = math.sqrt(sum((a - b) ** 2 for a, b in zip(m, e)))
        norm = math.sqrt(sum(b * b for b in e))
        result.append(error / norm if norm else error)
    return result


def stats(values, first):
    worst = max(range(len(values)), key=values.__getitem__)
    return "{:.4e}\t{:.4e}\t{}".format(median(values), values[worst], first + worst)


def prefix_rows(run, reference, scene, policy, rows):
    """Relative L2 of the dequantized prefix KV against the FP32 rows of the dynamic reference."""
    tensors = json.loads(CONTRACT.read_text())["activation_encodings"]["long_stateful"]["tensors"]
    result = []
    for side in ("k", "v"):
        e = tensors[side + "_out"]
        codes = load(run / "long_prefix" / (side + ".u16"), "H")
        expected = load(reference / "long" / (side + ".f32"), "f")
        values = []
        for row in range(rows):
            part = range(row * KV, (row + 1) * KV)
            error = math.sqrt(sum((e["scale"] * (codes[i] + e["offset"]) - expected[i]) ** 2 for i in part))
            values.append(error / math.sqrt(sum(expected[i] ** 2 for i in part)))
        others = values[1:]
        result.append("{}\t{}\t{}\t{:.4e}\t{:.4e}\t{:.4e}".format(
            scene, policy, side, values[0], median(others), max(others)))
    return result


def analyze(runs, reference, output):
    output.mkdir()
    against = ["scene\tpolicy\trows\tmedian_rel_l2\tmax_rel_l2\tmax_position"]
    between = ["scene\tpolicy\tdiffering_codes\tcodes\tmax_code_diff\tmedian_rel_l2\tmax_rel_l2\tmax_position"]
    large = ["scene\tpolicy\tcount\tpositions"]
    prefix = ["scene\tpolicy\tk_sha256\tv_sha256"]
    prefix_error = ["scene\tpolicy\tside\trow0_rel_l2\tother_median_rel_l2\tother_max_rel_l2"]
    saturation = ["scene\tpolicy\tscenario\ttensor\tlow\thigh\tcount\tfirst_saturated_position"]
    for scene, (first, end) in SCENES.items():
        expected = load(reference / scene.split("-")[0] / "y.f32", "f")[first * HIDDEN:end * HIDDEN]
        base = runs / "{}-{}".format(scene, POLICIES[0])
        base_codes, base_real = load(base / "hidden_out.u16", "H"), load(base / "hidden_out.f32", "f")
        for policy in POLICIES:
            run = runs / "{}-{}".format(scene, policy)
            real = load(run / "hidden_out.f32", "f")
            values = relative_l2(real, expected)
            against.append("{}\t{}\t{}\t{}".format(scene, policy, end - first, stats(values, first)))
            above = [str(first + i) for i, value in enumerate(values) if value > LARGE]
            large.append("{}\t{}\t{}\t{}".format(scene, policy, len(above), ",".join(above) or "none"))
            if first:
                prefix.append("{}\t{}\t{}\t{}".format(
                    scene, policy, *(digest(run / "long_prefix" / (side + ".u16")) for side in ("k", "v"))))
            if first:
                prefix_error += prefix_rows(run, reference, scene, policy, first)
            if policy != POLICIES[0]:
                codes = load(run / "hidden_out.u16", "H")
                differences = [abs(a - b) for a, b in zip(codes, base_codes) if a != b]
                between.append("{}\t{}\t{}\t{}\t{}\t{}".format(
                    scene, policy, len(differences), len(codes), max(differences, default=0),
                    stats(relative_l2(real, base_real), first)))
            for line in (run / "summary.tsv").read_text().splitlines()[1:]:
                scenario, tensor, low, high, count, position = line.split("\t")
                if int(low) or int(high):
                    saturation.append("\t".join((scene, policy, scenario, tensor, low, high, count, position)))
    for name, rows in (("against_dynamic_reference", against), ("between_policies", between),
                       ("saturation", saturation), ("large_positions", large), ("prefix_hashes", prefix),
                       ("prefix_row_error", prefix_error)):
        (output / (name + ".tsv")).write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    analyze(args.runs, args.reference, args.output)


if __name__ == "__main__":
    main()
