#!/usr/bin/env python3
"""Compare reference runs with the archived QNN device outputs. Report only: no gate, no policy choice."""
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

import qnn_evidence_data
from run_qnn_reference import CONTRACT, POLICIES

SCENES = {"short": (0, 512), "long": (3968, 4096)}
WIDTHS = {"hidden_out": 896, "k_out": 128, "v_out": 128}


def compare_rows(mine, theirs, encodings, width):
    """Per row: equal codes, largest code difference and relative L2 of the dequantized values."""
    if len(mine) != len(theirs) or len(mine) != len(encodings) * width:
        raise ValueError("output shapes differ")
    equal, largest, relative = 0, 0, []
    for row, e in enumerate(encodings):
        a, b = mine[row * width:(row + 1) * width], theirs[row * width:(row + 1) * width]
        difference = [abs(x - y) for x, y in zip(a, b)]
        equal += difference.count(0)
        largest = max(largest, max(difference))
        norm = math.sqrt(sum((e["scale"] * (y + e["offset"])) ** 2 for y in b))
        error = e["scale"] * math.sqrt(sum(d * d for d in difference))
        relative.append(error / norm if norm else error)
    return equal, largest, relative


def load(path):
    values = array.array("H")
    values.frombytes(path.read_bytes())
    return values


def compare(evidence, runs, label, contract):
    rows = []
    for scene, (first, end) in SCENES.items():
        for policy in POLICIES:
            run = runs / "{}-{}".format(scene, policy)
            for tensor, width in WIDTHS.items():
                if tensor == "hidden_out":
                    mine = load(run / "hidden_out.u16")
                else:
                    mine = load(run / (tensor[0] + ".u16"))[first * width:end * width]
                encodings = [contract[("short_l0" if scene == "short" and p == 0 else scene + "_stateful")]
                             ["tensors"][tensor] for p in range(first, end)]
                equal, largest, relative = compare_rows(mine, evidence.codes(scene, tensor), encodings, width)
                worst = max(range(len(relative)), key=relative.__getitem__)
                rows.append("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4e}\t{:.4e}\t{}".format(
                    label, scene, policy, tensor, equal, len(mine), largest, median(relative), relative[worst],
                    first + worst))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", help="LABEL=DIRECTORY with <scene>-<policy> runs")
    args = parser.parse_args()
    contract = json.loads(CONTRACT.read_text())["activation_encodings"]
    try:
        rows = ["inputs\tscene\tpolicy\ttensor\tequal_codes\tcodes\tmax_code_diff\tmedian_rel_l2\t"
                "max_rel_l2\tmax_position"]
        with qnn_evidence_data.opened(args.archive) as evidence:
            for item in args.runs:
                label, directory = item.split("=", 1)
                rows += compare(evidence, Path(directory), label, contract)
        with args.output.open("x") as out:
            out.write("\n".join(rows) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
