#!/usr/bin/env python3
"""Apply the frozen fixed-route numeric gate to a registered QNN short archive."""
import argparse
import array
import json
from pathlib import Path
import sys

from check_qnn_short_candidate import CONTRACT, ROOT
from qnn_evidence_data import opened
from run_device import digest
from summarize import FIXED_WIDTHS, judge_fixed_numeric


def check(archive, reference):
    collection = json.loads(CONTRACT.read_text())
    candidate = collection["short_candidate"]["reference_candidate"]
    numeric_path = ROOT / collection["numeric_contract"].split("#", 1)[0]
    if digest(numeric_path) != candidate["numeric_gate_sha256"]:
        raise ValueError("numeric gate differs from the reference candidate's gate")
    if digest(reference / "identity.tsv") != candidate["identity_sha256"]:
        raise ValueError("reference identity differs from the candidate")
    gate = json.loads(numeric_path.read_text())["numeric"]["tensors"]
    short = collection["scenes"]["short"]
    encodings = json.loads((ROOT / "contracts/fixed/qnn_aligned_numeric.json").read_text())["activation_encodings"]
    results = {}
    with opened(archive) as evidence:
        for tensor, width in FIXED_WIDTHS.items():
            name = tensor if tensor == "hidden_out" else tensor[0]
            path = reference / (name + ".u16")
            if digest(path) != candidate["outputs_sha256"][path.name]:
                raise ValueError("reference output differs from the candidate: " + path.name)
            expected = array.array("H", path.read_bytes())
            rows = [encodings["short_l0" if position == 0 else "short_stateful"]["tensors"][tensor]
                    for position in range(short["initial_length"], short["final_length"])]
            passed, worst, median, absolute, rejected = judge_fixed_numeric(
                evidence.codes("short", tensor), expected, rows, width, gate[tensor])
            results[tensor] = {"pass": passed, "max_relative_l2": worst, "median_relative_l2": median,
                               "max_abs": absolute, "exceeding_rows": rejected}
    return {"scope": "archived_short_numeric_only", "pass": all(r["pass"] for r in results.values()),
            "tensors": results, "reference_identity_sha256": candidate["identity_sha256"],
            "numeric_gate_sha256": candidate["numeric_gate_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        result = check(args.archive, args.reference)
    except (OSError, ValueError, KeyError) as error:
        print("QNN short numeric check: {}".format(error), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
