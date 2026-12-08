#!/usr/bin/env python3
"""Maintainer tool: normalize the QNN encodings committed in the sibling repository into one JSON.

Every byte is read with `git show COMMIT:PATH`, never from the sibling worktree. Routine tests use
only the checked-in JSON."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

SOURCE_COMMIT = "52aae82b78f806693c5601d2700bf591087a5c32"
STEP_A = "docs/validation/2026-12-04-qnn-phase0-3c-step-a/"
DIAGNOSIS = "docs/validation/2026-12-04-qnn-phase0-3-diagnosis/"
CONSTANTS_TSV = DIAGNOSIS + "position0-constants.tsv"
QREF = "tests/qnn_phase0/stateful_qref.py"
REPORT = "docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/report.md"
PINNED = {
    "docs/plan/2026-12-04-qnn-aligned-replan.md":
        "0f1855ac796e2d40da4eb0f1074ce368228e84af1e1f968f387f1bf663cebc60",
    "docs/plan/decisions/2026-12-04-qnn-aligned-replan-direction.md":
        "3444791799e0b6de9fe209cfdabc8713a55ea18689baa811f36dc4db227d7d28",
    "docs/plan/decisions/2026-12-04-qnn-baseline-weight-encoding.md":
        "43b0db92cd20f2e8db38d13b977af58c9d4b5cdda65d6ba249eda9caccba7c03",
    REPORT: "8ae7c1b7153cf88ad06585a405044e40d498d95ed609fe171f48afbd1c10c492",
}
# Contract scenario -> (QNN capacity, graph, status).
SCENARIOS = {
    "short_l0": ("c512", "l0", "PARSED"),
    "short_stateful": ("c512", "stateful", "PARSED"),
    "long_stateful": ("c4096", "stateful", "PARSED"),
    "long_l0_control": ("c4096", "l0", "CONTROL_ONLY"),
}


def activation_path(capacity: str, graph: str) -> str:
    return "{}{}_encodings_{}.tsv".format(STEP_A, capacity, graph)


ALLOWLIST = tuple(sorted(
    list(PINNED) + [activation_path(c, g) for c, g, _ in SCENARIOS.values()] +
    [STEP_A + c + suffix for c in ("c512", "c4096") for suffix in ("_converted8.tsv", "_classes.tsv")] +
    [DIAGNOSIS + "position0.md", CONSTANTS_TSV, QREF]))

DTYPE_CODES = {"SFIXED_POINT_8": "0x308", "UFIXED_POINT_8": "0x408", "UFIXED_POINT_16": "0x416",
               "SFIXED_POINT_32": "0x332", "INDEX": "0x32"}
# Constant name -> (dtype, shape, consumer node type), as listed by the committed quantized reference.
CONSTANTS = {
    "q_weight": ("SFIXED_POINT_8", [896, 896], "FullyConnected"),
    "k_weight": ("SFIXED_POINT_8", [128, 896], "FullyConnected"),
    "v_weight": ("SFIXED_POINT_8", [128, 896], "FullyConnected"),
    "o_weight": ("SFIXED_POINT_8", [896, 896], "FullyConnected"),
    "gate_weight": ("SFIXED_POINT_8", [4864, 896], "FullyConnected"),
    "up_weight": ("SFIXED_POINT_8", [4864, 896], "FullyConnected"),
    "down_weight": ("SFIXED_POINT_8", [896, 4864], "FullyConnected"),
    "q_bias": ("UFIXED_POINT_16", [896], "Eltwise_Binary"),
    "k_bias": ("UFIXED_POINT_16", [128], "Eltwise_Binary"),
    "v_bias": ("UFIXED_POINT_16", [128], "Eltwise_Binary"),
    "rms1_gamma": ("UFIXED_POINT_8", [896], "RmsNorm"),
    "rms2_gamma": ("UFIXED_POINT_8", [896], "RmsNorm"),
    "rms1_bias_reshape": ("SFIXED_POINT_32", [896], "RmsNorm"),
    "rms2_bias_reshape": ("SFIXED_POINT_32", [896], "RmsNorm"),
    "rope_sign": ("UFIXED_POINT_16", [64], "Eltwise_Binary"),
    "attention_scale": ("UFIXED_POINT_16", [1, 1, 1], "Eltwise_Binary"),
    "o_in_zero": ("UFIXED_POINT_16", [1, 896], "Eltwise_Binary"),
    "gqa_repeat": ("INDEX", [14], "Gather"),
}


class ContractError(ValueError):
    pass


def require(condition, reason: str) -> None:
    if not condition:
        raise ContractError(reason)


def git_bytes(repo: Path, commit: str, path: str) -> bytes:
    try:
        shown = subprocess.run(["git", "-C", str(repo), "show", "{}:{}".format(commit, path)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:
        raise ContractError("cannot read {}: {}".format(path, error))
    require(shown.returncode == 0, "cannot read {} at {}".format(path, commit))
    return shown.stdout


def table(data: bytes, columns) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t")
    require(set(columns) <= set(reader.fieldnames or ()), "unexpected table header")
    rows = list(reader)
    require(rows, "empty table")
    for entry in rows:
        require(None not in entry and None not in entry.values(), "malformed table row")
    return rows


def encoding(entry: Dict[str, str], qmax: int) -> Dict[str, object]:
    try:
        scale = float(entry["scale"])
    except ValueError:
        raise ContractError("invalid scale: {}".format(entry["scale"]))
    require(math.isfinite(scale) and scale > 0, "invalid scale: {}".format(entry["scale"]))
    try:
        offset = int(entry["offset"])
    except ValueError:
        raise ContractError("invalid offset: {}".format(entry["offset"]))
    require(-qmax <= offset <= 0, "invalid offset: {}".format(offset))
    return {"scale": scale, "offset": offset}


def parse_activation_tsv(data: bytes) -> List[dict]:
    rows = {}
    for entry in table(data, ("tensor", "class", "root", "scale", "offset")):
        name = entry["tensor"]
        require(name not in rows, "duplicate tensor: {}".format(name))
        rows[name] = dict(encoding(entry, 65535), tensor=name, root=entry["root"], **{"class": entry["class"]})
    for name, found in rows.items():
        seen, current = {name}, found
        while current["root"] != current["tensor"]:
            require(current["root"] in rows, "missing root: {}".format(current["root"]))
            require(current["root"] not in seen, "inheritance cycle at {}".format(name))
            seen.add(current["root"])
            current = rows[current["root"]]
        require((found["scale"], found["offset"]) == (current["scale"], current["offset"]),
                "{} differs from its root".format(name))
    return list(rows.values())


def parse_converted8_tsv(data: bytes) -> List[dict]:
    rows = []
    for entry in table(data, ("graph", "tensor", "dtype", "scale", "offset")):
        require(entry["dtype"] == DTYPE_CODES["UFIXED_POINT_8"], "unexpected converted dtype")
        rows.append(dict(encoding(entry, 255), graph=entry["graph"], tensor=entry["tensor"]))
    return rows


def converted_kv(data: bytes) -> dict:
    result = {}
    for entry in parse_converted8_tsv(data):
        side = entry["tensor"].split("_")[0]
        require(entry["tensor"] == side + "_expand_converted_UFIXED_POINT_8" and side in ("k", "v"),
                "unexpected converted tensor: {}".format(entry["tensor"]))
        found = {"dtype": "UFIXED_POINT_8", "scale": entry["scale"], "offset": entry["offset"]}
        require(result.setdefault(side, found) == found, "converted encodings differ between graphs")
    require(set(result) == {"k", "v"}, "missing converted K/V encoding")
    return result


def check_classes(data: bytes, capacity: str, parsed: Dict[str, List[dict]]) -> None:
    """The classes table must agree with the activation tables it summarizes."""
    graphs = {"stateful": parsed[capacity + "_stateful"], "L0": parsed[capacity + "_l0"]}
    by_name = {graph: {r["tensor"]: r for r in rows} for graph, rows in graphs.items()}
    for entry in table(data, ("graph", "tensor", "class", "root", "scale", "offset")):
        if entry["graph"] not in by_name:
            continue
        found = by_name[entry["graph"]].get(entry["tensor"])
        require(found and (found["class"], found["root"], found["scale"], found["offset"]) ==
                (entry["class"], entry["root"], float(entry["scale"]), int(entry["offset"])),
                "{} classes differ at {}/{}".format(capacity, entry["graph"], entry["tensor"]))


def missing(identifier: str, required_for: str, reason: str) -> dict:
    return {"id": identifier, "kind": "QNN_RAW_EVIDENCE", "status": "EVIDENCE_MISSING",
            "required_for": required_for, "reason": reason}


def missing_evidence(boundaries: dict) -> List[dict]:
    result = []
    for name, (dtype, _, _) in CONSTANTS.items():
        if name.endswith("_weight"):
            prefix = "weights." + name[:-len("_weight")]
            result.append(missing(prefix + ".codes", "weight_rounding_qualification",
                                  "raw QNN weight bytes are not committed"))
            result.append(missing(prefix + ".per_row_scales", "weight_rounding_qualification",
                                  "per-row scales are not committed"))
            continue
        if dtype != "INDEX":
            result.append(missing("constants." + name + ".encoding", "constant_encoding_qualification",
                                  "full scale and offset are unavailable"))
        result.append(missing("constants." + name + ".codes", "constant_encoding_qualification",
                              "raw constant codes are not committed"))
    for scenario, (_, _, status) in SCENARIOS.items():
        if status != "PARSED":
            continue
        for steps in boundaries[scenario].values():
            result += [missing("boundaries.{}.{}".format(scenario, s["name"]), "first_divergence",
                               "raw boundary tensor is unavailable") for s in steps]
        result += [missing("final.{}.{}".format(scenario, name), "first_divergence",
                           "raw final output is unavailable") for name in ("hidden_out", "k_out", "v_out")]
    result.append(missing("rounding.activation", "activation_rounding_qualification",
                          "rounding mode, precision and evaluation order are not evidenced"))
    result.append(missing("rounding.weight", "weight_rounding_qualification",
                          "the documented formula cannot be rechecked without raw weight bytes"))
    result.append(missing("t512.encodings", "prefill_support", "no T512 encoding table is committed"))
    result.append(missing("t512.tensors", "prefill_support", "no T512 raw tensors are committed"))
    return result


def build_contract(repo: Path, commit: str, pinned: Optional[Dict[str, str]] = None) -> dict:
    files = {path: git_bytes(repo, commit, path) for path in ALLOWLIST}
    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}
    for path, expected in (PINNED if pinned is None else pinned).items():
        require(hashes.get(path) == expected, "source hash differs: {}".format(path))
    parsed = {c + "_" + g: parse_activation_tsv(files[activation_path(c, g)])
              for c, g, _ in SCENARIOS.values()}
    kv = {}
    for capacity in ("c512", "c4096"):
        check_classes(files[STEP_A + capacity + "_classes.tsv"], capacity, parsed)
        kv[capacity] = converted_kv(files[STEP_A + capacity + "_converted8.tsv"])

    for entry in table(files[CONSTANTS_TSV], ("constant", "dtype")):
        name = entry["constant"]
        require(name in CONSTANTS and DTYPE_CODES[CONSTANTS[name][0]] == entry["dtype"],
                "constant dtype differs: {}".format(name))
    qref = files[QREF].decode("utf-8")
    for name in CONSTANTS:
        require("'{}'".format(name) in qref, "constant is not in the quantized reference: {}".format(name))
    report = files[REPORT].decode("utf-8")
    for text in ("679.945", "923.138", "NUMERIC_REJECTED"):
        require(text in report, "formal report does not state {}".format(text))

    activations, boundaries = {}, {}
    for scenario, (capacity, graph, _) in SCENARIOS.items():
        tensors = {r["tensor"]: {"dtype": "UFIXED_POINT_16", "class": r["class"], "root": r["root"],
                                 "scale": r["scale"], "offset": r["offset"]}
                   for r in parsed[capacity + "_" + graph]}
        activations[scenario] = {"tensor_count": len(tensors), "tensors": tensors}
        boundaries[scenario] = {}
        for p in ("q", "k", "v"):
            steps = [{"name": p + "_matmul_split", "operation": "MatMul"},
                     {"name": p, "operation": "BiasAdd", "bias": p + "_bias"}]
            for step in steps:
                require(step["name"] in tensors, "{}: missing boundary {}".format(scenario, step["name"]))
                step["encoding_ref"] = scenario + "." + step["name"]
            boundaries[scenario][p] = steps

    scenarios = {name: {"encoding_source": c + "_" + g, "status": status}
                 for name, (c, g, status) in SCENARIOS.items()}
    scenarios["prefill"] = {"status": "ENCODING_UNRESOLVED"}
    constants = {name: {"dtype": dtype, "shape": shape, "consumer": consumer,
                        "dtype_status": "SOURCE_COMMITTED",
                        "encoding_status": "NOT_APPLICABLE" if dtype == "INDEX" else "EVIDENCE_MISSING",
                        "code_status": "EVIDENCE_MISSING"}
                 for name, (dtype, shape, consumer) in CONSTANTS.items()}
    return {
        "version": 1,
        "route": "qnn_aligned_fixed_a16_v1",
        "source": {"commit": commit, "files": hashes},
        "scenarios": scenarios,
        "activation_encodings": activations,
        "converted_kv": kv,
        "boundaries": boundaries,
        "constants": constants,
        "rounding": {"activation": "ROUNDING_UNRESOLVED", "weight": "DOCUMENTED_CANDIDATE"},
        "missing_evidence": missing_evidence(boundaries),
        "legacy_performance": {"profile": "legacy_burst_no_polling", "short_ms": 679.945,
                               "short_status": "NUMERIC_REJECTED", "long_ms": 923.138},
    }


def write_contract(path: Path, contract: dict) -> None:
    """Replace the destination only with a complete file."""
    temporary = path.with_name(path.name + ".tmp")
    handle = temporary.open("x", encoding="utf-8")
    try:
        with handle:
            json.dump(contract, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        require(args.commit == SOURCE_COMMIT, "only the frozen commit {} is allowed".format(SOURCE_COMMIT))
        write_contract(args.output, build_contract(args.source_repo, args.commit))
    except (OSError, ValueError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
