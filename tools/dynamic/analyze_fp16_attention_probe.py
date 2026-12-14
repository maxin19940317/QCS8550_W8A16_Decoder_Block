#!/usr/bin/env python3
"""Parse an FP16 attention HMX probe report and recompute its T512 lower bound."""

import argparse
import json
import math
from pathlib import Path


REQUIRED_CASES = {
    "qk_random", "qk_cancel", "av_random", "av_peaked", "av_long_random", "av_long_peaked",
}
REQUIRED_METRICS = {
    "inner_tiles", "nonfinite", "input_max_abs", "input_rel_l2", "acc_max_abs", "acc_rel_l2",
    "pack", "layout", "matmul", "readback", "complete", "unpack", "total",
}
MATMUL_BUDGET_US = 11000.0


def _fields(line):
    result = {}
    for token in line.split()[1:]:
        if "=" not in token:
            continue
        name, value = token.split("=", 1)
        result[name] = value
    return result


def _finite_float(case, name, value):
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{case}: invalid metric {name}") from error
    if not math.isfinite(number):
        raise ValueError(f"{case}: metric {name} must be finite")
    return number


def analyze(path):
    header = None
    summary = None
    cases = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if line.startswith("FP16_ATTN_PROBE fp16_rate="):
            header = _fields(line)
        elif line.startswith("CASE "):
            parts = line.split(maxsplit=2)
            if len(parts) != 3:
                raise ValueError("malformed CASE line")
            name = parts[1]
            values = _fields("CASE " + parts[2])
            missing = REQUIRED_METRICS - values.keys()
            if missing:
                raise ValueError(f"{name}: missing metric {sorted(missing)[0]}")
            cases[name] = {key: _finite_float(name, key, values[key]) for key in REQUIRED_METRICS}
        elif line.startswith("FP16_ATTN_PROBE cases="):
            summary = _fields(line)

    if header is None:
        raise ValueError("missing probe header")
    if set(cases) != REQUIRED_CASES:
        raise ValueError(f"required cases are {sorted(REQUIRED_CASES)}")
    if summary is None or any(summary.get(key) != "0" for key in ("failed", "setup", "unlock")):
        raise ValueError("probe summary is not successful")
    if int(summary.get("cases", -1)) != len(cases):
        raise ValueError("probe summary case count mismatch")

    qk_tiles = int(header["qk_tiles"])
    av_tiles = int(header["av_tiles"])
    av_groups = int(header["av_groups"])
    if any(case["complete"] <= 0.0 for case in cases.values()):
        raise ValueError("completion time must be positive; probe is not synchronized")
    qk_compute = max(cases[name]["complete"] for name in ("qk_random", "qk_cancel"))
    for name in ("av_random", "av_peaked"):
        if cases[name]["inner_tiles"] != 1:
            raise ValueError(f"{name}: expected one inner tile")
    for name in ("qk_random", "qk_cancel"):
        if cases[name]["inner_tiles"] != 2:
            raise ValueError(f"{name}: expected two inner tiles")
    for name in ("av_long_random", "av_long_peaked"):
        if cases[name]["inner_tiles"] != 16:
            raise ValueError(f"{name}: expected sixteen inner tiles")
    av_base = max(cases[name]["complete"] for name in ("av_random", "av_peaked"))
    increments = []
    for short, long in (("av_random", "av_long_random"), ("av_peaked", "av_long_peaked")):
        increment = (cases[long]["complete"] - cases[short]["complete"]) / 15.0
        if increment < 0.0:
            raise ValueError(f"{long}: completion time is inconsistent")
        increments.append(increment)
    av_increment = max(increments)
    projected = qk_tiles * qk_compute + av_groups * av_base + (av_tiles - av_groups) * av_increment
    nonfinite = int(sum(case["nonfinite"] for case in cases.values()))
    return {
        "fp16_rate": int(header["fp16_rate"]),
        "qk_tiles": qk_tiles,
        "av_tiles": av_tiles,
        "av_groups": av_groups,
        "projected_compute_us": projected,
        "nonfinite": nonfinite,
        "eligible_for_block_ab": nonfinite == 0 and projected <= MATMUL_BUDGET_US,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = analyze(args.report)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"projected_compute_us={result['projected_compute_us']:.3f}")
        print(f"eligible_for_block_ab={int(result['eligible_for_block_ab'])}")


if __name__ == "__main__":
    main()
