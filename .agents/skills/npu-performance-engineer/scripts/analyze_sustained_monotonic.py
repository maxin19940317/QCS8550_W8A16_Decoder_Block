#!/usr/bin/env python3
"""Analyze unified CLOCK_MONOTONIC sustained RPC TSV + 1.000 Hz thermal TSV + meta JSON."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def q_nr(xs, q):
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def stats(xs):
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "min": round(min(xs), 4),
        "p50": round(statistics.median(xs), 4),
        "p95": round(q_nr(xs, 0.95), 4),
        "p99": round(q_nr(xs, 0.99), 4),
        "max": round(max(xs), 4),
    }


def analyze(rpc_tsv: Path, therm_tsv: Path, meta_json: Path, kind_filter=None) -> dict:
    meas_pts = []
    first_rpc_ns = None
    last_rpc_ns = None
    busy_ns = 0
    total_calls = 0
    with rpc_tsv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sn = int(r["start_ns"])
            en = int(r["end_ns"])
            if en < sn:
                raise ValueError(f"end_ns < start_ns in {rpc_tsv}")
            if first_rpc_ns is None:
                first_rpc_ns = sn
            last_rpc_ns = en
            busy_ns += (en - sn)
            total_calls += 1
            if int(r["cycle"]) == 0:
                continue
            if kind_filter and r["kind"] != kind_filter:
                continue
            meas_pts.append(((sn - first_rpc_ns) / 1e9, float(r["wall_ms"])))
    if first_rpc_ns is None or last_rpc_ns is None or last_rpc_ns <= first_rpc_ns:
        raise ValueError(f"invalid RPC span in {rpc_tsv}")

    rpc_span_s = (last_rpc_ns - first_rpc_ns) / 1e9
    duty_cycle_pct = round(busy_ns * 100.0 / (last_rpc_ns - first_rpc_ns), 3)

    wins = {}
    max_t = max((t for t, _ in meas_pts), default=0.0)
    win_end = max(120, int(math.ceil(max_t / 30.0)) * 30)
    for lo in range(0, win_end, 30):
        hi = lo + 30
        vals = [ms for t, ms in meas_pts if lo <= t < hi]
        if vals:
            wins[f"[{lo}s,{hi}s)"] = stats(vals)

    th_rows = []
    with therm_tsv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            th_rows.append({
                "mono_ns": int(r["mono_ns"]),
                "nsp_max_c": int(r["nsp_max_mc"]) / 1000.0,
                "read_errors": int(r["read_errors"]),
                "batt_valid": int(r.get("batt_valid", "0")),
                "batt_read_errors": int(r.get("batt_read_errors", "0")),
                "missed_deadlines": int(r["missed_deadlines"]),
                "batt_st": r.get("batt_st", "NA"),
            })
    if len(th_rows) < 2:
        raise ValueError(f"fewer than 2 thermal samples in {therm_tsv}")

    gaps_s = [(th_rows[i + 1]["mono_ns"] - th_rows[i]["mono_ns"]) / 1e9 for i in range(len(th_rows) - 1)]
    if any(g <= 0 for g in gaps_s):
        raise ValueError(f"non-monotonic thermal timestamps in {therm_tsv}")

    th_first_ns = th_rows[0]["mono_ns"]
    th_last_ns = th_rows[-1]["mono_ns"]
    th_span_s = (th_last_ns - th_first_ns) / 1e9
    effective_hz = (len(th_rows) - 1) / th_span_s
    overlap_ns = max(0, min(last_rpc_ns, th_last_ns) - max(first_rpc_ns, th_first_ns))
    overlap_s = overlap_ns / 1e9
    overlap_pct = round(overlap_s * 100.0 / rpc_span_s, 2)

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    if meta.get("clock_domain") != "CLOCK_MONOTONIC" or int(meta.get("nsp_zone_count", 0)) < 1:
        raise ValueError(f"invalid thermal meta in {meta_json}")

    return {
        "rpc": {
            "total_calls_incl_warmup": total_calls,
            "span_s": round(rpc_span_s, 4),
            "duty_cycle_pct": duty_cycle_pct,
            "measured_all_ms": stats([ms for _, ms in meas_pts]),
            "measured_windows_ms": wins,
        },
        "thermal": {
            "clock_domain": meta["clock_domain"],
            "nsp_zone_count": meta["nsp_zone_count"],
            "samples_total": len(th_rows),
            "same_clock_overlap_pct": overlap_pct,
            "effective_hz": round(effective_hz, 4),
            "median_dt_s": round(statistics.median(gaps_s), 6),
            "max_dt_s": round(max(gaps_s), 6),
            "total_read_errors": sum(r["read_errors"] for r in th_rows),
            "batt_valid_samples": sum(r["batt_valid"] for r in th_rows),
            "total_batt_read_errors": sum(r["batt_read_errors"] for r in th_rows),
            "total_missed_deadlines": th_rows[-1]["missed_deadlines"],
            "nsp_first_c": th_rows[0]["nsp_max_c"],
            "nsp_last_c": th_rows[-1]["nsp_max_c"],
            "nsp_max_c": max(r["nsp_max_c"] for r in th_rows),
            "batt_states": sorted(set(r["batt_st"] for r in th_rows)),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rpc_tsv", type=Path)
    ap.add_argument("thermal_tsv", type=Path)
    ap.add_argument("meta_json", type=Path)
    ap.add_argument("--kind", default=None, help="Optional RPC kind filter (e.g. T512)")
    args = ap.parse_args()
    print(json.dumps(analyze(args.rpc_tsv, args.thermal_tsv, args.meta_json, args.kind), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
