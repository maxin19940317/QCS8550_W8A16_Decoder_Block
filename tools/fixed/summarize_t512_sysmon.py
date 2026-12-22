"""Summarize sampled SysMon AXI metrics inside fixed T512 host-call windows."""
import argparse
import csv
import json
import math
import re
from pathlib import Path


HZ = 19200000
NS = 1000000000
FIELDS = ("AXI_RD_BW", "AXI_WR_BW", "QDSP6 clk", "Measured BIMC")


def calibration(text):
    pairs = re.findall(r"\b(before_ns|after_ns|counter|frequency)=(\d+)\b", text)
    if len(pairs) != 4 or len(dict(pairs)) != 4:
        raise ValueError("invalid clock calibration")
    values = {key: int(value) for key, value in pairs}
    if values["frequency"] != HZ or values["after_ns"] < values["before_ns"]:
        raise ValueError("invalid clock frequency or bracket")
    if values["after_ns"] - values["before_ns"] > 100000:
        raise ValueError("clock calibration bracket is too wide")
    midpoint = (values["before_ns"] + values["after_ns"]) // 2
    return midpoint, values["counter"] - midpoint * HZ // NS


def prefix_field(names, prefix):
    matches = [name for name in names if name.strip().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous column: " + prefix)
    return matches[0]


def load_samples(path):
    samples = {}
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("empty SysMon CSV")
        columns = {name: prefix_field(reader.fieldnames, name) for name in FIELDS}
        period_col = prefix_field(reader.fieldnames, "Sampling period")
        stamp_col = prefix_field(reader.fieldnames, "Raw Timestamp")
        for row in reader:
            stamp = int(row[stamp_col].strip(), 16)
            period_ms = float(row[period_col])
            values = tuple(float(row[columns[name]]) for name in FIELDS)
            if not math.isfinite(period_ms) or period_ms <= 0 or any(
                    not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("invalid SysMon sample")
            sample = (round(period_ms * HZ / 1000), values)
            if not sample[0]:
                raise ValueError("SysMon sample period is shorter than one counter tick")
            if stamp in samples and samples[stamp] != sample:
                raise ValueError("conflicting samples at the same raw timestamp")
            samples[stamp] = sample
    if not samples:
        raise ValueError("no SysMon samples")
    return sorted(samples.items())


def summarize(samples, steps, before, after):
    start_clock, start_offset = before
    end_clock, end_offset = after
    if end_clock <= start_clock or abs(end_offset - start_offset) > HZ // 10000:
        raise ValueError("clock calibrations do not agree")
    offset = (start_offset + end_offset) // 2
    output = []
    seen = set()
    for row in steps:
        if row["L"] != "0" or row["T"] != "512":
            continue
        rep = int(row["rep"])
        start, end = int(row["start_ns"]), int(row["end_ns"])
        if rep in seen or not start_clock <= start < end <= end_clock:
            raise ValueError("invalid or unbracketed T512 call")
        if tuple(row[key] for key in ("transport", "status", "magic", "backend", "workers", "length", "ok")) != (
                "0", "0", "1463239217", "2", "4", "512", "1"):
            raise ValueError("unsuccessful T512 call")
        seen.add(rep)
        lower = start * HZ // NS + offset
        upper = end * HZ // NS + offset
        totals = [0.0] * len(FIELDS)
        covered = count = 0
        previous_end = lower
        for stamp, (period, values) in samples:
            begin = stamp - period
            if begin < lower or stamp > upper:
                continue
            # Do not count overlapping portions twice when sample timestamps jitter.
            effective_start = max(begin, previous_end)
            weight = stamp - effective_start
            if weight <= 0:
                continue
            previous_end = stamp
            covered += weight
            count += 1
            for index, value in enumerate(values):
                totals[index] += value * weight
        if not covered:
            raise ValueError("no fully aligned SysMon samples for rep %d" % rep)
        output.append({
            "rep": rep,
            "call_ms": (end - start) / 1e6,
            "sample_count": count,
            "sampled_ms": covered * 1000 / HZ,
            "sampled_fraction": covered / (upper - lower),
            "read_MBps_sampled": totals[0] / covered,
            "write_MBps_sampled": totals[1] / covered,
            "q6_MHz_sampled": totals[2] / covered,
            "bimc_MHz_sampled": totals[3] / covered,
        })
    if not output:
        raise ValueError("no T512 calls")
    return sorted(output, key=lambda value: value["rep"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("steps", type=Path)
    parser.add_argument("clock_before", type=Path)
    parser.add_argument("clock_after", type=Path)
    args = parser.parse_args()
    with args.steps.open(newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    result = summarize(load_samples(args.metrics), rows,
                       calibration(args.clock_before.read_text()),
                       calibration(args.clock_after.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
