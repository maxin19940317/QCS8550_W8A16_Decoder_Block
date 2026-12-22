"""Align fixed T512 diagnostic stage windows with SysMon sampled intervals."""
import argparse
import csv
import json
from pathlib import Path

from summarize_t512_sysmon import FIELDS, HZ, NS, calibration, load_samples

STAGES = ("qk", "score", "softmax", "av")
COUNTS = ("activation_write", "weight_write", "readback")


def summarize(samples, steps, trace, before, after):
    start_clock, start_offset = before
    end_clock, end_offset = after
    if end_clock <= start_clock or abs(end_offset - start_offset) > HZ // 10000:
        raise ValueError("clock calibrations do not agree")
    offset = (start_offset + end_offset) // 2
    calls = {}
    for row in steps:
        if row["L"] != "0" or row["T"] != "512":
            continue
        rep = int(row["rep"])
        start, end = int(row["start_ns"]), int(row["end_ns"])
        if rep in calls or not start_clock <= start < end <= end_clock:
            raise ValueError("invalid or unbracketed T512 call")
        if tuple(row[key] for key in ("transport", "status", "magic", "backend", "workers", "length", "ok")) != (
                "0", "0", "1463239217", "2", "4", "512", "1"):
            raise ValueError("unsuccessful T512 call")
        calls[rep] = (start * HZ // NS + offset, end * HZ // NS + offset)
    if not calls:
        raise ValueError("no T512 calls")

    seen = set()
    result = []
    previous = {}
    for row in trace:
        rep, tile = int(row["rep"]), int(row["tile"])
        stage = row["stage"]
        if rep not in calls or not 0 <= tile < 8 or stage not in STAGES or (rep, tile, stage) in seen:
            raise ValueError("unexpected or duplicate stage")
        expected = len([key for key in seen if key[0] == rep])
        if tile * len(STAGES) + STAGES.index(stage) != expected:
            raise ValueError("stages are not in execution order")
        begin, end = int(row["start_tick"]), int(row["end_tick"])
        lower, upper = calls[rep]
        if not lower <= begin < end <= upper or begin < previous.get(rep, lower):
            raise ValueError("stage outside or overlapping call window")
        previous[rep] = end
        counts = {key: int(row[key]) for key in COUNTS}
        if any(value < 0 for value in counts.values()):
            raise ValueError("negative logical count")
        if (stage in ("qk", "av")) != all(value > 0 for value in counts.values()):
            raise ValueError("invalid stage logical counts")
        if stage in ("score", "softmax") and any(counts.values()):
            raise ValueError("unexpected stage logical counts")
        seen.add((rep, tile, stage))
        covered = count = 0
        totals = [0.0] * len(FIELDS)
        previous_end = begin
        for stamp, (period, values) in samples:
            if stamp > end:
                break
            sample_start = stamp - period
            if sample_start < begin:
                continue
            effective_start = max(sample_start, previous_end)
            weight = stamp - effective_start
            if weight <= 0:
                continue
            previous_end = stamp
            covered += weight
            count += 1
            for index, value in enumerate(values):
                totals[index] += value * weight
        result.append({
            "rep": rep, "tile": tile, "stage": stage,
            "start_tick": begin, "end_tick": end,
            "duration_ms": (end - begin) * 1000 / HZ,
            "sample_count": count, "sampled_ms": covered * 1000 / HZ,
            "sampled_fraction": covered / (end - begin),
            "read_MBps_sampled": totals[0] / covered if covered else None,
            "write_MBps_sampled": totals[1] / covered if covered else None,
            "q6_MHz_sampled": totals[2] / covered if covered else None,
            "bimc_MHz_sampled": totals[3] / covered if covered else None,
            **counts,
        })
    if any(sum(key[0] == rep for key in seen) != 8 * len(STAGES) for rep in calls):
        raise ValueError("incomplete stage trace")
    return result


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metrics", "steps", "trace", "clock_before", "clock_after"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    output = summarize(load_samples(args.metrics), rows(args.steps), rows(args.trace),
                       calibration(args.clock_before.read_text()), calibration(args.clock_after.read_text()))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
