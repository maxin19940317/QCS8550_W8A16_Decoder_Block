#!/usr/bin/env python3
"""Summarize full-shape fixed T512 projection A/B/C/D timing."""
import argparse
import json
from pathlib import Path
import statistics


OPS = ("q", "k", "v", "o", "gate", "up", "down")
COUNTS = {"q": 458752, "k": 65536, "v": 65536, "o": 458752,
          "gate": 2490368, "up": 2490368, "down": 458752}


def fields(line):
    result = {}
    for item in line.split():
        key, value = item.split("=", 1)
        if key in result:
            raise ValueError("duplicate field: " + key)
        result[key] = value
    return result


def summarize(path):
    rows = []
    checks = set()
    status = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("op_rep="):
            row = fields(line)
            key = int(row["op_rep"]), row["op"]
            if key in checks or int(row["codes_checked"]) != COUNTS[row["op"]]:
                raise ValueError("invalid projection coverage")
            checks.add(key)
        elif line.startswith("detail_rep="):
            row = fields(line)
            rows.append({key: (value if key == "op" else int(value))
                         for key, value in row.items()})
        elif line == "FULL_PROJECT_PROBE status=0":
            status = True
    if not status or len(rows) != 42:
        raise ValueError("incomplete projection probe")
    keys = {(row["detail_rep"], row["op"]) for row in rows}
    if keys != {(rep, op) for rep in range(6) for op in OPS} or checks != keys:
        raise ValueError("projection sample set mismatch")

    def sample(row, stage):
        if stage == "A":
            return row["hmx"]
        if stage == "B":
            return row["clear"] + row["hmx"] + row["readback"]
        if stage == "C":
            return sample(row, "B") + row["merge"] + row["requant"]
        if stage == "D":
            return sample(row, "C") + row["pack"] + row["weight"]
        raise ValueError("unknown stage")

    result = {}
    for label, selected in (("all", set(OPS)), ("ffn", {"gate", "up", "down"})):
        stages = {}
        for stage in "ABCD":
            values = [
                sum(sample(row, stage) for row in rows
                    if row["detail_rep"] == rep and row["op"] in selected)
                for rep in range(1, 6)
            ]
            ticks = values.copy()
            ticks.sort()
            stages[stage] = {
                "p50_ticks": int(statistics.median(ticks)),
                "p50_ms": statistics.median(ticks) / 19200,
                "min_ms": min(ticks) / 19200,
                "max_ms": max(ticks) / 19200,
            }
        result[label] = stages
    result["ops"] = {}
    for op in OPS:
        result["ops"][op] = {
            stage: {
                "p50_ms": statistics.median(
                    sample(row, stage) for row in rows
                    if row["op"] == op and row["detail_rep"] > 0
                ) / 19200
            }
            for stage in "ABCD"
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
