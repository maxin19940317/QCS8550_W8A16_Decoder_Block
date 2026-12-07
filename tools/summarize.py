"""Validate decoder block raw records and produce per-scene timing and error tables."""
import argparse
import array
import csv
import math
from pathlib import Path
from statistics import mean, median

SCENES = {"short": (0, 512, 1), "long": (3968, 4096, 1), "prefill": (0, 512, 512)}


def floats(file):
    return array.array("f", file.read_bytes())


def compare(errors, scene, rep, first, width, tensor, measured, expected):
    if len(measured) != len(expected) or len(measured) % width or not measured:
        raise ValueError(f"{scene} rep {rep}: invalid {tensor} size")
    for offset in range(0, len(measured), width):
        m = measured[offset:offset + width]
        ref = expected[offset:offset + width]
        d = [abs(a - b) for a, b in zip(m, ref)]
        norm = math.sqrt(sum(x * x for x in ref))
        err = math.sqrt(sum(x * x for x in d))
        if not math.isfinite(err):
            raise ValueError(f"{scene}/{tensor}: non-finite discrepancy")
        value = err / norm if norm else err
        errors.writerow([scene, rep, first + offset // width, tensor,
                         "relative_l2" if norm else "absolute_l2", f"{value:.9g}",
                         f"{max(d):.9g}", int(value > 0.05)])


def summarize(args):
    mode = (args.raw / "completed.txt").read_text().split()[0]
    if mode not in ("smoke", "formal"):
        raise ValueError("unknown collection mode")
    total = 1 if mode == "smoke" else 6
    summaries = []
    args.output.mkdir()
    with (args.output / "errors.tsv").open("w", newline="") as errfile:
        errors = csv.writer(errfile, delimiter="\t", lineterminator="\n")
        errors.writerow(["scene", "rep", "position", "tensor", "metric", "l2", "max_abs", "exceeds"])
        for scene, (first, end, batch) in SCENES.items():
            folder = args.raw / scene / "raw"
            with (folder / "steps.tsv").open() as trace:
                observed = list(csv.DictReader(trace, delimiter="\t"))
            expected = [("initial", 0, l, 1) for l in range(first)]
            for rep in range(total):
                expected.extend(("measured", rep, l, batch) for l in range(first, end, batch))
                if scene == "prefill":
                    expected.append(("next", rep, end, 1))
            seen = [(r["phase"], int(r["rep"]), int(r["L"]), int(r["T"])) for r in observed]
            if seen != expected:
                raise ValueError(f"{scene}: unexpected trace coverage or order")
            times = [[] for _ in range(total)]
            previous_end = 0
            for row, (phase, rep, l, t) in zip(observed, expected):
                start, end_time = int(row["start_ns"]), int(row["end_ns"])
                dt = end_time - start
                if (dt <= 0 or start < previous_end or int(row["ok"]) != 1 or int(row["transport"]) or
                        int(row["status"]) or int(row["backend"]) != 1 or int(row["workers"]) != args.workers or
                        int(row["magic"]) != 0x57374231 or int(row["length"]) != l + t):
                    raise ValueError(f"{scene}: invalid invocation at {l}")
                previous_end = end_time
                if phase == "measured":
                    times[rep].append(dt / 1e6)
            for tensor, width in (("y", 896), ("k", 128), ("v", 128)):
                reference = floats(args.reference / scene / f"{tensor}.f32")
                extra = int(scene == "prefill" and tensor != "y")
                if first and tensor != "y":
                    compare(errors, scene, 0, 0, width, "initial_" + tensor,
                            floats(folder / f"rep0.initial_{tensor}.f32"), reference[:first * width])
                for rep in range(total):
                    compare(errors, scene, rep, first, width, tensor,
                            floats(folder / f"rep{rep}.{tensor}.f32"),
                            reference[first * width:(end + extra) * width])
                    if scene == "prefill" and tensor == "y":
                        compare(errors, scene, rep, end, width, "next_y",
                                floats(folder / f"rep{rep}.next_y.f32"),
                                reference[end * width:(end + 1) * width])
            usable = times[1:] if mode == "formal" else times
            metrics = [("whole", [sum(t) for t in usable])]
            if batch == 1:
                metrics += [("first", [t[0] for t in usable]),
                            ("steady_mean", [mean(t[1:]) for t in usable])]
            for metric, values in metrics:
                summaries.append((scene, metric, len(values), median(values), min(values), max(values)))
    with (args.output / "timing.tsv").open("w", newline="") as outfile:
        writer = csv.writer(outfile, delimiter="\t", lineterminator="\n")
        writer.writerow(["scene", "metric", "reps", "p50_ms", "min_ms", "max_ms"])
        for scene, metric, n, *values in summaries:
            writer.writerow([scene, metric, n, *(f"{x:.6f}" for x in values)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4, help="worker count the build must report")
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
