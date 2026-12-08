"""Judge one device bundle against contracts/acceptance.json; exit non-zero unless every item passes."""
import argparse
import array
import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import mean, median

from run_device import digest
from verify_bundle import manifest_group, manifest_inputs, parse_hashes, verify

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contracts" / "acceptance.json"
TARGET_CONTRACT = ROOT / "contracts" / "qnn_target.json"
FIXED_CONTRACT = ROOT / "contracts" / "qnn_aligned_acceptance.json"
DYNAMIC_ROUTE, FIXED_ROUTE = "dynamic_a16_v1", "qnn_aligned_fixed_a16_v1"
FIXED_FLAG = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"

SCENES = {"short": (0, 512, 1), "long": (3968, 4096, 1), "prefill": (0, 512, 512)}


def floats(file):
    return array.array("f", file.read_bytes())


def compare(errors, scene, rep, first, width, tensor, measured, expected, limits):
    """Write one row per token and return (worst L2, worst max_abs, rejected rows).

    limits is the accuracy section of the contract, or None to require identical bytes."""
    if len(measured) != len(expected) or len(measured) % width or not measured:
        raise ValueError(f"{scene} rep {rep}: invalid {tensor} size")
    worst_l2, worst_abs, rejected = 0.0, 0.0, 0
    for offset in range(0, len(measured), width):
        m = measured[offset:offset + width]
        ref = expected[offset:offset + width]
        d = [abs(a - b) for a, b in zip(m, ref)]
        norm = math.sqrt(sum(x * x for x in ref))
        err = math.sqrt(sum(x * x for x in d))
        if not math.isfinite(err):
            raise ValueError(f"{scene}/{tensor}: non-finite discrepancy")
        value = err / norm if norm else err
        if limits is None:
            exceeds = m.tobytes() != ref.tobytes()
        else:
            exceeds = value > limits["max_relative_l2"] or max(d) > limits["max_abs"]
        worst_l2, worst_abs = max(worst_l2, value), max(worst_abs, max(d))
        rejected += exceeds
        errors.writerow([scene, rep, first + offset // width, tensor,
                         "relative_l2" if norm else "absolute_l2", f"{value:.9g}",
                         f"{max(d):.9g}", int(exceeds)])
    return worst_l2, worst_abs, rejected


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_device(raw, contract):
    lines = (raw / "device.txt").read_text().splitlines()
    require(len(lines) == 3 and lines[0] == contract["device"]["product"] and
            lines[2] == contract["device"]["arch"], "unexpected device properties")
    require(lines[1] == contract["device"]["fingerprint"], "build fingerprint differs from the contract")
    require((raw / "serial.sha256").read_text().strip() == contract["device"]["serial_sha256"],
            "serial number differs from the contract")
    return lines[1]


def read_build_identity(raw):
    """Return the identity fields and whether the route was inferred for a bundle predating it."""
    text = (raw / "build-identity.txt").read_text()
    fields = dict(line.split(" ", 1) for line in text.splitlines() if re.match(r"^[a-z_]+ ", line))
    present = [name for name in ("route", "performance_profile") if name in fields]
    legacy = not present
    if legacy:
        require("-DDECODER_BLOCK_" not in fields.get("dsp_flags", "") + fields.get("host_flags", ""),
                "not the default build")
        fields.update(route=DYNAMIC_ROUTE, performance_profile="regression_default")
    require(len(present) != 1, "route and performance_profile must be recorded together")
    require(fields["route"] in (DYNAMIC_ROUTE, FIXED_ROUTE), "unknown route")
    return fields, legacy


def select_acceptance(route):
    require(route in (DYNAMIC_ROUTE, FIXED_ROUTE), "unknown route")
    return CONTRACT if route == DYNAMIC_ROUTE else FIXED_CONTRACT


def check_build(raw, fields):
    """The build must match its route and every recorded source must be the committed one."""
    text = (raw / "build-identity.txt").read_text()
    commit = fields.get("source_commit", "")
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "missing source commit")
    require("dsp_flags" in fields and "host_flags" in fields, "missing build flags")
    if fields["route"] == DYNAMIC_ROUTE:
        require("-DDECODER_BLOCK_" not in fields["dsp_flags"] + fields["host_flags"], "not the default build")
    else:
        for name in ("dsp_flags", "host_flags"):
            switches = [flag for flag in fields[name].split() if flag.startswith("-DDECODER_BLOCK_")]
            require(switches == [FIXED_FLAG], "build flags differ from the route")
    hashes = dict(reversed(line.split(maxsplit=1)) for line in text.splitlines()
                  if re.match(r"^[0-9a-f]{64}  ", line))
    scripts = [name for name in hashes if name.endswith("/scripts/build.sh")]
    require(len(scripts) == 1, "build script is not recorded")
    prefix = scripts[0][:-len("scripts/build.sh")]
    sources = {name[len(prefix):]: value for name, value in hashes.items() if name.startswith(prefix)}
    require({"src/dsp/decoder_block.c", "src/host/benchmark.c"} <= set(sources), "sources are not recorded")
    for name, value in sources.items():
        shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{name}"], capture_output=True)
        require(shown.returncode == 0 and hashlib.sha256(shown.stdout).hexdigest() == value,
                f"{name} differs from commit {commit[:12]}")
    executed = parse_hashes(raw / "inputs.sha256")
    for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
        require(name in executed and executed[name] == hashes.get(name), f"{name} differs from the build")
    return commit


def check_inputs(raw):
    local = parse_hashes(raw / "inputs.sha256")
    require(local == parse_hashes(raw / "device-inputs.sha256"), "device input hashes differ")
    for name, value in manifest_inputs(ROOT / "artifacts" / "manifest.sha256").items():
        require(local.get(name) == value, f"{name} differs from the manifest")
    return "manifest"


def check_reference(reference):
    recorded = parse_hashes(reference / "reference.sha256")
    require(recorded.get("decoder_block_ref.cpp") == digest(ROOT / "tools" / "decoder_block_ref.cpp"),
            "reference source differs")
    for name, value in manifest_inputs(ROOT / "artifacts" / "manifest.sha256").items():
        require(recorded.get(name) == value, f"reference input {name} differs from the manifest")
    for scene in SCENES:
        for tensor in ("y", "k", "v"):
            name = f"{scene}/{tensor}.f32"
            require(recorded.get(name) == digest(reference / name), f"reference output {name} differs")
    return digest(reference / "reference.sha256")


def check_environment(raw, contract):
    for name in contract["environment"]["records"]:
        require((raw / name).is_file(), f"missing {name}")
        text = (raw / name).read_text()
        # The shell loops exit 0 even when no node is readable, so the readings are checked too.
        require(re.findall(r"^DECODER_BLOCK_ENV_RC=(-?\d+)$", text, re.M) == ["0"], f"{name}: collection failed")
        require(re.search(r"^/sys/class/thermal/thermal_zone\d+ \S+ -?\d+$", text, re.M),
                f"{name}: no temperature reading")
        require(re.search(r"^/sys/devices/system/cpu/cpufreq/policy\d+ \S+( \d+){3}$", text, re.M),
                f"{name}: no CPU frequency reading")
    return "recorded, not judged"


def judge_qnn_targets(route, performance_profile, scene_p50, contract, registered_qnn_evidence):
    """Return one informational row per scene: route first, then qualification, then the number."""
    rows = []
    for scene in SCENES:
        item, p50 = f"target.{scene}", scene_p50.get(scene)
        observed = "p50_ms=none" if p50 is None else f"p50_ms={p50:.3f}"
        if route != contract["subject_route"]:
            rows.append((item, "TARGET_NOT_APPLICABLE", f"{observed} route={route or 'unknown'}",
                         f"route={contract['subject_route']}"))
            continue
        profile = contract["profiles"].get(performance_profile) or {}
        target = profile.get("scenes", {}).get(scene) or {}
        gap, baseline = profile.get("allowed_gap"), target.get("baseline_ms")
        evidence = target.get("evidence") or ""
        ready = (p50 is not None and
                 isinstance(gap, (int, float)) and math.isfinite(gap) and gap >= 0 and
                 isinstance(baseline, (int, float)) and math.isfinite(baseline) and baseline > 0 and
                 target.get("qualified") is True and
                 all(target.get("qualification", {}).get(name) == "PASS"
                     for name in ("identity", "numeric", "collection")) and
                 evidence.startswith("qnn-evidence/") and
                 evidence[len("qnn-evidence/"):] in registered_qnn_evidence)
        if not ready:
            rows.append((item, "TARGET_PENDING", f"{observed} profile={performance_profile}",
                         "qualified QNN p50 and frozen gap required"))
            continue
        limit = baseline * (1 + gap)
        rows.append((item, "TARGET_MET" if p50 <= limit else "TARGET_MISSED", observed,
                     f"p50_ms<={limit:.3f} qnn_p50_ms={baseline:.3f} gap<={gap:.0%}"))
    return rows


def write_targets(output, identity, scene_p50):
    rows = judge_qnn_targets(identity.get("route"), identity.get("performance_profile"), scene_p50,
                             json.loads(TARGET_CONTRACT.read_text()),
                             manifest_group(ROOT / "artifacts" / "manifest.sha256", "qnn-evidence"))
    with (output / "targets.tsv").open("w", newline="") as outfile:
        writer = csv.writer(outfile, delimiter="\t", lineterminator="\n")
        writer.writerow(["item", "status", "observed", "limit", "contract_sha256"])
        target_digest = digest(TARGET_CONTRACT)
        writer.writerows((*row, target_digest) for row in rows)
    return rows


def judge_fixed_numeric(measured, expected, encodings, width, limits):
    """Judge one encoded output of the fixed route against the QNN codes, one encoding per row.

    limits is one entry of numeric.tensors. Returns (passed, worst L2, median L2, worst max_abs, rejected rows)."""
    require(width > 0 and encodings and len(measured) == len(expected) == len(encodings) * width,
            "invalid fixed route output size")
    relative, worst_abs, rejected = [], 0.0, 0
    for row, encoding in enumerate(encodings):
        scale, offset = encoding["scale"], encoding["offset"]
        part = slice(row * width, (row + 1) * width)
        d = [scale * abs(a - b) for a, b in zip(measured[part], expected[part])]
        norm = math.sqrt(sum((scale * (b + offset)) ** 2 for b in expected[part]))
        err = math.sqrt(sum(x * x for x in d))
        value = err / norm if norm else err
        require(math.isfinite(value), "non-finite discrepancy")
        relative.append(value)
        worst_abs = max(worst_abs, max(d))
        rejected += value > limits["max_relative_l2"] or max(d) > limits["max_abs"]
    middle = median(relative)
    passed = not rejected and middle <= limits.get("max_median_relative_l2", math.inf)
    return passed, max(relative), middle, worst_abs, rejected


def reject_unready(args, identity):
    """A route whose acceptance contract is not frozen is never compared and never passes."""
    path = select_acceptance(identity["route"])
    contract = json.loads(path.read_text())
    try:
        build = ("build", "PASS", check_build(args.raw, identity), "")
    except (OSError, ValueError) as error:
        build = ("build", "FAIL", str(error), "")
    verdict = [build, ("contract.not_ready", "FAIL", contract["reason"], f"status={contract['status']}"),
               ("acceptance", "FAIL", f"contract_sha256={digest(path)}", "")]
    args.output.mkdir()
    with (args.output / "verdict.tsv").open("w", newline="") as outfile:
        writer = csv.writer(outfile, delimiter="\t", lineterminator="\n")
        writer.writerow(["item", "status", "observed", "limit"])
        writer.writerows(verdict)
    for item, status, observed, limit in verdict + write_targets(args.output, identity, {}):
        print("  ".join(x for x in (status, item, observed, limit and f"(limit {limit})") if x))
    return False


def summarize(args):
    """Write the tables and verdict.tsv; return True only if every contract item passed."""
    identity, identity_error = None, ""
    try:
        identity = read_build_identity(args.raw)[0]
    except (OSError, ValueError) as error:
        identity_error = str(error)
    if identity and identity["route"] == FIXED_ROUTE:
        return reject_unready(args, identity)
    contract = json.loads(CONTRACT.read_text())
    accuracy, performance = contract["accuracy"], contract["performance"]
    verdict = []

    def judge(item, passed, observed, limit):
        verdict.append((item, "PASS" if passed else "FAIL", observed, limit))

    def attempt(item, check, *values):
        try:
            judge(item, True, check(*values), "")
        except (OSError, ValueError) as error:
            judge(item, False, str(error), "")

    mode = (args.raw / "completed.txt").read_text().split()[0]
    if mode not in ("smoke", "formal"):
        raise ValueError("unknown collection mode")
    collection = contract["collection"]
    total = 1 if mode == "smoke" else collection["warmup"] + collection["samples"]
    judge("collection", mode == collection["mode"] and args.workers == collection["workers"],
          f"mode={mode} workers={args.workers}", f"mode={collection['mode']} workers={collection['workers']}")
    problems = verify(args.raw)
    judge("bundle", not problems, "; ".join(problems), "")
    attempt("device", check_device, args.raw, contract)
    if identity:
        attempt("build", check_build, args.raw, identity)
    else:
        judge("build", False, identity_error, "")
    attempt("inputs", check_inputs, args.raw)
    attempt("reference", check_reference, args.reference)
    attempt("environment", check_environment, args.raw, contract)
    summaries = []
    scene_p50 = {}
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
            results = {"accuracy": [], "kv": []}
            for tensor, width in (("y", 896), ("k", 128), ("v", 128)):
                kind = "accuracy" if tensor == "y" else "kv"
                limits = accuracy if tensor == "y" or not contract["kv"]["byte_identical"] else None
                reference = floats(args.reference / scene / f"{tensor}.f32")
                extra = int(scene == "prefill" and tensor != "y")
                if first and tensor != "y":
                    results[kind].append(compare(
                        errors, scene, 0, 0, width, "initial_" + tensor,
                        floats(folder / f"rep0.initial_{tensor}.f32"), reference[:first * width], limits))
                for rep in range(total):
                    results[kind].append(compare(
                        errors, scene, rep, first, width, tensor,
                        floats(folder / f"rep{rep}.{tensor}.f32"),
                        reference[first * width:(end + extra) * width], limits))
                    if scene == "prefill" and tensor == "y":
                        results[kind].append(compare(
                            errors, scene, rep, end, width, "next_y",
                            floats(folder / f"rep{rep}.next_y.f32"),
                            reference[end * width:(end + 1) * width], limits))
            for kind, found in results.items():
                worst_l2, worst_abs = max(x[0] for x in found), max(x[1] for x in found)
                rows = sum(x[2] for x in found)
                exact = kind == "kv" and contract["kv"]["byte_identical"]
                judge(f"{kind}.{scene}", rows <= (0 if exact else accuracy["max_exceeding_rows"]),
                      f"relative_l2={worst_l2:.6g} max_abs={worst_abs:.6g} rows={rows}",
                      "identical bytes" if exact else
                      f"relative_l2<={accuracy['max_relative_l2']:g} max_abs<={accuracy['max_abs']:g} "
                      f"rows<={accuracy['max_exceeding_rows']}")
            usable = times[collection["warmup"]:] if mode == "formal" else times
            limit = performance["baseline_ms"][scene] * (1 + performance["allowed_regression"])
            p50 = median(sum(t) for t in usable)
            scene_p50[scene] = p50
            judge(f"performance.{scene}", mode == "formal" and p50 <= limit,
                  f"p50_ms={p50:.3f} samples={len(usable)}",
                  f"p50_ms<={limit:.3f} samples={collection['samples']}")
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

    target_rows = write_targets(args.output, identity or {}, scene_p50)

    accepted = all(row[1] == "PASS" for row in verdict)
    verdict += [(name, "NOT_MEASURED", "", "") for name in contract["not_measured"]]
    verdict.append(("acceptance", "PASS" if accepted else "FAIL", f"contract_sha256={digest(CONTRACT)}", ""))
    with (args.output / "verdict.tsv").open("w", newline="") as outfile:
        writer = csv.writer(outfile, delimiter="\t", lineterminator="\n")
        writer.writerow(["item", "status", "observed", "limit"])
        writer.writerows(verdict)
    for item, status, observed, limit in verdict:
        print("  ".join(x for x in (status, item, observed, limit and f"(limit {limit})") if x))
    for item, status, observed, limit in target_rows:
        print("  ".join(x for x in (status, item, observed, limit and f"(limit {limit})") if x))
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4, help="worker count the build must report")
    try:
        accepted = summarize(parser.parse_args())
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    if not accepted:
        parser.exit(1, "acceptance: FAIL\n")


if __name__ == "__main__":
    main()
