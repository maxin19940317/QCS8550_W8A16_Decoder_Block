#!/usr/bin/env python3
"""Apply the frozen fixed-route numeric gate to a registered QNN decode archive."""
import argparse
import array
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile

from check_qnn_short_candidate import CONTRACT, ROOT
from qnn_evidence_data import opened
from qnn_evidence import extract
from run_device import digest
from summarize import FIXED_WIDTHS, judge_fixed_numeric, require
from verify_bundle import manifest_entries, parse_hashes


def judge(collection, reference, codes, scene="short"):
    scope = collection["short_candidate"] if scene == "short" else collection["long_collection"]
    candidate = scope["reference_candidate"]
    numeric_path = ROOT / collection["numeric_contract"].split("#", 1)[0]
    if digest(numeric_path) != candidate["numeric_gate_sha256"]:
        raise ValueError("numeric gate differs from the reference candidate's gate")
    if digest(reference / "identity.tsv") != candidate["identity_sha256"]:
        raise ValueError("reference identity differs from the candidate")
    gate = json.loads(numeric_path.read_text())["numeric"]["tensors"]
    span = collection["scenes"][scene]
    first = span["initial_length"]
    encodings = json.loads((ROOT / "contracts/fixed/qnn_aligned_numeric.json").read_text())["activation_encodings"]
    results = {}
    for tensor, width in FIXED_WIDTHS.items():
        name = tensor if tensor == "hidden_out" else tensor[0]
        path = reference / (name + ".u16")
        if digest(path) != candidate["outputs_sha256"][path.name]:
            raise ValueError("reference output differs from the candidate: " + path.name)
        data = path.read_bytes()
        if first and tensor != "hidden_out":
            prefix_bytes = first * width * 2
            require(hashlib.sha256(data[:prefix_bytes]).hexdigest() == scope["canonical_prefix_sha256"][name],
                    "long reference differs from the frozen KV prefix: " + name)
            data = data[prefix_bytes:]
        expected = array.array("H", data)
        rows = [encodings["short_l0" if position == 0 else scene + "_stateful"]["tensors"][tensor]
                for position in range(first, span["final_length"])]
        passed, worst, middle, absolute, rejected = judge_fixed_numeric(codes(tensor), expected, rows, width, gate[tensor])
        results[tensor] = {"pass": passed, "max_relative_l2": worst, "median_relative_l2": middle,
                           "max_abs": absolute, "exceeding_rows": rejected}
    return {"scope": "archived_%s_numeric_only" % scene, "pass": all(r["pass"] for r in results.values()),
            "tensors": results, "reference_identity_sha256": candidate["identity_sha256"],
            "numeric_gate_sha256": candidate["numeric_gate_sha256"]}


def check(archive, reference, scene="short"):
    collection = json.loads(CONTRACT.read_text())
    with opened(archive) as evidence:
        return judge(collection, reference, lambda tensor: evidence.codes(scene, tensor), scene)


def require_identity(path, expected):
    rows = path.read_text().splitlines()
    for key, value in expected.items():
        require([line for line in rows if line.startswith(key + " ")] == [key + " " + value],
                "{} identity differs: {}".format(path.name, key))


def measured_intervals(trace, collection, scene="short"):
    start = collection["scenes"][scene]["initial_length"]
    end = collection["scenes"][scene]["final_length"]
    warmup, samples = (collection["collection"][key] for key in ("warmup", "samples"))
    with trace.open() as stream:
        rows = list(csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t"))
    require(len(rows) == (end - start) * (warmup + samples), "trace does not cover all measured calls")
    totals, previous_end = [0] * (warmup + samples), 0
    for index, row in enumerate(rows):
        rep, offset = divmod(index, end - start)
        position = start + offset
        require((int(row["repetition"]), int(row["position"]), int(row["T"]), int(row["length"]), int(row["ok"])) ==
                (rep, position, 1, position + 1, 1), "invalid call order or commit length")
        first, last = int(row["start_ns"]), int(row["end_ns"])
        require(previous_end <= first < last, "overlapping or non-positive short call interval")
        totals[rep] += last - first
        previous_end = last
    return totals[warmup:], warmup + samples


def check_formal(archive, reference, scene="short"):
    entries = manifest_entries(ROOT / "artifacts" / "manifest.sha256")
    key = "qnn-evidence/" + archive.name
    require(entries.get(key) == digest(archive), "formal capture archive differs from the manifest")
    with tempfile.TemporaryDirectory(prefix="qnn-short-check-", dir=ROOT / "build") as tmp:
        root = Path(tmp)
        extract(archive, root)
        protocol = root / "protocol.json"
        collection = json.loads(protocol.read_text())
        scope = collection if scene == "short" else collection["long_collection"]
        require(scope["status"] == "FROZEN" and scope["formal_collection_ready"] is True and
                scope["signoff"]["scenes"] == [scene], "capture has no frozen %s protocol" % scene)
        profile = collection["profiles"]["balanced"] if scene == "short" else scope["profile_binding"]
        candidate = collection["short_candidate"] if scene == "short" else scope
        require(profile["numeric_reference_identity_sha256"] == candidate["reference_candidate"]["identity_sha256"],
                "numeric reference differs from the signed profile")
        capture = root / "capture"
        require_identity(capture / "identity.txt", {
            "q0_protocol_sha256": digest(protocol), "serial_sha256": profile["device"]["serial_sha256"],
            "fingerprint": profile["device"]["fingerprint"], "collector_sha256": profile["collector_sha256"],
            "script_commit": candidate["formal_collector_source_commit"],
            "host_source_commit": collection["short_candidate"]["runner_source_commit"],
            "performance_profile": "balanced", "timing_scope": "complete-call", "test_mode": "no"})
        require("DONE Q0 %s capture (unqualified)" % scene in (capture / "events.txt").read_text().splitlines(),
                "capture is incomplete")
        process = capture / ("P1" if scene == "short" else "P2") / "sequence/process1"
        out = process / "out"
        listed = parse_hashes(process / "outputs.sha256")
        require(set(listed) == {p.name for p in out.iterdir() if p.is_file()} and
                all(digest(out / name) == value for name, value in listed.items()), "captured output hashes differ")
        ctx = candidate["graph_contexts_sha256"]
        expected = {"perf": "none", "timing_scope": "complete-call",
                    "hidden": profile["hidden_%s_sha256" % scene], "context_a": ctx["stateful.ctx.bin"],
                    "context_b": ctx["l0.ctx.bin"], "sequence_budget_ms": str(profile["sequence_timeout_ms"])}
        if scene == "long":
            expected.update({"initial_" + side: profile["initial_kv_sha256"][side] for side in ("k", "v")})
        require_identity(out / "identity.txt", expected)
        times, repetitions = measured_intervals(out / "steps.tsv", collection, scene)
        first_formal = collection["collection"]["warmup"]
        repeat_identical = all(len({listed["rep{}.{}.u16".format(rep, tensor)] for rep in range(repetitions)}) == 1
                               for tensor in (*FIXED_WIDTHS, "past_k", "past_v"))
        result = judge(collection, reference, lambda tensor: array.array("H", (out / "rep{}.{}.u16".format(
            first_formal, tensor)).read_bytes()), scene)
        result.update(scope="formal_%s_numeric_and_timing_replay" % scene, pass_repeat=repeat_identical,
                      samples=len(times), sample_ns=times, p50_ms=median(times) / 1e6,
                      min_ms=min(times) / 1e6, max_ms=max(times) / 1e6)
        result["pass"] &= repeat_identical
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--scene", choices=("short", "long"), default="short")
    parser.add_argument("--formal", action="store_true", help="replay a registered complete-call capture")
    args = parser.parse_args()
    try:
        result = (check_formal if args.formal else check)(args.archive, args.reference, args.scene)
    except (OSError, ValueError, KeyError) as error:
        print("QNN short numeric check: {}".format(error), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
