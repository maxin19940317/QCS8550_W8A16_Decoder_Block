#!/usr/bin/env python3
"""Verify and recompute the registered alternating fused-AV16 experiment."""
import argparse
import csv
import hashlib
import io
import json
import re
import statistics
import tarfile
from pathlib import Path

from replay_av16 import accuracy, hashes, read_archive, require

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")
ARMS = ("control", "candidate", "control_profile", "candidate_profile")
ATTN = ("qk", "softmax", "av", "o_quant")
QKV = ("qkv_prep", "qkv_linear", "bias_rope")
REMAINDER = ("qkv_prep", "qkv_linear", "bias_rope", "o", "ffn_prep", "gate_up",
             "swiglu", "down_quant", "down", "down_residual")
PREFIX = "av16-fused-ab-capture-20261214/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))


def timing(data):
    trace = rows(data)
    require(len(trace) == 2, "expected prefill and subsequent decode")
    for row, phase, length, batch, result in zip(trace, ("measured", "next"),
                                                  ("0", "512"), ("512", "1"), ("512", "513")):
        require(row["phase"] == phase and row["rep"] == "0" and row["L"] == length and
                row["T"] == batch and row["length"] == result and row["ok"] == "1" and
                row["transport"] == row["status"] == "0" and row["workers"] == "4" and
                row["backend"] == "2" and row["magic"] == "1463239217", "call envelope")
        require(int(row["end_ns"]) > int(row["start_ns"]), "wall time")
    return (int(trace[0]["end_ns"]) - int(trace[0]["start_ns"])) / 1e6


def profile(data):
    selected = [r for r in rows(data) if r["case"] == "T512" and r["L"] == "0" and r["T"] == "512"]
    require([int(r["rep"]) for r in selected] == list(range(6)), "profile sample shape")
    selected = selected[1:]
    def med(names):
        samples = []
        for row in selected:
            values = [int(row[name]) for name in names]
            require(all(v >= 0 for v in values), "negative profile segment")
            samples.append(sum(values) / 19200.0)
        return statistics.median(samples)
    return {
        "attention_measured_p50_ms": med(ATTN),
        "remainder_with_qkv_p50_ms": med(REMAINDER),
        "attention_with_qkv_p50_ms": med(ATTN + QKV),
        "remainder_without_qkv_p50_ms": med(tuple(k for k in REMAINDER if k not in QKV)),
        "o_quant_p50_ms": med(("o_quant",)),
        "profile_host_wall_p50_ms": statistics.median(int(row["host_ns"]) / 1e6 for row in selected),
    }


def replay(archive, reference):
    manifest = hashes((ROOT / "artifacts/manifest.sha256").read_bytes())
    for path in (archive, reference):
        require(sha(path.read_bytes()) == manifest.get("source/" + path.name), "archive identity " + path.name)
    captured = read_archive(archive)
    data = {k[len(PREFIX):]: v for k, v in captured.items() if k.startswith(PREFIX)}
    require(data["complete.txt"] == b"PASS\n", "incomplete capture")
    require(data["replay.py"] == Path(__file__).read_bytes(), "replay version differs")
    require(data["replay_av16.py"] == (ROOT / "tools/dynamic/replay_av16.py").read_bytes(),
            "replay accuracy helper version differs")
    ref = read_archive(reference)
    refhash = hashes(ref["reference/reference.sha256"])
    cpu = ref["reference/prefill/y.f32"]
    require(sha(cpu) == refhash["prefill/y.f32"], "CPU reference identity")
    for name in ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_next.f32"):
        require(refhash[name] == manifest[name], "CPU reference input identity " + name)
    require(sha(ref["sources/tools/dynamic/decoder_block_ref.cpp"]) == refhash["decoder_block_ref.cpp"],
            "CPU reference source identity")
    device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
    require(data["device.txt"].decode().splitlines() ==
            [device[k] for k in ("product", "fingerprint", "arch")], "device identity")
    require(data["serial.sha256"].decode().strip() == device["serial_sha256"], "serial identity")
    require(data["env-before.txt"] and data["env-after.txt"], "environment capture")
    all_sources = []
    for arm in ARMS:
        prefix = "execution/" + arm + "/"
        identity = data[prefix + "build-identity.txt"].decode()
        flags = next(line for line in identity.splitlines() if line.startswith("dsp_flags "))
        require(("-DDECODER_BLOCK_T512_AV16_FUSED_P16" in flags) == arm.startswith("candidate"), "candidate flag")
        require(("-DDECODER_BLOCK_T512_QK16_HMX" in flags) == arm.startswith("control"), "control flag")
        require(("-DDECODER_BLOCK_PROFILE" in flags) == arm.endswith("_profile"), "profile flag")
        require(("-DDECODER_BLOCK_T512_AV16_TIMING" in flags) == (arm == "candidate_profile"), "timing flag")
        remote = hashes(data[arm + "-device.sha256"])
        for name in INPUTS:
            require(remote[name] == manifest[name], "device input identity " + name)
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            digest = sha(data[prefix + name])
            require(remote[name] == digest and digest + "  " + name in identity.splitlines(), "binary identity")
        source_hashes = {}
        for line in identity.splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (/.+)", line)
            if not match:
                continue
            expected, path = match.groups()
            source_hashes[path] = expected
            if path.startswith(str(ROOT) + "/"):
                require(sha(data["source/" + path[len(str(ROOT)) + 1:]]) == expected, "source identity " + path)
        all_sources.append(source_hashes)
        audit = data[prefix + "stack-audit.txt"].decode().splitlines()
        require(len(audit) == 2, "stack audit")
        for line in audit:
            fields = dict(p.split("=", 1) for p in line.split() if "=" in p)
            require(int(fields["stack_bytes"]) <= int(fields["limit"]), "stack limit")
    for name in set().union(*(set(d) for d in all_sources)):
        require(len({d[name] for d in all_sources if name in d}) == 1, "cross-arm identity")
        require(sum(name in d for d in all_sources) == 4 or
                name.endswith(("/host/benchmark.c", "/host/profile.c")), "missing source identity")
    expected_order = ["control warmup", "candidate warmup"]
    for i in range(1, 6):
        expected_order += [arm + " sample%d" % i for arm in
                           (("control", "candidate") if i % 2 else ("candidate", "control"))]
    require(data["order.txt"].decode().splitlines() == expected_order, "sample order")
    start_times = []
    for entry in expected_order:
        arm, scene = entry.split()
        trace = data["capture/" + arm + "/" + scene + "/steps.tsv"]
        timing(trace)
        start_times.append(int(rows(trace)[0]["start_ns"]))
    require(all(a < b for a, b in zip(start_times, start_times[1:])), "timestamp order")
    test_hash = hashes(data["execution/causal-identity.sha256"])
    require(sha(data["execution/test_av16_device"]) ==
            test_hash["build/av16-causality-test2-20261214/test_av16_device"], "causal binary")
    require(sha(data["source/tests/dynamic/unit/test_av16_device.c"]) ==
            test_hash["tests/dynamic/unit/test_av16_device.c"], "causal source")
    causal = data["candidate-causality.log"].decode()
    for row in (30, 31, 32, 63, 64, 127, 255, 510):
        require("causality row=%d PASS\n" % row in causal, "causality")
    require("failed-call no-commit PASS\n" in causal and "DECODER_BLOCK_RC=0\n" in causal, "failure semantics")
    results = {}
    for arm in ("control", "candidate"):
        samples = []
        base = "capture/" + arm + "/warmup/"
        for scene in ("warmup", "sample1", "sample2", "sample3", "sample4", "sample5"):
            prefix = "capture/" + arm + "/" + scene + "/"
            require(b"DECODER_BLOCK_RC=0\n" in data[arm + "-" + scene + ".log"], "execution status")
            wall = timing(data[prefix + "steps.tsv"])
            if scene != "warmup":
                samples.append(wall)
            for name in ("y", "k", "v", "next_y"):
                tensor = data[prefix + "rep0." + name + ".f32"]
                expected_size = {"y": 512 * 896 * 4, "k": 513 * 128 * 4,
                                 "v": 513 * 128 * 4, "next_y": 896 * 4}[name]
                require(len(tensor) == expected_size, "tensor size " + arm + " " + name)
                require(tensor == data[base + "rep0." + name + ".f32"],
                        "output changed between samples " + arm + " " + name)
        y = data[base + "rep0.y.f32"]
        err = accuracy(y, cpu)
        require(err[2] == 0, "CPU accuracy " + arm)
        require(data["capture/" + arm + "_profile/profile/T512.y.f32"] == y, "profile hidden differs")
        require(b"DECODER_BLOCK_RC=0\n" in data[arm + "_profile-profile.log"], "profile execution status")
        results[arm] = {"wall_samples_ms": samples, "wall_p50_ms": statistics.median(samples),
                        "cpu_relative_l2_worst": err[0], "cpu_max_abs": err[1], "cpu_rows_over_limit": err[2],
                        "profile": profile(data["capture/" + arm + "_profile/profile/attr.tsv"])}
    control, candidate = ("capture/" + arm + "/warmup/rep0." for arm in ("control", "candidate"))
    for name in ("k.f32", "v.f32", "next_y.f32"):
        require(data[control + name] == data[candidate + name], "KV/decode mismatch " + name)
    delta = accuracy(data[candidate + "y.f32"], data[control + "y.f32"])
    require(delta[2] == 0, "candidate/control hidden accuracy")
    results["candidate_vs_control"] = {"relative_l2_worst": delta[0], "max_abs": delta[1],
                                       "rows_over_limit": delta[2], "kv_and_next_decode": "bit-identical"}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.reference), indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, "replay failed: %s\n" % exc)


if __name__ == "__main__":
    main()
