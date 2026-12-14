#!/usr/bin/env python3
"""Verify the registered AV16 experiment and recompute its device results."""
import argparse
from array import array
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("qk16-baseline5", "scalar-opt5", "hmx-opt5")
BUILDS = ("av16-qk16-baseline5-20261214", "av16-scalar-opt5-20261214",
          "av16-hmx-opt5-20261214", "av16-hmx-opt5-profile-20261214")
INPUTS = ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path):
    with tarfile.open(path, "r:gz") as tar:
        data = {}
        for member in tar:
            if not member.isfile():
                continue
            require(member.name not in data, "duplicate member: " + member.name)
            data[member.name] = tar.extractfile(member).read()
        return data


def hashes(raw):
    result = {}
    for line in raw.decode().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in result, "duplicate hash entry: " + name)
        result[name] = sha
    return result


def accuracy(actual, reference):
    a, b = array("f"), array("f")
    a.frombytes(actual)
    b.frombytes(reference)
    require(len(a) == 512 * 896 and len(b) >= len(a), "hidden shape")
    worst = maximum = 0.0
    rejected = 0
    for pos in range(0, len(a), 896):
        x, y = a[pos:pos + 896], b[pos:pos + 896]
        require(all(math.isfinite(v) for v in x), "nonfinite hidden")
        differences = [float(u) - float(v) for u, v in zip(x, y)]
        norm = math.fsum(float(v) * v for v in y)
        error = math.fsum(v * v for v in differences)
        rel = math.sqrt(error / norm if norm else error)
        absolute = max(abs(v) for v in differences)
        worst, maximum = max(worst, rel), max(maximum, absolute)
        rejected += rel > 2e-4 or absolute > 1e-3
    return worst, maximum, rejected


def verify_build(data, name, capture):
    identity = data["execution/" + name + "/build-identity.txt"].decode()
    require(identity == data[capture + "/build-identity.txt"].decode(), "identity differs")
    device_hash = hashes(data[capture + "/device-inputs.sha256"])
    for binary in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
        sha = digest(data["execution/" + name + "/" + binary])
        require(device_hash[binary] == sha and sha + "  " + binary in identity.splitlines(), "binary identity")
    manifest = hashes((ROOT / "artifacts/manifest.sha256").read_bytes())
    for name in INPUTS:
        require(device_hash[name] == manifest[name], "input hash: " + name)
    for line in identity.splitlines():
        if "  " not in line or "/QCS8550_W8A16_Decoder_Block/" not in line:
            continue
        sha, path = line.split("  ", 1)
        relative = path.split("/QCS8550_W8A16_Decoder_Block/", 1)[1]
        require(digest(data["source/" + relative]) == sha, "source hash: " + relative)
    return identity


def replay(archive, reference, candidate_sha=None):
    manifest = hashes((ROOT / "artifacts/manifest.sha256").read_bytes())
    sha = digest(archive.read_bytes())
    require(sha == (candidate_sha or manifest.get("source/" + archive.name)), "archive manifest mismatch")
    require(digest(reference.read_bytes()) == manifest.get("source/" + reference.name), "reference manifest mismatch")
    data = read_archive(archive)
    require(data["source/tools/dynamic/replay_av16.py"] == Path(__file__).read_bytes(),
            "replay script differs from archived version")
    ref = read_archive(reference)
    refhash = hashes(ref["reference/reference.sha256"])
    cpu = ref["reference/prefill/y.f32"]
    require(digest(cpu) == refhash["prefill/y.f32"], "CPU reference hash")
    for name in ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_next.f32"):
        require(refhash[name] == manifest[name], "CPU reference input identity")
    require(digest(ref["sources/tools/dynamic/decoder_block_ref.cpp"]) == refhash["decoder_block_ref.cpp"],
            "CPU reference source identity")
    device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
    require(data["capture/device.txt"].decode().splitlines() ==
            [device[k] for k in ("product", "fingerprint", "arch")], "device identity")
    require(data["capture/serial.sha256"].decode().strip() == device["serial_sha256"], "serial identity")
    for arm, build in zip(ARMS, BUILDS):
        identity = verify_build(data, build, "capture/" + arm)
        require(("-DDECODER_BLOCK_T512_AV16_" in identity) == (arm != ARMS[0]), "arm flags")
        require(b"DECODER_BLOCK_RC=0" in data["capture/" + arm + "/formal-console.txt"], "formal run")
    verify_build(data, BUILDS[3], "capture/profile")
    require(b"DECODER_BLOCK_RC=0" in data["capture/profile/console.txt"], "profile run")
    for arm in ("scalar", "hmx"):
        name = "console-scalar-opt5.txt" if arm == "scalar" else "console-opt5.txt"
        log = data["capture/causality/" + name].decode()
        for boundary in (30, 31, 32, 63, 64, 127, 255, 510):
            require("causality row=%d PASS" % boundary in log, "causality")
        require("failed-call no-commit PASS" in log and "DECODER_BLOCK_RC=0" in log, "failed call")
    causal_identity = hashes(data["capture/causality/identity.sha256"])
    require(digest(data["capture/causality/test_av16_device"]) ==
            causal_identity["build/av16-causality-test2-20261214/test_av16_device"], "causal binary")
    require(digest(data["source/tests/dynamic/unit/test_av16_device.c"]) ==
            causal_identity["tests/dynamic/unit/test_av16_device.c"], "causal source")
    require(b"AV16_HMX cases=4 failed=0 unlock=0" in data["capture/kernel/report.txt"], "kernel test")
    require(data["capture/kernel/device.txt"] == data["capture/device.txt"] and
            data["capture/kernel/serial.sha256"] == data["capture/serial.sha256"], "kernel device identity")
    kernel_hash = hashes(data["capture/kernel/identity.sha256"])
    def kernel_entry(suffix):
        found = [sha for path, sha in kernel_hash.items() if path.endswith("/" + suffix)]
        require(len(found) == 1, "kernel identity entry " + suffix)
        return found[0]
    require(digest(data["capture/kernel/libav16test.so"]) ==
            kernel_entry("build/av16-hmx-unit5-20261214/libav16test.so"), "kernel binary")
    require(digest(data["source/tests/dynamic/unit/test_av16_hmx.c"]) ==
            kernel_entry("tests/dynamic/unit/test_av16_hmx.c"), "kernel source")
    require(digest(data["source/src/dynamic/dsp/linear_hmx.c"]) ==
            kernel_entry("src/dynamic/dsp/linear_hmx.c"), "kernel implementation")
    for binary in ("run_main_on_hexagon", "librun_main_on_hexagon_skel.so"):
        require(digest(data["execution/kernel/" + binary]) == kernel_entry(binary), "kernel runner identity")
    require(b"attn_av16_scalar cases=1 failed=0" in data["capture/simulator.txt"], "scalar simulator")
    baseline = "capture/" + ARMS[0]
    results = {}
    for arm in ARMS:
        prefix = "capture/" + arm
        for scene in ("short", "long"):
            require(b"DECODER_BLOCK_RC=0" in data[prefix + "/" + scene + "-console.txt"], "decode run")
            decode_rows = list(csv.DictReader(io.StringIO(data[prefix + "/" + scene + "/steps.tsv"].decode()),
                                              delimiter="\t"))
            require(len([r for r in decode_rows if r["phase"] == "measured"]) ==
                    (512 if scene == "short" else 128), "decode sample count")
            require(all(r["transport"] == "0" and r["status"] == "0" and r["ok"] == "1"
                        for r in decode_rows), "decode call envelope")
            tensors = ("y", "k", "v", "initial_k", "initial_v") if scene == "long" else ("y", "k", "v")
            for name in tensors:
                path = "/" + scene + "/rep0." + name + ".f32"
                require(data[prefix + path] == data[baseline + path], "decode mismatch " + scene + "/" + name)
        rows = list(csv.DictReader(io.StringIO(data[prefix + "/formal/steps.tsv"].decode()), delimiter="\t"))
        measured = [r for r in rows if r["phase"] == "measured"]
        subsequent = [r for r in rows if r["phase"] == "next"]
        require([int(r["rep"]) for r in measured] == list(range(6)) and len(subsequent) == 6, "sample count")
        for r in measured + subsequent:
            require(r["transport"] == "0" and r["status"] == "0" and r["ok"] == "1" and
                    r["workers"] == "4" and r["length"] == ("512" if r["phase"] == "measured" else "513"),
                    "device call envelope")
        for rep in range(6):
            for tensor in ("y", "k", "v", "next_y"):
                name = "/formal/rep%d.%s.f32" % (rep, tensor)
                require(data[prefix + name] == data[prefix + name.replace("rep%d." % rep, "rep0.")],
                        "nondeterministic output")
                if tensor != "y":
                    require(data[prefix + name] == data[baseline + "/formal/rep0." + tensor + ".f32"], "KV/decode mismatch")
                    expected_size = 896 * 4 if tensor == "next_y" else 513 * 128 * 4
                    require(len(data[prefix + name]) == expected_size, "KV/decode shape")
            err = accuracy(data[prefix + "/formal/rep%d.y.f32" % rep], cpu)
            require(err[2] == 0, "CPU accuracy")
        wall = [(int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in measured[1:]]
        require(all(v > 0 for v in wall), "invalid wall")
        results[arm] = {"wall_p50_ms": statistics.median(wall), "wall_min_ms": min(wall),
                        "wall_max_ms": max(wall), "cpu_relative_l2": err[0], "cpu_max_abs": err[1]}
    hmx_scalar = accuracy(data["capture/hmx-opt5/formal/rep0.y.f32"],
                          data["capture/scalar-opt5/formal/rep0.y.f32"])
    require(hmx_scalar[2] == 0, "HMX versus scalar accuracy")
    results["hmx_vs_scalar"] = {"relative_l2": hmx_scalar[0], "max_abs": hmx_scalar[1]}
    rows = list(csv.DictReader(io.StringIO(data["capture/profile/raw/attr.tsv"].decode()), delimiter="\t"))
    rows = [r for r in rows if r["case"] == "T512" and r["L"] == "0" and r["T"] == "512" and int(r["rep"]) > 0]
    require([int(r["rep"]) for r in rows] == list(range(1, 6)), "profile samples")
    attention = ("qk", "softmax", "av", "o_quant")
    other = ("qkv_linear", "o", "gate_up", "down", "qkv_prep", "bias_rope",
             "ffn_prep", "swiglu", "down_quant", "down_residual")
    def total(names):
        return statistics.median(sum(int(r[n]) for n in names) / 19200 for r in rows)
    results["profile"] = {"attention_and_o_quant_ms": total(attention), "projection_pre_post_ms": total(other),
                          "qk_ms": total(("qk",)), "av_ms": total(("av",)),
                          "o_quant_ms": total(("o_quant",)),
                          "wall_ms": statistics.median(int(r["host_ns"]) / 1e6 for r in rows)}
    for name in BUILDS:
        audit = data["execution/" + name + "/stack-audit.txt"].decode()
        require("limit=8192" in audit and "limit=4096" in audit, "stack audit")
        for line in audit.splitlines():
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            require(int(fields["stack_bytes"]) <= int(fields["limit"]), "stack limit")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate-sha256", help="explicit pre-registration digest; omit after registration")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.reference, args.candidate_sha256), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, "AV16 replay failed: %s\n" % exc)


if __name__ == "__main__":
    main()
