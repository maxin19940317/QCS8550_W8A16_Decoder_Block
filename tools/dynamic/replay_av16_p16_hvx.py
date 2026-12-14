#!/usr/bin/env python3
"""Recompute the registered AV16 HVX P16 experiment from its evidence archives."""
import argparse
import csv
import hashlib
import io
import json
import statistics
import tarfile
from pathlib import Path

from replay_av16 import accuracy, hashes, read_archive, require

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")
BUILDS = ("av16-p16-hvx-v2-20261214", "av16-p16-hvx-v2-profile-20261214")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay(archive, reference, baseline, candidate_sha=None):
    manifest = hashes((ROOT / "artifacts/manifest.sha256").read_bytes())
    for path, expected in ((archive, candidate_sha or manifest.get("source/" + archive.name)),
                           (reference, manifest.get("source/" + reference.name)),
                           (baseline, manifest.get("source/" + baseline.name))):
        require(digest(path.read_bytes()) == expected, "archive identity " + path.name)
    data, ref, old = map(read_archive, (archive, reference, baseline))
    require(data["source/tools/dynamic/replay_av16_p16_hvx.py"] == Path(__file__).read_bytes(),
            "replay script differs from archived version")
    refhash = hashes(ref["reference/reference.sha256"])
    cpu = ref["reference/prefill/y.f32"]
    require(digest(cpu) == refhash["prefill/y.f32"], "CPU reference identity")
    for name in ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_next.f32"):
        require(refhash[name] == manifest[name], "CPU reference input identity")
    require(digest(ref["sources/tools/dynamic/decoder_block_ref.cpp"]) == refhash["decoder_block_ref.cpp"],
            "CPU reference source identity")
    device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
    require(data["capture/device.txt"].decode().splitlines() ==
            [device[k] for k in ("product", "fingerprint", "arch")], "device identity")
    require(data["capture/serial.sha256"].decode().strip() == device["serial_sha256"], "serial identity")
    for arm, build in zip(("candidate", "profile"), BUILDS):
        prefix, execution = "capture/" + arm + "/", "execution/" + build + "/"
        identity = data[execution + "build-identity.txt"].decode()
        require(identity == data[prefix + "build-identity.txt"].decode(), "build identity")
        require(("-DDECODER_BLOCK_T512_AV16_TIMING" in identity) == (arm == "profile"), "timing flag")
        require("-DDECODER_BLOCK_T512_AV16_P16_HVX" in identity, "P16 candidate flag")
        device_hash = hashes(data[prefix + "device-inputs.sha256"])
        for name in INPUTS:
            require(device_hash[name] == manifest[name], "device input identity " + name)
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            sha = digest(data[execution + name])
            require(device_hash[name] == sha and sha + "  " + name in identity.splitlines(), "binary identity")
        for line in identity.splitlines():
            if "  " not in line or "/QCS8550_W8A16_Decoder_Block/" not in line:
                continue
            sha, path = line.split("  ", 1)
            relative = path.split("/QCS8550_W8A16_Decoder_Block/", 1)[1]
            require(digest(data["source/" + relative]) == sha, "source identity " + relative)
        audit = data[execution + "stack-audit.txt"].decode().splitlines()
        require(len(audit) == 2, "stack audit")
        for line in audit:
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            require(int(fields["stack_bytes"]) <= int(fields["limit"]), "stack limit")
    test_identity = hashes(data["capture/candidate/causal-identity.sha256"])
    require(digest(data["execution/test_av16_device"]) ==
            test_identity["build/av16-causality-test2-20261214/test_av16_device"], "causal binary identity")
    require(digest(data["source/tests/dynamic/unit/test_av16_device.c"]) ==
            test_identity["tests/dynamic/unit/test_av16_device.c"], "causal source identity")
    log = data["capture/candidate/causality-console.txt"].decode()
    for boundary in (30, 31, 32, 63, 64, 127, 255, 510):
        require("causality row=%d PASS" % boundary in log, "causality")
    require("failed-call no-commit PASS" in log and "DECODER_BLOCK_RC=0" in log, "failure semantics")
    for label, marker in (("p16", b"av16_p16_hvx worst=1 failed=0"),
                          ("finalize", b"av16_finalize cases=6 failed=0")):
        require(marker in data["simulator/" + label + ".txt"], "simulator " + label)
    base = "capture/qk16-baseline5/"
    for scene in ("short", "long"):
        path = "capture/candidate/" + scene + "/"
        require(b"DECODER_BLOCK_RC=0" in data["capture/candidate/" + scene + "-console.txt"], "decode execution")
        decode_rows = list(csv.DictReader(io.StringIO(data[path + "steps.tsv"].decode()), delimiter="\t"))
        require(len([row for row in decode_rows if row["phase"] == "measured"]) ==
                (512 if scene == "short" else 128), "decode sample count")
        require(all(row["transport"] == row["status"] == "0" and row["ok"] == "1"
                    for row in decode_rows), "decode call envelope")
        tensors = ("y", "k", "v", "initial_k", "initial_v") if scene == "long" else ("y", "k", "v")
        for name in tensors:
            require(data[path + "rep0." + name + ".f32"] == old[base + scene + "/rep0." + name + ".f32"],
                    "decode mismatch " + scene + "/" + name)
    prefix = "capture/candidate/formal/"
    require(b"DECODER_BLOCK_RC=0" in data["capture/candidate/formal-console.txt"], "formal execution")
    rows = list(csv.DictReader(io.StringIO(data[prefix + "steps.tsv"].decode()), delimiter="\t"))
    measured = [r for r in rows if r["phase"] == "measured"]
    following = [r for r in rows if r["phase"] == "next"]
    require([int(r["rep"]) for r in measured] == list(range(6)) and
            [int(r["rep"]) for r in following] == list(range(6)), "sample count")
    for row in measured + following:
        require(row["transport"] == row["status"] == "0" and row["ok"] == "1" and row["workers"] == "4" and
                row["length"] == ("512" if row["phase"] == "measured" else "513"), "call envelope")
    for name in ("y", "k", "v", "next_y"):
        value = data[prefix + "rep0." + name + ".f32"]
        require(all(data[prefix + "rep%d.%s.f32" % (i, name)] == value for i in range(6)), "repeat " + name)
        if name != "y":
            require(value == old[base + "formal/rep0." + name + ".f32"], "KV/decode " + name)
    y = data[prefix + "rep0.y.f32"]
    require(data["capture/profile/profile/T512.y.f32"] == y, "profile output differs")
    cpu_err = accuracy(y, cpu)
    previous_err = accuracy(y, old["capture/hmx-opt5/formal/rep0.y.f32"])
    require(cpu_err[2] == previous_err[2] == 0, "accuracy threshold")
    wall = [(int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in measured[1:]]
    require(all(v > 0 for v in wall), "invalid wall")
    rows = list(csv.DictReader(io.StringIO(data["capture/profile/profile/attr.tsv"].decode()), delimiter="\t"))
    require(b"DECODER_BLOCK_RC=0" in data["capture/profile/profile-console.txt"], "profile execution")
    rows = [r for r in rows if r["case"] == "T512" and r["L"] == "0" and r["T"] == "512"]
    require([int(r["rep"]) for r in rows] == list(range(6)), "profile samples")
    rows = rows[1:]
    stages = ("qkv_prep", "qkv_linear", "bias_rope", "qk", "av", "o_quant", "av16_v_quant", "av16_v_pack", "av16_qk", "av16_worker_wall",
              "av16_softmax_workers", "av16_p16_workers", "av16_p_pack", "av16_hmx", "av16_restore",
              "av16_tail_workers", "av16_divide_workers", "av16_final_wall")
    for row in rows:
        require(sum(int(row[n]) for n in ("av16_v_quant", "av16_v_pack", "av16_qk", "av16_worker_wall")) <=
                int(row["qk"]), "QK nested overlap")
        require(sum(int(row[n]) for n in ("av16_p_pack", "av16_hmx", "av16_restore", "av16_final_wall")) <=
                int(row["av"]), "AV nested overlap")
    result = {name: statistics.median(int(row[name]) / 19200 for row in rows) for name in stages}
    result["attention_with_o"] = statistics.median(sum(int(row[k]) for k in ("qk", "softmax", "av", "o_quant")) /
                                                     19200 for row in rows)
    result["qkv_through_o_input"] = statistics.median(
        sum(int(row[k]) for k in ("qkv_linear", "bias_rope", "qk", "softmax", "av", "o_quant")) /
        19200 for row in rows)
    result["qkv_prep_through_o_input"] = statistics.median(
        sum(int(row[k]) for k in ("qkv_prep", "qkv_linear", "bias_rope", "qk", "softmax", "av", "o_quant")) /
        19200 for row in rows)
    result["profile_wall"] = statistics.median(int(row["host_ns"]) / 1e6 for row in rows)
    return {"wall_p50": statistics.median(wall), "wall_min": min(wall), "wall_max": max(wall),
            "cpu_relative_l2": cpu_err[0], "cpu_max_abs": cpu_err[1],
            "previous_relative_l2": previous_err[0], "previous_max_abs": previous_err[1], "profile": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate-sha256")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.reference, args.baseline, args.candidate_sha256),
                         indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, "AV16 P16 replay failed: %s\n" % exc)


if __name__ == "__main__":
    main()
