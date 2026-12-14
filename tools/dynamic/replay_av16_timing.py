#!/usr/bin/env python3
"""Verify AV16 attribution evidence and report nested diagnostic timings."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("av16_v_quant", "av16_v_pack", "av16_qk", "av16_worker_wall",
          "av16_softmax_workers", "av16_p16_workers", "av16_p_pack", "av16_hmx",
          "av16_restore", "av16_tail", "av16_divide")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashes(raw):
    result = {}
    for line in raw.decode().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in result, "duplicate hash entry")
        result[name] = sha
    return result


def summarize(rows, detailed):
    rows = [r for r in rows if r["case"] == "T512" and r["L"] == "0" and r["T"] == "512"]
    require([int(r["rep"]) for r in rows] == list(range(6)), "expected warmup plus five samples")
    rows = rows[1:]
    names = ("qk", "av", "o_quant") + (STAGES if detailed else ())
    require(all(int(r[name]) >= 0 for r in rows for name in names), "negative ticks")
    wall = [int(r["host_ns"]) / 1e6 for r in rows]
    require(all(v > 0 for v in wall), "invalid wall")
    result = {name: statistics.median(int(r[name]) / 19200 for r in rows) for name in names}
    result.update(wall_p50=statistics.median(wall), wall_min=min(wall), wall_max=max(wall))
    result["attention_with_o_quant"] = statistics.median(
        sum(int(r[k]) for k in ("qk", "softmax", "av", "o_quant")) / 19200 for r in rows)
    if detailed:
        for r in rows:
            require(sum(int(r[k]) for k in ("av16_v_quant", "av16_v_pack", "av16_qk",
                                            "av16_worker_wall")) <= int(r["qk"]), "QK nested overlap")
            require(sum(int(r[k]) for k in ("av16_p_pack", "av16_hmx", "av16_restore",
                                            "av16_tail", "av16_divide")) <= int(r["av"]), "AV nested overlap")
        result["qk_nested_total"] = statistics.median(
            sum(int(r[k]) for k in ("av16_v_quant", "av16_v_pack", "av16_qk",
                                     "av16_worker_wall")) / 19200 for r in rows)
        result["av_nested_total"] = statistics.median(
            sum(int(r[k]) for k in ("av16_p_pack", "av16_hmx", "av16_restore",
                                     "av16_tail", "av16_divide")) / 19200 for r in rows)
    return result


def replay(archive):
    manifest = hashes((ROOT / "artifacts/manifest.sha256").read_bytes())
    require(digest(archive.read_bytes()) == manifest.get("source/" + archive.name), "manifest mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        data = {}
        for member in tar:
            if member.isfile():
                require(member.name not in data, "duplicate archive member")
                data[member.name] = tar.extractfile(member).read()
    require(data["source/tools/dynamic/replay_av16_timing.py"] == Path(__file__).read_bytes(),
            "replay script differs from archived version")
    device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
    require(data["capture/device.txt"].decode().splitlines() ==
            [device[k] for k in ("product", "fingerprint", "arch")], "device identity")
    require(data["capture/serial.sha256"].decode().strip() == device["serial_sha256"], "serial identity")
    result = {}
    for arm in ("control", "profile"):
        capture = "capture/" + arm + "/"
        identity = data[capture + "build-identity.txt"].decode()
        build = "execution/" + arm + "/"
        require(identity == data[build + "build-identity.txt"].decode(), "identity mismatch")
        require(("-DDECODER_BLOCK_T512_AV16_TIMING" in identity) == (arm == "profile"), "timing flag")
        device_hash = hashes(data[capture + "device-inputs.sha256"])
        for filename in ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32"):
            require(device_hash[filename] == manifest[filename], "input identity")
        for filename in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            sha = digest(data[build + filename])
            require(device_hash[filename] == sha and sha + "  " + filename in identity.splitlines(), "binary identity")
        for line in identity.splitlines():
            if "  " not in line or "/QCS8550_W8A16_Decoder_Block/" not in line:
                continue
            sha, path = line.split("  ", 1)
            relative = path.split("/QCS8550_W8A16_Decoder_Block/", 1)[1]
            require(digest(data["source/" + relative]) == sha, "source identity " + relative)
        require(b"DECODER_BLOCK_RC=0" in data[capture + "console.txt"], "profile execution")
        audit = data[build + "stack-audit.txt"].decode().splitlines()
        require(len(audit) == 2, "stack audit")
        for line in audit:
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            require(int(fields["stack_bytes"]) <= int(fields["limit"]), "stack limit")
        rows = list(csv.DictReader(io.StringIO(data[capture + "raw/attr.tsv"].decode()), delimiter="\t"))
        result[arm] = summarize(rows, arm == "profile")
    require(data["capture/control/raw/T512.y.f32"] == data["capture/profile/raw/T512.y.f32"],
            "instrumentation changed output")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, "AV16 timing replay failed: %s\n" % exc)


if __name__ == "__main__":
    main()
