#!/usr/bin/env python3
"""Recompute the QK16 T512 profile budgets from a registered diagnostic archive."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]

import argparse
import csv
import hashlib
import io
import json
import statistics
import tarfile
from pathlib import Path

from run_device import digest
from verify_bundle import manifest_group, manifest_inputs

ROOT = Path(__file__).resolve().parents[2]
QTIMER_TICKS_PER_MS = 19200
PROJECTION = ("qkv_linear", "o", "gate_up", "down")
PRE_POST = ("qkv_prep", "bias_rope", "ffn_prep", "swiglu", "down_quant", "o_quant", "down_residual")
ATTENTION = ("qk", "softmax", "av")
EXCLUSIVE = PROJECTION + PRE_POST + ATTENTION + ("commit",)
ATTENTION_MEASURED = ATTENTION + ("o_quant",)
ATTENTION_WITH_SHARED_QKV = ATTENTION_MEASURED + ("qkv_prep", "qkv_linear", "bias_rope")
REMAINDER_WITH_SHARED_QKV = tuple(name for name in PROJECTION + PRE_POST if name != "o_quant")
REMAINDER_WITHOUT_SHARED_QKV = tuple(
    name for name in REMAINDER_WITH_SHARED_QKV if name not in ("qkv_prep", "qkv_linear", "bias_rope"))


def _read(tar, name):
    member = tar.getmember(name)
    if not member.isfile():
        raise ValueError(f"{name}: not a regular file")
    return tar.extractfile(member).read()


def summarize_rows(rows, arm):
    selected = [r for r in rows if r["case"] == "T512" and r["L"] == "0" and r["T"] == "512"
                and int(r["arm"]) == arm and int(r["rep"]) > 0]
    reps = [int(r["rep"]) for r in selected]
    if len(reps) != 6 or sorted(reps) != list(range(1, 7)):
        raise ValueError("expected six distinct measured T512 repetitions")
    def segments(row, names):
        values = [int(row[name]) for name in names]
        if any(value < 0 for value in values):
            raise ValueError("negative segment time")
        return sum(values) / QTIMER_TICKS_PER_MS

    def med(names):
        return statistics.median(segments(row, names) for row in selected)

    wall = [int(r["host_ns"]) / 1e6 for r in selected]
    if any(value <= 0 for value in wall):
        raise ValueError("non-positive wall time")
    return {
        "samples": len(selected),
        "wall_p50_ms": statistics.median(wall),
        "attention_p50_ms": med(ATTENTION),
        "projection_p50_ms": med(PROJECTION),
        "pre_post_p50_ms": med(PRE_POST),
        "projection_and_pre_post_p50_ms": med(PROJECTION + PRE_POST),
        "projection_and_pre_post_excluding_o_quant_p50_ms": med(
            PROJECTION + tuple(name for name in PRE_POST if name != "o_quant")),
        "o_quant_p50_ms": med(("o_quant",)),
        "attention_plus_o_quant_p50_ms": med(ATTENTION + ("o_quant",)),
        "attention_measured_with_shared_qkv_p50_ms": med(ATTENTION_WITH_SHARED_QKV),
        "remainder_excluding_shared_qkv_p50_ms": med(REMAINDER_WITHOUT_SHARED_QKV),
        "non_attention_p50_ms": statistics.median(
            value - segments(row, ATTENTION) for value, row in zip(wall, selected)),
        "other_p50_ms": statistics.median(
            value - segments(row, EXCLUSIVE[:-1]) for value, row in zip(wall, selected)),
    }


def analyze(archive, arm):
    manifest = ROOT / "artifacts/manifest.sha256"
    if manifest_group(manifest, "source").get(archive.name) != digest(archive):
        raise ValueError("archive does not match the source manifest")
    with tarfile.open(archive, "r:gz") as tar:
        names = [member.name for member in tar.getmembers()]
        if len(set(names)) != len(names):
            raise ValueError("duplicate archive member")
        device = json.loads((ROOT / "contracts/dynamic/acceptance.json").read_text())["device"]
        if _read(tar, "capture/serial.sha256").decode().strip() != device["serial_sha256"]:
            raise ValueError("device serial hash mismatch")
        if _read(tar, "capture/device.txt").decode().splitlines() != [
                device[k] for k in ("product", "fingerprint", "arch")]:
            raise ValueError("device identity mismatch")
        inputs = dict(line.split("  ", 1)[::-1] for line in
                      _read(tar, "capture/inputs.sha256").decode().splitlines())
        device_inputs = dict(line.split("  ", 1)[::-1] for line in
                             _read(tar, "capture/device-inputs.sha256").decode().splitlines())
        if inputs != device_inputs or any(inputs.get(k) != v for k, v in manifest_inputs(manifest).items()):
            raise ValueError("device inputs differ from the manifest")
        identity = _read(tar, "capture/build-identity.txt").decode()
        if "-DDECODER_BLOCK_T512_QK16_AB" not in identity:
            raise ValueError("not a QK16 A/B build")
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
            actual = hashlib.sha256(_read(tar, "execution/" + name)).hexdigest()
            if actual != inputs.get(name) or f"{actual}  {name}" not in identity.splitlines():
                raise ValueError(f"{name}: build identity mismatch")
        if _read(tar, "capture/completed.txt") != b"profile\n":
            raise ValueError("profile did not complete")
        rows = list(csv.DictReader(io.StringIO(_read(tar, "capture/raw/attr.tsv").decode()), delimiter="\t"))
    return summarize_rows(rows, arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--arm", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.archive, args.arm), indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
