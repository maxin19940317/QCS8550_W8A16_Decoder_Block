#!/usr/bin/env python3
"""Replay full-shape fixed T512 G3 attention device evidence."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import statistics
import string
import tarfile


SCOPE = "full-shape fixed T512 G3 attention chain (8x64-row tiles)"
TIMING_SCOPE = ("production HMX QK -> scale/mask/reorder -> Softmax -> HMX AV, full 8 tiles; "
                "exact comparison and digest excluded")
FIXTURE_IDENTITY = "source/fixed-t512-g3-deterministic-identity.json"
COUNTS = {"qk_codes": 1838592, "score_codes": 1838592,
          "p16_codes": 1838592, "av_codes": 458752}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse_fields(line):
    result = {}
    for field in line.split():
        require("=" in field, "invalid report field")
        name, value = field.split("=", 1)
        require(name and name not in result, "duplicate report field: " + name)
        result[name] = value
    return result


def parse_hashes(data):
    result = {}
    text = data.decode() if isinstance(data, bytes) else data
    for line in text.splitlines():
        value, name = line.split(maxsplit=1)
        require(len(value) == 64 and name not in result, "invalid or duplicate SHA-256 entry")
        result[name] = value
    return result


def read_archive(path):
    data = {}
    with tarfile.open(path) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts,
                    "unsafe or non-file archive member")
            key = name.as_posix()
            require(key not in data, "duplicate archive member")
            data[key] = archive.extractfile(member).read()
    require("archive-manifest.sha256" in data, "missing archive manifest")
    listed = parse_hashes(data["archive-manifest.sha256"])
    payload = {name: value for name, value in data.items() if name != "archive-manifest.sha256"}
    require(set(listed) == set(payload), "archive manifest member set mismatch")
    for name, value in payload.items():
        require(digest(value) == listed[name], "archive member SHA-256 mismatch: " + name)
    return data


def measurements(report, candidate=False, candidate_wide=False):
    lines = report.decode().splitlines()
    require(lines and lines[0] == "scope=" + SCOPE, "probe scope")
    require(len(lines) > 1 and lines[1] == "timing_scope=" + TIMING_SCOPE, "timing scope")
    require(lines[-1] == "FIXED_T512_G3_ATTENTION status=0", "probe final status")
    measured = {}
    warmups = {}
    summaries = {}
    for line in lines[2:]:
        if line.startswith("arm="):
            fields = parse_fields(line)
            arm = fields.get("arm")
            require(arm in ("A", "B"), "unknown arm")
            workers = 1 if arm == "A" else 4
            require(int(fields.get("workers", 0)) == workers, "worker count")
            phase = fields.get("phase")
            require(phase in ("warmup", "measured"), "sample phase")
            require(int(fields.get("ticks", 0)) > 0, "non-positive sample ticks")
            require(len(fields.get("digest", "")) == 64, "sample digest")
            for name, count in COUNTS.items():
                require(int(fields.get(name, -1)) == count, "sample coverage: " + name)
            for name in ("qk_bad", "score_bad", "p16_bad", "av_bad"):
                require(int(fields.get(name, -1)) == 0, "sample numeric mismatch: " + name)
            lut_fields = ("av_batch_rows", "av_scalar_rows", "av_lut_hits", "av_lut_misses")
            if candidate:
                require(all(name in fields for name in lut_fields), "missing AV LUT statistics")
                batch, scalar, hits, misses = (int(fields[name]) for name in lut_fields)
                require(batch + scalar == 14336, "AV row coverage")
                require(hits + misses == batch * 32, "AV LUT code coverage")
                if candidate_wide:
                    require(int(fields.get("av_lut_half", 0)) == 32768,
                            "wide AV LUT range")
            else:
                require(not any(name in fields for name in lut_fields) and
                        "av_lut_half" not in fields, "unexpected AV LUT statistics")
            sample = (int(fields["rep"]), int(fields["ticks"]))
            (measured if phase == "measured" else warmups).setdefault(arm, []).append(sample)
        elif line.startswith("FIXED_T512_G3_ATTENTION arm="):
            fields = parse_fields(line.partition(" ")[2])
            arm = fields.get("arm")
            require(arm in ("A", "B") and int(fields.get("status", -1)) == 0, "arm status")
            require(int(fields.get("workers", 0)) == (1 if arm == "A" else 4), "arm workers")
            require(int(fields.get("verified_passes", 0)) == 6 and
                    int(fields.get("measured_passes", 0)) == 5, "arm coverage")
            require(arm not in summaries, "duplicate arm summary")
            summaries[arm] = fields
    result = {}
    for arm, workers in (("A", 1), ("B", 4)):
        require([rep for rep, _ in warmups.get(arm, [])] == [0], "warmup sequence " + arm)
        samples = measured.get(arm, [])
        require([rep for rep, _ in samples] == list(range(5)), "measured sequence " + arm)
        require(arm in summaries, "missing arm summary " + arm)
        ticks = [value for _, value in samples]
        result[arm] = {"workers": workers, "p50_ticks": int(statistics.median(ticks)),
                       "p50_ms": statistics.median(ticks) / 19200}
    return result


def report_result(data, candidate=False, candidate_wide=False):
    result = measurements(data["execution/report.txt"], candidate, candidate_wide)
    summary = data["execution/summary.tsv"].decode().splitlines()
    require(summary and summary[0] == "arm\tworkers\tp50_ticks\tp50_ms", "summary header")
    rows = {parts[0]: parts for parts in (line.split("\t") for line in summary[1:])}
    require(set(rows) == {"A", "B"}, "summary arm set")
    for arm in ("A", "B"):
        require(len(rows[arm]) == 4 and int(rows[arm][1]) == result[arm]["workers"] and
                int(rows[arm][2]) == result[arm]["p50_ticks"] and
                abs(float(rows[arm][3]) - result[arm]["p50_ms"]) < 0.000001,
                "summary differs " + arm)
    return result


def replay(archive, manifest_path, contract_path):
    data = read_archive(archive)
    manifest = parse_hashes(manifest_path.read_text())
    fixture_identity = data["fixture/identity.json"]
    require(digest(fixture_identity) == manifest.get(FIXTURE_IDENTITY),
            "fixture external identity mismatch")
    fixture = json.loads(fixture_identity)
    require(fixture.get("scope") == "manifest-bound deterministic fixed T512 G3 exact-code fixture",
            "fixture scope")
    products = fixture.get("products")
    fixture_members = {name[len("fixture/"):] for name in data
                       if name.startswith("fixture/") and name != "fixture/identity.json"}
    require(isinstance(products, dict) and set(products) == fixture_members, "fixture product set")
    for name, expected in products.items():
        require(digest(data["fixture/" + name]) == expected, "fixture product mismatch: " + name)

    metadata = json.loads(data["metadata.json"])
    require(metadata.get("scope") == SCOPE and metadata.get("timing_scope") == TIMING_SCOPE and
            metadata.get("source_dirty") in ("clean", "dirty") and metadata.get("target") == "hexagonv73",
            "metadata contract")
    require(metadata.get("fixture_identity_sha256") == digest(fixture_identity),
            "metadata fixture identity")
    contract = json.loads(contract_path.read_text())["device"]
    require(data["identity/device.txt"].decode().splitlines() ==
            [contract[key] for key in ("product", "fingerprint", "arch")], "device identity")
    require(data["identity/serial.sha256"].decode().strip() == contract["serial_sha256"],
            "serial identity")
    soc = dict(line.split("=", 1) for line in data["identity/soc.txt"].decode().splitlines())
    require(soc.get("ro.soc.model") in ("QCS8550", "SM8550") and
            soc.get("ro.board.platform") == "kalama", "SoC identity")
    firmware = dict(line.split("=", 1) for line in
                    data["identity/cdsp-firmware.txt"].decode().splitlines())
    required = ("ro.vendor.build.fingerprint", "ro.bootimage.build.fingerprint",
                "gsm.version.baseband", "ro.build.version.incremental",
                "ro.build.version.security_patch", "uname", "/sys/devices/soc0/soc_id",
                "/sys/devices/soc0/machine", "/sys/devices/soc0/family", "firmware_listing")
    require(firmware.get("domain") == "cdsp:3" and firmware.get("target") == "hexagonv73" and
            firmware.get("collection_status") == "complete" and
            all(firmware.get(name) and "unreadable" not in firmware[name].lower() and
                "permission denied" not in firmware[name].lower() for name in required),
            "CDSP/firmware identity")
    require("Hexagon" in data["identity/toolchain.txt"].decode() and
            "19.0.07" in data["identity/toolchain.txt"].decode(), "toolchain version")
    toolchain = parse_hashes(data["identity/toolchain.sha256"])
    for name, manifest_name in (("hexagon-clang.exe", "source/hexagon-clang-19.0.07.exe"),
                                ("hexkl_micro.h", "source/hexkl-micro.h"),
                                ("libhexkl_micro.a", "source/hexkl-micro-v73.a")):
        require(toolchain.get(name) == manifest.get(manifest_name), "toolchain identity: " + name)

    build = data["build/build-identity.txt"].decode().splitlines()
    require(len(metadata["source_commit"]) == 40 and
            all(c in string.hexdigits for c in metadata["source_commit"]), "source commit identity")
    require("source_commit " + metadata["source_commit"] in build and
            "source_dirty " + metadata["source_dirty"] in build and
            "scope " + SCOPE in build and "timing_scope " + TIMING_SCOPE in build and
            "arm_A_workers 1" in build and "arm_B_workers 4" in build, "build identity")
    dsp_flags = next((line for line in build if line.startswith("dsp_flags ")), "")
    candidate = "-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT" in dsp_flags
    candidate_wide = "-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE" in dsp_flags
    candidate_zp0 = "-DDECODER_BLOCK_FIXED_T512_AV_ZP0" in dsp_flags
    require(metadata.get("av_lut_wide", False) is candidate_wide,
            "wide AV LUT metadata differs from build flags")
    require(not candidate_wide or candidate, "wide AV LUT without base AV LUT")
    require(metadata.get("av_zp0", False) is candidate_zp0,
            "AV zero-offset metadata differs from build flags")
    require(not candidate_zp0 or candidate, "AV zero-offset without base AV LUT")
    if candidate:
        require("-DDECODER_BLOCK_FIXED_T512" in dsp_flags and
                "-DDECODER_BLOCK_FIXED_T512_AV_PREFIX" in dsp_flags and
                "-DFIXED_PREFILL_AV_LUT_STATS" in dsp_flags, "AV LUT build flags")
        if candidate_wide:
            require("-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE" in dsp_flags,
                    "wide AV LUT build flag")
    require(any("-mcpu=hexagonv73" in line and "-mhmx" in line and
                "FIXED_PREFILL_HMX_FAKE" not in line for line in build), "production build flags")
    arm_a = next((line for line in build if line.startswith("arm_A_flags ")), "")
    arm_b = next((line for line in build if line.startswith("arm_B_flags ")), "")
    require("-mcpu=hexagonv73" in arm_a and "-mhmx" in arm_a and
            "FIXED_THREADS" not in arm_a, "arm A build flags")
    require("-mcpu=hexagonv73" in arm_b and "-mhmx" in arm_b and
            "-DFIXED_THREADS" in arm_b, "arm B build flags")
    for line in build:
        if "  " not in line:
            continue
        expected, name = line.split("  ", 1)
        if name.startswith(("tests/", "tools/", "src/")):
            require(digest(data["source/" + name]) == expected, "source identity: " + name)
        elif name == "build/probe.c":
            require(digest(data[name]) == expected, "generated probe identity")
    local = parse_hashes(data["identity/inputs.sha256"])
    require(local == parse_hashes(data["identity/device-inputs.sha256"]),
            "host/device input identity")
    for arm in ("a", "b"):
        name = "libfixed_t512_g3_{}.so".format(arm)
        require(digest(data["build/" + name]) == local.get(name), "probe binary identity: " + arm)
    for name, expected in products.items():
        require(local.get(name) == expected, "device fixture identity: " + name)
    require(data["source/tools/fixed/replay_t512_g3.py"] == Path(__file__).read_bytes(),
            "replay source differs")
    command = data["execution/command.txt"].decode()
    require(command.count("run_main_on_hexagon 3 ") == 2, "CDSP execution commands")
    return {"scope": SCOPE, "timing_scope": TIMING_SCOPE,
            "source_commit": metadata["source_commit"],
            "archive_sha256": digest(archive.read_bytes()),
            "av_block_lut": candidate, "source_dirty": metadata["source_dirty"],
            "av_lut_wide": candidate_wide,
            "arms": report_result(data, candidate, candidate_wide)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.sha256"))
    parser.add_argument("--contract", type=Path, default=Path("contracts/dynamic/acceptance.json"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.manifest, args.contract), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError, json.JSONDecodeError, tarfile.TarError) as exc:
        parser.exit(1, "T512 G3 evidence replay failed: {}\n".format(exc))


if __name__ == "__main__":
    main()
