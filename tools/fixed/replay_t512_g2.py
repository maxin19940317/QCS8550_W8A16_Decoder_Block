#!/usr/bin/env python3
"""Replay a cropped 128x32, one 64-row tile G2 microprobe evidence archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import statistics
import tarfile


SCOPE = "cropped 128x32, one 64-row tile G2 microprobe"
FIXTURE_IDENTITY = "source/fixed-t512-g2-cropped-fixture-identity.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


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


def measurements(report):
    lines = report.decode().splitlines()
    require(lines and lines[-1] == "FIXED_T512_G2_MICROPROBE status=0", "probe final status")
    require("scope=" + SCOPE in lines, "probe scope")
    measured = {}
    warmups = {}
    summaries = {}
    for line in lines:
        if line.startswith("arm="):
            fields = dict(field.split("=", 1) for field in line.split())
            arm = fields.get("arm")
            require(arm in ("A", "B"), "unknown arm")
            workers = 1 if arm == "A" else 4
            require(int(fields["workers"]) == workers, "worker count")
            require(fields["phase"] in ("warmup", "measured"), "sample phase")
            require(all(int(fields[name]) == 0 for name in ("sum_bad", "code_bad", "swiglu_bad")),
                    "sample numeric mismatch")
            require(int(fields["ticks"]) > 0, "non-positive sample ticks")
            if fields["phase"] == "measured":
                measured.setdefault(arm, []).append((int(fields["rep"]), int(fields["ticks"])))
            else:
                warmups.setdefault(arm, []).append((int(fields["rep"]), int(fields["ticks"])))
        elif line.startswith("FIXED_T512_G2_MICROPROBE arm="):
            fields = dict(field.split("=", 1) for field in line.split()[1:])
            arm = fields["arm"]
            require(arm in ("A", "B") and int(fields["status"]) == 0, "arm status")
            require(int(fields["checks_per_pass"]) == 32768 and int(fields["verified_passes"]) == 6 and
                    int(fields["measured_passes"]) == 5, "arm coverage")
            require(arm not in summaries, "duplicate arm summary")
            summaries[arm] = fields
    result = {}
    for arm, workers in (("A", 1), ("B", 4)):
        samples = measured.get(arm, [])
        require([rep for rep, _ in warmups.get(arm, [])] == [0], "warmup sample sequence " + arm)
        require([rep for rep, _ in samples] == list(range(5)), "measured sample sequence " + arm)
        require(arm in summaries and int(summaries[arm]["workers"]) == workers, "arm summary " + arm)
        ticks = [value for _, value in samples]
        result[arm] = {"workers": workers, "p50_ticks": int(statistics.median(ticks)),
                       "p50_ms": statistics.median(ticks) / 19200}
    return result


def report_result(data):
    result = measurements(data["execution/report.txt"])
    summary = data["execution/summary.tsv"].decode().splitlines()
    require(summary and summary[0] == "arm\tworkers\tp50_ticks\tp50_ms", "summary header")
    rows = {parts[0]: parts for parts in (line.split("\t") for line in summary[1:])}
    for arm in ("A", "B"):
        require(arm in rows and int(rows[arm][1]) == result[arm]["workers"] and
                int(rows[arm][2]) == result[arm]["p50_ticks"] and
                abs(float(rows[arm][3]) - result[arm]["p50_ms"]) < 0.000001, "summary differs " + arm)
    return result


def replay(archive, manifest_path, contract_path):
    data = read_archive(archive)
    manifest = parse_hashes(manifest_path.read_text())
    fixture_identity = data["fixture/identity.json"]
    require(digest(fixture_identity) == manifest.get(FIXTURE_IDENTITY), "fixture external identity mismatch")
    fixture = json.loads(fixture_identity)
    require(fixture.get("scope") == SCOPE, "fixture scope")
    products = fixture.get("products")
    require(isinstance(products, dict) and products, "fixture products")
    require(set(products) == {name[len("fixture/"):] for name in data if name.startswith("fixture/") and
                              name != "fixture/identity.json"}, "fixture product set")
    for name, expected in products.items():
        require(digest(data["fixture/" + name]) == expected, "fixture product mismatch: " + name)

    metadata = json.loads(data["metadata.json"])
    require(metadata.get("scope") == SCOPE and metadata.get("source_dirty") == "clean" and
            metadata.get("target") == "hexagonv73", "metadata contract")
    require(metadata.get("fixture_identity_sha256") == digest(fixture_identity), "metadata fixture identity")
    contract = json.loads(contract_path.read_text())["device"]
    require(data["identity/device.txt"].decode().splitlines() ==
            [contract[key] for key in ("product", "fingerprint", "arch")], "device identity")
    require(data["identity/serial.sha256"].decode().strip() == contract["serial_sha256"], "serial identity")
    soc = dict(line.split("=", 1) for line in data["identity/soc.txt"].decode().splitlines())
    require(soc.get("ro.soc.model") in ("QCS8550", "SM8550") and soc.get("ro.board.platform") == "kalama",
            "SoC identity")
    firmware_lines = data["identity/cdsp-firmware.txt"].decode().splitlines()
    firmware = dict(line.split("=", 1) for line in firmware_lines)
    required_firmware = ("ro.vendor.build.fingerprint", "ro.bootimage.build.fingerprint",
                         "gsm.version.baseband", "ro.build.version.incremental",
                         "ro.build.version.security_patch", "uname", "/sys/devices/soc0/soc_id",
                         "/sys/devices/soc0/machine", "/sys/devices/soc0/family", "firmware_listing")
    require(firmware.get("domain") == "cdsp:3" and firmware.get("target") == "hexagonv73" and
            firmware.get("collection_status") == "complete", "CDSP/firmware identity")
    require(all(firmware.get(name) and "unreadable" not in firmware[name].lower() and
                "permission denied" not in firmware[name].lower() for name in required_firmware),
            "CDSP/firmware identity unreadable")
    toolchain_version = data["identity/toolchain.txt"].decode()
    require("Hexagon" in toolchain_version and "19.0.07" in toolchain_version, "toolchain version")
    toolchain = parse_hashes(data["identity/toolchain.sha256"])
    require(toolchain.get("hexagon-clang.exe") == manifest.get("source/hexagon-clang-19.0.07.exe"),
            "hexagon-clang binary identity")
    require(toolchain.get("hexkl_micro.h") == manifest.get("source/hexkl-micro.h"),
            "HexKL header identity")
    require(toolchain.get("libhexkl_micro.a") == manifest.get("source/hexkl-micro-v73.a"),
            "HexKL binary identity")

    build = data["build/build-identity.txt"].decode().splitlines()
    require("source_commit " + metadata["source_commit"] in build and "source_dirty clean" in build and
            "scope " + SCOPE in build, "build identity")
    require(any("-mcpu=hexagonv73" in line and "FIXED_PREFILL_HMX_PROBE_CROP" in line for line in build),
            "build flags")
    for line in build:
        if "  " not in line:
            continue
        expected, name = line.split("  ", 1)
        if name.startswith(("tests/", "tools/", "src/")):
            require(digest(data["source/" + name]) == expected, "source identity: " + name)
    local = parse_hashes(data["identity/inputs.sha256"])
    require(local == parse_hashes(data["identity/device-inputs.sha256"]), "host/device input identity")
    require(digest(data["build/libfixed_t512_g2.so"]) == local.get("libfixed_t512_g2.so"), "probe binary identity")
    for name in products:
        require(local.get(name) == products[name], "device fixture identity: " + name)
    replay_source = data["source/tools/fixed/replay_t512_g2.py"]
    require(replay_source == Path(__file__).read_bytes(), "replay source differs")
    command = data["execution/command.txt"].decode().strip()
    require("run_main_on_hexagon 3 " in command, "CDSP execution domain")
    return {"scope": SCOPE, "source_commit": metadata["source_commit"],
            "archive_sha256": digest(archive.read_bytes()), "arms": report_result(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.sha256"))
    parser.add_argument("--contract", type=Path, default=Path("contracts/dynamic/acceptance.json"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.manifest, args.contract), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError, json.JSONDecodeError, tarfile.TarError) as exc:
        parser.exit(1, "T512 G2 evidence replay failed: {}\n".format(exc))


if __name__ == "__main__":
    main()
