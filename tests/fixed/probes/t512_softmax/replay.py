"""Check G1 evidence and recompute full causal row equality and device wall timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import struct
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes(text):
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in text.splitlines())}


def replay(archive):
    manifest = hashes(Path("artifacts/manifest.sha256").read_text())
    require(sha256(archive.read_bytes()).hexdigest() == manifest["source/" + archive.name],
            "evidence archive SHA-256 mismatch")
    with tarfile.open(archive) as tar:
        data = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
    contract = json.loads(Path("contracts/dynamic/acceptance.json").read_text())["device"]
    require(data["device/serial.sha256"].decode().strip() == contract["serial_sha256"],
            "device serial identity mismatch")
    require(data["device/device.txt"].decode().splitlines() ==
            [contract[k] for k in ("product", "fingerprint", "arch")],
            "device identity mismatch")
    local = hashes(data["device/inputs.sha256"].decode())
    require(local == hashes(data["device/device-inputs.sha256"].decode()),
            "host and device input hashes differ")
    require(sha256(data["device/libg1softmax.so"]).hexdigest() == local["libg1softmax.so"],
            "probe library SHA-256 mismatch")
    for line in data["device/build-identity.txt"].decode().splitlines():
        if "  " not in line or "/QCS8550_W8A16_Decoder_Block/" not in line:
            continue
        digest, path = line.split("  ", 1)
        relative = path.split("/QCS8550_W8A16_Decoder_Block/", 1)[1]
        if not relative.startswith("build/"):
            require(sha256(data["sources/" + relative]).hexdigest() == digest,
                    "source SHA-256 mismatch: " + relative)
    metadata = json.loads(data["device/fixture-identity.json"])
    require(metadata["hidden_sha256"] == manifest["hidden_short.f32"],
            "hidden input identity mismatch")
    graph_archive = archive.with_name("q3-prefill-device-smoke-20261211.tar.gz")
    require(metadata["archive_sha256"] == manifest["qnn-evidence/" + graph_archive.name],
            "QNN graph archive manifest identity mismatch")
    require(sha256(graph_archive.read_bytes()).hexdigest() == metadata["archive_sha256"],
            "QNN graph archive SHA-256 mismatch")
    with tarfile.open(graph_archive) as trial:
        graph_identity = hashes(trial.extractfile("identity/prefill-build.txt").read().decode())
    require(all(graph_identity.get(n) == h for n, h in metadata["graph"].items()),
            "QNN graph identity mismatch")
    for key, path in (("generator_sha256", "tests/fixed/probes/t512_softmax/prepare.py"),
                      ("reference_sha256", "tools/fixed/run_qnn_prefill_candidate.py")):
        require(sha256(data["sources/" + path]).hexdigest() == metadata[key],
                "source identity mismatch: " + path)
    fixture = data["scores.bin"]
    fixture_hash = sha256(fixture).hexdigest()
    require(fixture_hash == metadata["fixture_sha256"], "fixture metadata SHA-256 mismatch")
    require(fixture_hash == local["scores.bin"], "fixture input SHA-256 mismatch")
    magic, entries, heads, rows = struct.unpack_from("<4sIII", fixture)
    require((magic, entries, heads, rows) == (b"Q3SM", metadata["entries"], 14, 512),
            "fixture header mismatch")
    require(len(fixture) == 16 + entries * 2 + heads * rows * rows * 4,
            "fixture size mismatch")
    expected = 16 + entries * 2 + heads * rows * rows * 2
    got = data["device/probability.u16"]
    offset = 0
    for row in range(heads * rows):
        start = expected + row * rows * 2
        size = (row % rows + 1) * 2
        require(got[offset:offset + size] == fixture[start:start + size],
                "probability code mismatch at causal row {}".format(row))
        offset += size
    require(offset == len(got), "probability output size mismatch")
    require(offset == 2 * metadata["visible_scores"], "visible probability count mismatch")

    report = data["device/report.txt"].decode().splitlines()
    require(report and report[-1] == "FIXED_T512_SOFTMAX status=0",
            "probe did not report successful completion")
    samples = {}
    for line in report:
        arm, *fields = line.split()
        if arm not in ("scalar", "hvx"):
            continue
        values = {k: int(v) for k, v in (item.split("=") for item in fields)}
        require(values["different"] == 0 and values["max_code"] == 0,
                "probe sample reports differing probability codes")
        samples.setdefault(arm, []).append((values["rep"], values["ticks"]))
    for arm in ("scalar", "hvx"):
        require([rep for rep, _ in samples.get(arm, [])] == list(range(6)),
                "probe samples are incomplete or out of order: " + arm)
        wall = [ticks / 19200 for _, ticks in samples[arm][1:]]
        print(arm, "ms p50/min/max", statistics.median(wall), min(wall), max(wall))
    print("probability codes equal to independent CPU reference:", offset // 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    replay(parser.parse_args().archive)
