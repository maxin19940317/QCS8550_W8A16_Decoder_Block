"""Verify and replay the fixed T512 stage-diagnostic evidence archives."""
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import tempfile
import types
from pathlib import Path

SYSMON_SHA = "39596b157a9c8ead2fce417076d1883f0811dcefd497727934c564e573f388ba"
REFERENCE_SHA = "6b95c3fc8436db43c8e118d1a9764680d612f2d1ad1d6fcdcb81def57f6a0ff4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksums(text):
    result = {}
    for line in text.splitlines():
        value, name = line.split(None, 1)
        require(name not in result, "duplicate checksum: " + name)
        result[name] = value
    return result


def archive(path):
    with tarfile.open(str(path), "r:gz") as tar:
        members = tar.getmembers()
        require(all(m.isfile() and not m.name.startswith("/") and ".." not in Path(m.name).parts
                    for m in members), "unsafe archive")
        require(len({m.name for m in members}) == len(members), "duplicate archive member")
        data = {m.name: tar.extractfile(m).read() for m in members}
    expected = checksums(data.pop("archive-manifest.sha256").decode())
    require(set(data) == set(expected), "archive member list mismatch")
    for name in data:
        require(digest(data[name]) == expected[name], "member checksum: " + name)
    return data


def load_module(name, data):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(data, name, "exec"), module.__dict__)
    return module


def replay(results_path, sysmon_path, reference_path, manifest_path):
    registered = checksums(manifest_path.read_text())
    for path in (results_path, reference_path):
        require(registered["source/" + path.name] == digest(path.read_bytes()),
                "unregistered or changed archive: " + path.name)
    require(digest(sysmon_path.read_bytes()) == SYSMON_SHA, "SysMon archive identity")
    results, sysmon, reference = archive(results_path), archive(sysmon_path), archive(reference_path)
    identity = results["build/build-identity.txt"]
    require(identity == results["run/build-identity.txt"], "run build identity")
    text = identity.decode()
    require("route qnn_aligned_fixed_a16_v1\n" in text, "wrong route")
    flags = re.findall(r"^(?:dsp_flags|host_flags) (.*)$", text, re.M)
    require(len(flags) == 2, "missing build flags")
    for line in flags:
        require("-DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE" in line.split(), "missing trace flag")
    recorded = checksums("\n".join(line for line in text.splitlines()
                                    if re.match(r"^[0-9a-f]{64}  ", line)))
    for name in ("decoder_block_host", "libqcs_decoder_block_skel.so", "disassembly.txt"):
        require(digest(results["build/" + name]) == recorded[name], "build artifact: " + name)
    marker = "/QCS8550_W8A16_Decoder_Block/"
    for name, value in recorded.items():
        if marker in name:
            relative = name.split(marker, 1)[1]
            require(digest(results["source/" + relative]) == value, "source: " + relative)
    local = checksums(results["run/inputs.sha256"].decode())
    require(local == checksums(results["run/device-inputs.sha256"].decode()), "device input hashes")
    for name, key in (("fixed_weights.bin", "fixed/fixed_weights.bin"),
                      ("fixed_t512.bin", "source/fixed-t512-profile-20261215.bin"),
                      ("hidden_short.f32", "hidden_short.f32"), ("hidden_next.f32", "hidden_next.f32")):
        require(local[name] == registered[key], "input: " + name)
    for name in ("decoder_block_host", "libqcs_decoder_block_skel.so"):
        require(local[name] == digest(results["build/" + name]), "device executable: " + name)
    require(results["run/serial.sha256"].decode().strip() ==
            "8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1", "device")
    require(results["run/transport.txt"].decode().strip() == "1", "transport")
    require(results["run/completed.txt"].decode().strip() == "formal prefill", "run completion")
    require(digest(reference["reference/identity.json"]) == REFERENCE_SHA, "reference identity")
    ref_identity = json.loads(reference["reference/identity.json"])
    for phase in ("prefill", "next"):
        for tensor in ("hidden_out", "k", "v"):
            key = phase + "." + tensor
            expected = reference["reference/" + key + ".u16"]
            require(digest(expected) == ref_identity["tensors"]["final." + key]["sha256"], "reference " + key)
            for rep in range(6):
                name = "run/prefill/raw/rep%d.%s.u16" % (rep, key)
                require(results[name] == expected, "output " + name)

    sample_module = load_module("summarize_t512_sysmon", results["source/tools/fixed/summarize_t512_sysmon.py"])
    stage_module = load_module("summarize_t512_memory_stages",
                               results["source/tools/fixed/summarize_t512_memory_stages.py"])
    steps = list(csv.DictReader(io.StringIO(results["run/prefill/raw/steps.tsv"].decode()), delimiter="\t"))
    trace = list(csv.DictReader(io.StringIO(results["run/prefill/raw/memory-stages.tsv"].decode()), delimiter="\t"))
    require(len(steps) == 12 and len(trace) == 192, "call or stage count")
    require({(int(row["rep"]), row["L"], row["T"]) for row in steps} ==
            {(rep, length, rows) for rep in range(6) for length, rows in (("0", "512"), ("512", "1"))},
            "duplicate or missing calls")
    for row in steps:
        phase = row["T"]
        require((row["L"], phase, row["length"]) in (("0", "512", "512"), ("512", "1", "513")),
                "call shape")
        require(tuple(row[key] for key in ("transport", "status", "magic", "backend", "workers", "ok")) ==
                ("0", "0", "1463239217", "2", "4", "1"), "call response")
    for row in trace:
        tile = int(row["tile"])
        if row["stage"] == "qk":
            expected = (114688, 57344 * (tile + 1), 458752 * (tile + 1))
        elif row["stage"] == "av":
            expected = (114688 * (tile + 1), 57344 * (tile + 1), 458752)
        else:
            expected = (0, 0, 0)
        require(tuple(int(row[key]) for key in ("activation_write", "weight_write", "readback")) == expected,
                "unexpected logical counts")
    with tempfile.TemporaryDirectory(dir="build") as directory:
        metrics = Path(directory) / "metrics.csv"
        metrics.write_bytes(sysmon["sysmon/post_processed_metrics.csv"])
        samples = sample_module.load_samples(metrics)
        before = sample_module.calibration(sysmon["clock-before.txt"].decode())
        after = sample_module.calibration(sysmon["clock-after.txt"].decode())
        stages = stage_module.summarize(samples, steps, trace, before, after)
        calls = sample_module.summarize(samples, steps, before, after)
    require(stages == json.loads(results["stage-summary.json"]), "stage summary mismatch")
    require(calls == json.loads(results["call-summary.json"]), "call summary mismatch")
    print("verified: 12 calls, 36 output tensors, 192 stages, logical counts and SysMon alignment")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: replay_t512_memory_stages.py RESULTS SYSMON REFERENCE MANIFEST")
    replay(*(Path(value) for value in sys.argv[1:]))
