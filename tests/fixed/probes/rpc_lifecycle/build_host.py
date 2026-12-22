"""Build only the Android pthread client against an existing fixed T512 stub."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SDK = Path("/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0")
INPUTS = {"fixed_weights.bin": "fixed/fixed_weights.bin",
          "fixed_t512.bin": "source/fixed-t512-profile-20261215.bin",
          "hidden_short.f32": "hidden_short.f32"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preflight(build, inputs, root=ROOT):
    identity = (build / "build-identity.txt").read_text()
    fields, hashes = {}, {}
    for line in identity.splitlines():
        key, value = line.split(maxsplit=1)
        if re.fullmatch(r"[0-9a-f]{64}", key):
            require(value not in hashes, "duplicate identity hash: " + value)
            hashes[value] = key
        else:
            require(key not in fields, "duplicate identity field: " + key)
            fields[key] = value
    require(fields.get("route") == "qnn_aligned_fixed_a16_v1", "fixed route required")
    defines = [x for x in fields.get("host_flags", "").split() if x.startswith("-D")]
    for flag in defines:
        require(re.fullmatch(r"-D[A-Za-z_]\w*(=[A-Za-z0-9_]+)?", flag), "unsupported define: " + flag)
    require({x for x in defines if x.startswith("-DDECODER_BLOCK_")} ==
            {x for x in fields.get("dsp_flags", "").split() if x.startswith("-DDECODER_BLOCK_")},
            "host/DSP decoder flags differ")
    for flag in ("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512"):
        require(flag in defines and flag in fields.get("dsp_flags", "").split(), "missing paired flag: " + flag)
    require(not any("_DUMP" in flag for flag in defines), "diagnostic-stop dump builds are unsupported")
    for name in ("decoder_block_host", "libqcs_decoder_block_skel.so", "qcs_decoder_block_stub.c"):
        require(hashes.get(name) == digest(build / name), "build identity mismatch: " + name)
    # Pin the response ABI and the service being tested, not an unrelated current header/service.
    for name in ("src/common/decoder_block.h", "src/common/qcs_decoder_block.idl",
                 "src/fixed/rpc/service_fixed.c"):
        path = root / name
        require(hashes.get(str(path)) == digest(path), "current source differs from build: " + name)
    require((build / "qcs_decoder_block.h").is_file(), "generated header missing")
    for name in ("qcs_decoder_block.h", "qcs_decoder_block_stub.c"):
        require(re.search(r"\bqcs_decoder_block_release\b", (build / name).read_text()),
                "fixed-session release missing from generated interface: " + name)
    manifest = {}
    for line in (root / "artifacts/manifest.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in manifest, "duplicate manifest entry: " + name)
        manifest[name] = sha
    input_hashes = {name: digest(inputs / name) for name in INPUTS}
    for name, registered in INPUTS.items():
        require(manifest.get(registered) == input_hashes[name], "input is not manifest-bound: " + name)
    return defines, input_hashes


def windows(path):
    return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="existing main-provided build directory with identity/stub/skel")
    parser.add_argument("output", type=Path, help="new directory under build/")
    parser.add_argument("--inputs", type=Path, default=ROOT / "build/device-inputs")
    parser.add_argument("--check-only", action="store_true", help="read-only identity/input preflight")
    args = parser.parse_args()
    build, out, inputs = args.build.resolve(), args.output.resolve(), args.inputs.resolve()
    require(ROOT / "build" in out.parents and not out.exists(), "output must be new and under build/")
    defines, input_hashes = preflight(build, inputs)
    if args.check_only:
        print("host probe preflight: PASS (no build, no device)")
        return
    compiler = SDK / "tools/android-ndk-r25c/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe"
    library = SDK / "ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so"
    require(compiler.is_file() and library.is_file(), "NDK/FastRPC client library unavailable")
    pins = [HERE / "main.c", HERE / "rpc_errors.h", HERE / "build_host.py", HERE / "build.sh", ROOT / "src/common/decoder_block.h",
            ROOT / "src/common/qcs_decoder_block.idl", ROOT / "src/fixed/rpc/service_fixed.c",
            build / "qcs_decoder_block.h", build / "qcs_decoder_block_stub.c", build / "libqcs_decoder_block_skel.so",
            build / "build-identity.txt", ROOT / "artifacts/manifest.sha256", library, compiler]
    before = {str(p): digest(p) for p in pins}
    out.mkdir(parents=True)
    commands = []
    flags = ["--target=aarch64-linux-android26", "-O2", "-std=c11", "-pthread", "-ffp-contract=off", *defines,
             "-I" + windows(build), "-I" + windows(ROOT / "src/common"),
             "-isystem" + windows(SDK / "incs"), "-isystem" + windows(SDK / "incs/stddef")]
    for source, obj, warnings in ((HERE / "main.c", "probe.o", ["-Wall", "-Wextra", "-Werror"]),
                                  (build / "qcs_decoder_block_stub.c", "stub.o", ["-w"])):
        commands.append([str(compiler), *flags, *warnings, "-c", windows(source), "-o", windows(out / obj)])
    commands.append([str(compiler), "--target=aarch64-linux-android26", "-pthread",
                     windows(out / "probe.o"), windows(out / "stub.o"), windows(library), "-ldl", "-lm",
                     "-o", windows(out / "rpc_lifecycle_probe")])
    (out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    for command in commands:
        subprocess.run(command, check=True)
    # Detect concurrent edits instead of certifying an ABI assembled from different build snapshots.
    require(preflight(build, inputs) == (defines, input_hashes), "inputs/flags changed during build")
    require({str(p): digest(p) for p in pins} == before, "build dependencies changed during compilation")
    (out / "source").mkdir()
    for name in ("main.c", "rpc_errors.h", "build_host.py", "build.sh"):
        data = (HERE / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == before[str(HERE / name)], "probe source changed before snapshot")
        (out / "source" / name).write_bytes(data)
    (out / "source-build-identity.txt").write_bytes((build / "build-identity.txt").read_bytes())
    (out / "inputs.sha256").write_text("".join(f"{sha}  {name}\n" for name, sha in sorted(input_hashes.items())))
    before[str(out / "rpc_lifecycle_probe")] = digest(out / "rpc_lifecycle_probe")
    deployed = dict(input_hashes, rpc_lifecycle_probe=before[str(out / "rpc_lifecycle_probe")])
    deployed["libqcs_decoder_block_skel.so"] = before[str(build / "libqcs_decoder_block_skel.so")]
    (out / "deployment.sha256").write_text("".join(f"{sha}  {name}\n" for name, sha in sorted(deployed.items())))
    (out / "probe-identity.json").write_text(json.dumps({"scope": "host_rpc_lifecycle_probe_v1",
        "source_build": str(build), "defines": defines, "inputs": input_hashes,
        "files": before}, indent=2) + "\n")
    print(out / "rpc_lifecycle_probe")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit("host probe build failed: " + str(error))
