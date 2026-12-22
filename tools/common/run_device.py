"""Run the decoder block smoke or formal protocol on one explicitly selected device."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import hashlib
import re
import subprocess
import uuid
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def is_within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


FIXED_ROUTE = "qnn_aligned_fixed_a16_v1"


def route_of(build_identity):
    """The route a build identity names; builds that predate the field are dynamic."""
    found = re.findall(r"^route (\S+)$", build_identity, re.M)
    return found[0] if len(found) == 1 else "dynamic_a16_v1"


def build_switch(build_identity, switch):
    fields = re.findall(r"^(?:dsp_flags|host_flags) (.*)$", build_identity, re.M)
    return len(fields) == 2 and all(switch in field.split() for field in fields)


def write_call(path, result):
    path.write_text(result.stdout + result.stderr)


# Temperatures and CPU frequency policy are recorded as evidence and are not judged.
ENVIRONMENT = (
    "date -u; for z in /sys/class/thermal/thermal_zone*; do "
    "echo $z $(cat $z/type 2>/dev/null) $(cat $z/temp 2>/dev/null); done; "
    "for p in /sys/devices/system/cpu/cpufreq/policy*; do "
    "echo $p $(cat $p/scaling_governor $p/scaling_cur_freq $p/scaling_min_freq $p/scaling_max_freq 2>/dev/null); done"
)


def run(args):
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    if not is_within(out, root / "build"):
        raise ValueError("output directory must be inside build/")
    if args.transport <= 0:
        raise ValueError("an explicit positive transport ID is required")
    identity = (args.build / "build-identity.txt").read_text()
    fixed = route_of(identity) == FIXED_ROUTE
    if fixed != (args.fixed_inputs is not None):
        raise ValueError("--fixed-inputs is required by the fixed route and only by it")
    scenes = tuple(args.scenes) if args.scenes else (("short", "long") if fixed else ("short", "long", "prefill"))
    if len(set(scenes)) != len(scenes):
        raise ValueError("scenes must not contain duplicates")
    if fixed:
        if "prefill" in scenes and not build_switch(identity, "-DDECODER_BLOCK_FIXED_T512"):
            raise ValueError("fixed prefill requires a DECODER_BLOCK_FIXED_T512 build identity")
        inputs = {"fixed_weights.bin": args.fixed_inputs / "fixed_weights.bin"}
        if "short" in scenes:
            inputs.update({"hidden_short.f32": args.inputs / "hidden_short.f32",
                           "fixed_c512.bin": args.fixed_inputs / "fixed_c512.bin"})
        if "long" in scenes:
            inputs.update({"hidden_long.f32": args.inputs / "hidden_long.f32",
                           "fixed_c4096.bin": args.fixed_inputs / "fixed_c4096.bin",
                           "fixed_prefix_k.u16": args.fixed_inputs / "fixed_prefix_k.u16",
                           "fixed_prefix_v.u16": args.fixed_inputs / "fixed_prefix_v.u16"})
        if "prefill" in scenes:
            inputs.update({"hidden_short.f32": args.inputs / "hidden_short.f32",
                           "hidden_next.f32": args.inputs / "hidden_next.f32",
                           "fixed_t512.bin": args.fixed_inputs / "fixed_t512.bin"})
    else:
        inputs = {name: args.inputs / name for name in
                  ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32")}
    files = {
        "decoder_block_host": args.build / "decoder_block_host",
        "libqcs_decoder_block_skel.so": args.build / "libqcs_decoder_block_skel.so",
        **inputs,
    }
    local = {name: digest(path) for name, path in files.items()}
    build_hash = dict(reversed(line.split(maxsplit=1))
                      for line in (args.build / "build-identity.txt").read_text().splitlines()
                      if re.match(r"^[0-9a-f]{64}  ", line))
    if any(build_hash.get(name) != local[name] for name in ("decoder_block_host", "libqcs_decoder_block_skel.so")):
        raise ValueError("device execution pair differs from the build identity")
    out.mkdir()
    (out / "inputs.sha256").write_text("".join(f"{h}  {n}\n" for n, h in local.items()))
    (out / "build-identity.txt").write_bytes((args.build / "build-identity.txt").read_bytes())
    adb = [args.adb, "-t", str(args.transport)]
    (out / "transport.txt").write_text(str(args.transport) + "\n")
    remote = "/data/local/tmp/qcs_decoder_block_" + uuid.uuid4().hex
    (out / "device-path.txt").write_text(remote + "\n")

    def call(*argv, check=True):
        return subprocess.run([*adb, *argv], check=check, text=True, capture_output=True)

    def local_path(path):
        path = str(path.resolve())
        if args.adb.lower().endswith(".exe"):
            return subprocess.check_output(["wslpath", "-w", path], text=True).strip()
        return path

    props = call("shell", "getprop ro.product.device; getprop ro.build.fingerprint; uname -m")
    write_call(out / "device.txt", props)
    lines = props.stdout.splitlines()
    if len(lines) != 3 or lines[0] != "kalama" or lines[2] != "aarch64":
        raise ValueError("selected device is not the expected kalama")
    # Only the hash of the serial number is archived.
    serial = call("get-serialno").stdout.strip()
    if not serial or serial == "unknown":
        raise ValueError("selected device reports no serial number")
    (out / "serial.sha256").write_text(hashlib.sha256(serial.encode()).hexdigest() + "\n")
    call("shell", f"mkdir {remote}")
    for name, path in files.items():
        result = call("push", local_path(path), f"{remote}/{name}")
        write_call(out / f"push-{name}.txt", result)
    result = call("shell", f"cd {remote} && sha256sum " + " ".join(files))
    write_call(out / "device-inputs.sha256", result)
    device = dict(reversed(line.split(maxsplit=1)) for line in result.stdout.splitlines())
    if device != local:
        raise RuntimeError("device input hashes differ")
    call("shell", f"chmod 755 {remote}/decoder_block_host")

    def record_environment(name):
        result = call("shell", ENVIRONMENT, check=False)
        (out / name).write_text(f"{result.stdout}{result.stderr}\nDECODER_BLOCK_ENV_RC={result.returncode}\n")

    record_environment("env-before.txt")

    for scene in scenes:
        folder = out / scene
        folder.mkdir()
        call("shell", f"mkdir {remote}/{scene}")
        cmd = (f"cd {remote}/{scene} && ADSP_LIBRARY_PATH={remote} "
               f"timeout {3600 if fixed else 1800} ../decoder_block_host {scene} {args.mode}; "
               "rc=$?; echo DECODER_BLOCK_RC=$rc; exit $rc")
        (folder / "command.txt").write_text(cmd + "\n")
        result = call("shell", cmd, check=False)
        write_call(folder / "console.txt", result)
        pull = call("pull", f"{remote}/{scene}", local_path(folder / "raw"), check=False)
        write_call(folder / "pull.txt", pull)
        markers = re.findall(r"^DECODER_BLOCK_RC=(\d+)$", result.stdout, re.M)
        if pull.returncode or result.returncode or markers != ["0"]:
            raise RuntimeError(f"{scene}: failed device run or pull. Raw files retained at {remote}")
        raw = folder / "raw"
        required = ["steps.tsv"]
        if fixed and scene == "prefill" and build_switch(identity, "-DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE"):
            required.append("memory-stages.tsv")
        for rep in range(1 if args.mode == "smoke" else 6):
            if fixed:
                if scene == "prefill":
                    required.extend(f"rep{rep}.{prefix}.{x}.u16" for prefix in ("prefill", "next")
                                    for x in ("hidden_out", "k", "v"))
                else:
                    required.extend(f"rep{rep}.{x}.u16" for x in ("hidden_out", "k", "v"))
                continue
            required.extend(f"rep{rep}.{x}.f32" for x in ("y", "k", "v"))
            if scene == "prefill":
                required.append(f"rep{rep}.next_y.f32")
        if scene == "long" and not fixed:
            required.extend(["rep0.initial_k.f32", "rep0.initial_v.f32"])
        if any(not (raw / name).is_file() or (raw / name).stat().st_size == 0 for name in required):
            raise RuntimeError(f"{scene}: missing or empty device output")
    record_environment("env-after.txt")
    cleanup = call("shell", f"rm -rf {remote}", check=False)
    write_call(out / "cleanup.txt", cleanup)
    if cleanup.returncode:
        raise RuntimeError("device output was collected but remote cleanup failed")
    (out / "completed.txt").write_text(f"{args.mode} {' '.join(scenes)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe")
    parser.add_argument("--transport", type=int, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--fixed-inputs", type=Path, help="images of the fixed route")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--scenes", nargs="+", choices=("short", "long", "prefill"))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
