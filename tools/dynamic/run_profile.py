"""Run the segment attribution build on one explicitly selected device."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import re
import subprocess
import uuid
from pathlib import Path

from run_device import digest, write_call

CASES = ("T1-L0", "T128", "T512", "T1-L256", "T1-L3968")
OUTPUTS = {
    "profile": ["attr.tsv", *(f"{case}.y.f32" for case in CASES)],
}


def run(args):
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    from run_device import is_within
    if not is_within(out, root / "build"):
        raise ValueError("output directory must be inside build/")
    if args.transport <= 0:
        raise ValueError("an explicit positive transport ID is required")
    files = {
        "decoder_block_host": args.build / "decoder_block_host",
        "libqcs_decoder_block_skel.so": args.build / "libqcs_decoder_block_skel.so",
        **{name: args.inputs / name for name in
           ("weights.bin", "constants.bin", "hidden_short.f32", "hidden_long.f32")},
    }
    local = {name: digest(path) for name, path in files.items()}
    identity = (args.build / "build-identity.txt").read_text()
    if any(f"{local[n]}  {n}\n" not in identity for n in ("decoder_block_host", "libqcs_decoder_block_skel.so")):
        raise ValueError("device execution pair differs from the build identity")
    out.mkdir()
    (out / "inputs.sha256").write_text("".join(f"{h}  {n}\n" for n, h in local.items()))
    (out / "build-identity.txt").write_text(identity)
    remote = "/data/local/tmp/qcs_decoder_block_profile_" + uuid.uuid4().hex
    (out / "device-path.txt").write_text(f"transport {args.transport}\n{remote}\n")

    def call(*argv, check=True):
        return subprocess.run([args.adb, "-t", str(args.transport), *argv],
                              check=check, text=True, capture_output=True)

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
    call("shell", f"mkdir {remote} {remote}/attr")
    for name, path in files.items():
        write_call(out / f"push-{name}.txt", call("push", local_path(path), f"{remote}/{name}"))
    result = call("shell", f"cd {remote} && sha256sum " + " ".join(files))
    write_call(out / "device-inputs.sha256", result)
    if dict(reversed(line.split(maxsplit=1)) for line in result.stdout.splitlines()) != local:
        raise RuntimeError("device input hashes differ")
    call("shell", f"chmod 755 {remote}/decoder_block_host")
    result = call("shell", f"cd {remote}/attr && ADSP_LIBRARY_PATH={remote} timeout 1800 ../decoder_block_host; "
                           "rc=$?; echo DECODER_BLOCK_RC=$rc; exit $rc", check=False)
    write_call(out / "console.txt", result)
    pull = call("pull", f"{remote}/attr", local_path(out / "raw"), check=False)
    write_call(out / "pull.txt", pull)
    if pull.returncode or result.returncode or re.findall(r"^DECODER_BLOCK_RC=(\d+)$", result.stdout, re.M) != ["0"]:
        raise RuntimeError(f"failed device run or pull. Raw files retained at {remote}")
    for name in OUTPUTS[args.variant]:
        path = out / "raw" / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"missing or empty device output: {name}")
    (out / "completed.txt").write_text("profile\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe")
    parser.add_argument("--transport", type=int, required=True)
    parser.add_argument("--variant", choices=sorted(OUTPUTS), default="profile")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
