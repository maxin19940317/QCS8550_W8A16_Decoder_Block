#!/usr/bin/env python3
"""Run the fixed-route C block on the host and judge it against the archived QNN device outputs.

This qualifies the C arithmetic before any device run; it is not a device result. With --sim N the first N
steps of each scene also run on hexagon-sim and are compared with the host run and judged the same way."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
import subprocess
from pathlib import Path

import summarize
from run_device import digest, is_within
from run_qnn_reference import CONTRACT, PREFIX_ROWS
from verify_bundle import manifest_group, manifest_inputs

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("src/fixed/dsp/fixed_kernels.c", "src/fixed/dsp/fixed_block.c", "src/fixed/dsp/fixed_project.c",
           "src/fixed/dsp/fixed_attention.c",
           "tools/fixed/fixed_host.c")
SCENES = {"short": (512, 0, 512), "long": (4096, PREFIX_ROWS, 128)}
WIDTHS = {"hidden_out": 896, "k_out": 128, "v_out": 128}
TOOLS = Path("/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin")


def compile_host(binary, flags=()):
    subprocess.run(["gcc", "-std=gnu99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", *flags,
                    "-I", str(ROOT / "src" / "fixed" / "dsp"), "-I", str(ROOT / "src" / "common")] + [str(ROOT / s) for s in SOURCES] +
                   ["-lm", "-o", str(binary)], check=True)


def windows(path):
    return subprocess.run(["wslpath", "-w", str(path)], check=True, stdout=subprocess.PIPE,
                          universal_newlines=True).stdout.strip()


def compile_sim(binary):
    # The simulator build takes the HVX dot of the device, without its worker threads.
    subprocess.run([str(TOOLS / "hexagon-clang.exe"), "-mv73", "-mhvx", "-mhvx-length=128B", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fno-vectorize", "-fno-slp-vectorize", "-std=gnu99", "-Wall", "-Wextra", "-Werror",
                    "-I" + windows(ROOT / "src" / "fixed" / "dsp"), "-I" + windows(ROOT / "src" / "common")] + [windows(ROOT / s) for s in SOURCES + ("src/common/linear_hvx.c",)] +
                   ["-lm", "-o", windows(binary)], check=True)


def run_scene(command, args, run, scene, steps, convert=str):
    """Run `steps` calls of a scene with a driver and return its codes by tensor."""
    capacity, first, _ = SCENES[scene]
    data = (args.inputs / "hidden_{}.f32".format(scene)).read_bytes()
    # The long hidden file may be indexed by absolute position.
    start = first * 896 * 4 if len(data) > SCENES[scene][2] * 896 * 4 else 0
    (run / "hidden.f32").write_bytes(data[start:start + steps * 896 * 4])
    prefix = [convert(args.fixed_inputs / "fixed_prefix_{}.u16".format(s)) for s in "kv"] if first else ["-", "-"]
    subprocess.run(command + [convert(args.fixed_inputs / "fixed_weights.bin"),
                              convert(args.fixed_inputs / "fixed_c{}.bin".format(capacity)),
                              convert(run / "hidden.f32"), str(first), str(steps), *prefix, convert(run)], check=True)
    result = {}
    for tensor, width in WIDTHS.items():
        codes = array.array("H")
        codes.frombytes((run / ("hidden_out.u16" if tensor == "hidden_out" else tensor[0] + ".u16")).read_bytes())
        result[tensor] = codes if tensor == "hidden_out" else codes[first * width:]
        if len(result[tensor]) != steps * width:
            raise ValueError("{}: short {} output".format(scene, tensor))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "fixed_inputs", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sim", type=int, default=0, help="also run this many steps of each scene on hexagon-sim")
    args = parser.parse_args()
    import qnn_evidence_data
    output = args.output.resolve()
    if not is_within(output, ROOT / "build"):
        parser.error("output directory must be inside build/")
    manifest = ROOT / "artifacts" / "manifest.sha256"
    for directory, hashes in ((args.inputs, manifest_inputs(manifest)),
                              (args.fixed_inputs, manifest_group(manifest, "fixed"))):
        names = hashes if directory == args.fixed_inputs else ("hidden_short.f32", "hidden_long.f32")
        for name in names:
            if digest(directory / name) != hashes[name]:
                parser.exit(1, "input differs from the manifest: {}\n".format(name))
    output.mkdir()
    binary = output / "fixed_host"
    compile_host(binary)
    encodings = json.loads(CONTRACT.read_text())["activation_encodings"]
    limits = json.loads(summarize.FIXED_CONTRACT.read_text())["numeric"]["tensors"]
    rows = ["target\tscene\ttensor\tstatus\tmax_rel_l2\tmedian_rel_l2\tmax_abs\trejected_rows\tequal_codes\tcodes"
            "\tdiffering_from_host\tmax_code_diff_from_host"]
    passed_all = True
    if args.sim:
        compile_sim(output / "fixed_host.elf")
    with qnn_evidence_data.opened(args.archive) as evidence:
        for scene, (_, first, total) in SCENES.items():
            host = {}
            for target, steps in (("host", total), ("sim", min(args.sim, total))):
                if not steps:
                    continue
                run = output / (target + "-" + scene)
                run.mkdir()
                if target == "host":
                    mine = host = run_scene([str(binary)], args, run, scene, steps)
                else:
                    simulator = [str(TOOLS / "hexagon-sim.exe"), "-mv73", windows(output / "fixed_host.elf"), "--"]
                    mine = run_scene(simulator, args, run, scene, steps, windows)
                for tensor, width in WIDTHS.items():
                    codes = mine[tensor]
                    per_row = [encodings["short_l0" if scene == "short" and p == 0 else scene + "_stateful"]
                               ["tensors"][tensor] for p in range(first, first + steps)]
                    theirs = evidence.codes(scene, tensor)[:steps * width]
                    passed, worst, middle, largest, rejected = summarize.judge_fixed_numeric(
                        codes, theirs, per_row, width, limits[tensor])
                    passed_all &= passed
                    apart = [abs(a - b) for a, b in zip(codes, host[tensor]) if a != b]
                    rows.append("{}\t{}\t{}\t{}\t{:.4e}\t{:.4e}\t{:.4e}\t{}\t{}\t{}\t{}\t{}".format(
                        target, scene, tensor, "PASS" if passed else "FAIL", worst, middle, largest, rejected,
                        sum(a == b for a, b in zip(codes, theirs)), len(codes), len(apart), max(apart, default=0)))
    (output / "host.tsv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    if not passed_all:
        parser.exit(1, "fixed host check: FAIL\n")


if __name__ == "__main__":
    main()
