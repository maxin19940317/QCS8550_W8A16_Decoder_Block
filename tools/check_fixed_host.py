#!/usr/bin/env python3
"""Run the fixed-route C block on the host and judge it against the archived QNN device outputs.

This qualifies the C arithmetic before any device run; it is not a device result."""
import argparse
import array
import json
import subprocess
from pathlib import Path

import summarize
from run_device import digest, is_within
from run_qnn_reference import CONTRACT, PREFIX_ROWS
from verify_bundle import manifest_group, manifest_inputs

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("src/dsp/fixed/fixed_kernels.c", "src/dsp/fixed/fixed_block.c", "tools/fixed_host.c")
SCENES = {"short": (512, 0, 512), "long": (4096, PREFIX_ROWS, 128)}
WIDTHS = {"hidden_out": 896, "k_out": 128, "v_out": 128}


def compile_host(binary, flags=()):
    subprocess.run(["gcc", "-std=gnu99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", *flags,
                    "-I", str(ROOT / "src" / "dsp")] + [str(ROOT / s) for s in SOURCES] +
                   ["-lm", "-o", str(binary)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "fixed_inputs", "archive", "output"):
        parser.add_argument(name, type=Path)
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
    rows = ["scene\ttensor\tstatus\tmax_rel_l2\tmedian_rel_l2\tmax_abs\trejected_rows\tequal_codes\tcodes"]
    passed_all = True
    with qnn_evidence_data.opened(args.archive) as evidence:
        for scene, (capacity, first, steps) in SCENES.items():
            run = output / scene
            run.mkdir()
            data = (args.inputs / "hidden_{}.f32".format(scene)).read_bytes()
            # The long hidden file is indexed by absolute position.
            (run / "hidden.f32").write_bytes(data[first * 896 * 4 if len(data) > steps * 896 * 4 else 0:]
                                             [:steps * 896 * 4])
            prefix = [str(args.fixed_inputs / "fixed_prefix_{}.u16".format(s)) for s in "kv"] if first else ["-", "-"]
            subprocess.run([str(binary), str(args.fixed_inputs / "fixed_weights.bin"),
                            str(args.fixed_inputs / "fixed_c{}.bin".format(capacity)), str(run / "hidden.f32"),
                            str(first), str(steps), *prefix, str(run)], check=True)
            for tensor, width in WIDTHS.items():
                codes = array.array("H")
                codes.frombytes((run / ("hidden_out.u16" if tensor == "hidden_out" else tensor[0] + ".u16"))
                                .read_bytes())
                if tensor != "hidden_out":
                    codes = codes[first * width:]
                per_row = [encodings["short_l0" if scene == "short" and p == 0 else scene + "_stateful"]["tensors"]
                           [tensor] for p in range(first, first + steps)]
                theirs = evidence.codes(scene, tensor)
                passed, worst, middle, largest, rejected = summarize.judge_fixed_numeric(
                    codes, theirs, per_row, width, limits[tensor])
                passed_all &= passed
                rows.append("{}\t{}\t{}\t{:.4e}\t{:.4e}\t{:.4e}\t{}\t{}\t{}".format(
                    scene, tensor, "PASS" if passed else "FAIL", worst, middle, largest, rejected,
                    sum(a == b for a, b in zip(codes, theirs)), len(codes)))
    (output / "host.tsv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    if not passed_all:
        parser.exit(1, "fixed host check: FAIL\n")


if __name__ == "__main__":
    main()
