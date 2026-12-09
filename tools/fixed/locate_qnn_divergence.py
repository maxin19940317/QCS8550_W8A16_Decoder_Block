#!/usr/bin/env python3
"""Compare the reference with the archived boundary tensors, node by node and cascaded.

Node mode forces every earlier tensor to the QNN codes, so each count is that operation's own error.
Cascade mode runs freely and names the first boundary, in graph order, whose codes differ. Positions or
tensors without evidence are reported as EVIDENCE_MISSING, never replaced by another reference."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import json
import subprocess
from pathlib import Path

import qnn_evidence_data
import run_qnn_reference as runner
from run_device import digest, is_within

ROOT = runner.ROOT
CAPACITY_TENSORS = ("qk", "scaled_qk", "scaled_qk_nfc", "masked_qk", "masked_qk_ncf", "attention_probs",
                    "k_cat", "v_cat", "k_expand", "v_expand", "k_expand_converted_UFIXED_POINT_8",
                    "v_expand_converted_UFIXED_POINT_8")


def reference_name(name):
    return name.replace("_converted_UFIXED_POINT_8", "_converted")


def valid_layout(codes, shape, length, capacity):
    """Reorder a QNN tensor with a capacity axis into [group][valid row][element], dropping unused slots.

    The valid rows are the history 0..length-2 and the current token in the last slot."""
    slots = capacity + 1 if capacity + 1 in shape else 1
    if slots == 1:
        return list(codes)
    rows = list(range(length - 1)) + [capacity]
    axis = shape.index(slots)
    if len(shape) != 3:
        raise ValueError("unexpected rank")
    groups = shape[0]
    if axis == 2 and shape[1] == 1:  # [head][1][slot]
        return [codes[g * slots + r] for g in range(groups) for r in rows]
    if axis == 2:  # [group][element][slot]
        width = shape[1]
        return [codes[(g * width + e) * slots + r] for g in range(groups) for r in rows for e in range(width)]
    if axis == 1:  # [group][slot][element]
        width = shape[2]
        return [codes[(g * slots + r) * width + e] for g in range(groups) for r in rows for e in range(width)]
    raise ValueError("unexpected capacity axis")


def history(final, scene, position):
    """Device KV before this position, as reference rows."""
    result = {}
    for side in ("k", "v"):
        outputs = final.codes(scene, side + "_out")
        width = 128
        if scene == "short":
            result[side] = outputs[:position * width]
        else:
            result[side] = final.prefix_rows(side, runner.PREFIX_ROWS) + outputs[:(position - runner.PREFIX_ROWS) * width]
    return result


def positions_of(boundary):
    return sorted({t["scenario"] for t in boundary.metadata["tensors"]},
                  key=lambda s: (s.split("_")[0], int(s.split("_L")[1])))


def locate(inputs, final, boundary, output, policies):
    contract = json.loads(runner.CONTRACT.read_text())
    work = output / "work"
    work.mkdir(parents=True)
    binary = work / "qnn_fixed_ref"
    runner.compile_reference(binary)
    weights, constants = runner.evidence_model(final, work)
    # Specs live one directory below the weight files.
    weights = {name: ("../" + path, rows, width) for name, (path, rows, width) in weights.items()}
    rope_image = (inputs / "constants.bin").read_bytes()[-runner.ROPE_BYTES:]
    node_rows = ["position\tpolicy\ttensor\toperation\tmismatched\tcount\tmax_code_diff\tfirst_index\tmine\tqnn"]
    cascade_rows = ["position\tpolicy\tstatus\tlast_matching\tfirst_differing\tmismatched\tfirst_index\tmine\tqnn"]
    for label in positions_of(boundary):
        unit, position = label.split("_L")
        position = int(position)
        scene, capacity = ("short", 512) if unit == "P1" else ("long", 4096)
        graph = "l0" if position == 0 else "stateful"
        scenario = "short_l0" if position == 0 else scene + "_stateful"
        nodes = contract["graphs"][graph]["nodes"]
        directory = work / label
        force = directory / "force"
        force.mkdir(parents=True)
        (directory / "rope.f32").write_bytes(runner.evidence_rope(final, scene, rope_image))
        kv = directory / "kv"
        kv.mkdir()
        for side, rows in history(final, scene, position).items():
            (kv / (side + ".u16")).write_bytes(rows.tobytes())
        spec = runner.write_spec(directory, scenario, runner.DIMENSIONS, contract["graphs"][graph],
                                 dict(contract["activation_encodings"][scenario]["tensors"],
                                      **runner.bias_encodings(None, final)),
                                 contract["converted_kv"]["c{}".format(capacity)], weights, constants,
                                 final.epsilon())
        order = ["hidden_in"]
        for node in nodes:
            order.append(node["output"])
            if node["op"] == "GatherHeads":
                order.append(node["output"] + "_converted")
        operation = {n["output"]: n["op"] for n in nodes}
        operation.update({n["output"] + "_converted": "Convert" for n in nodes if n["op"] == "GatherHeads"})
        wanted = {}
        names = {reference_name(n): n for s, n in boundary.tensors if s == label}
        missing = [n for n in order if n not in names]
        for name in order:
            if name in names:
                entry = boundary.entry(label, names[name])
                codes = boundary.codes(label, names[name])
                if names[name] in CAPACITY_TENSORS and graph == "stateful":
                    codes = valid_layout(codes, entry["shape"], position + 1, capacity)
                wanted[name] = list(codes)
                (force / (name + ".i32")).write_bytes(array.array("i", wanted[name]).tobytes())
        for policy in policies:
            command = [str(binary), "--policy", policy, "--spec", str(spec), "--hidden",
                       str(inputs / "hidden_{}.f32".format(scene)), "--rope", str(directory / "rope.f32"),
                       "--first", str(position), "--steps", "1", "--kv-in", str(kv)]
            forced = directory / ("node-" + policy)
            subprocess.run(command + ["--out", str(forced), "--force", str(force)], check=True)
            compared = {}
            for line in (forced / "compare.tsv").read_text().splitlines()[1:]:
                name, mismatched, count, largest, first, mine, theirs = line.split("\t")
                compared[name] = int(mismatched)
                node_rows.append("\t".join((label, policy, name, operation.get(name, "Input"), mismatched, count,
                                            largest, first, mine, theirs)))
            node_rows += ["\t".join((label, policy, n, operation.get(n, "Input"), "EVIDENCE_MISSING", "-", "-",
                                     "-", "-", "-")) for n in missing]
            free = directory / ("cascade-" + policy)
            # The cascade starts from the QNN input codes only.
            start = directory / "start"
            if not start.exists():
                start.mkdir()
                (start / "hidden_in.i32").write_bytes((force / "hidden_in.i32").read_bytes())
            dumps = [x for n in order[1:] for x in ("--dump", n)]
            subprocess.run(command + ["--out", str(free), "--force", str(start)] + dumps, check=True)
            last, found = "hidden_in", None
            for name in order[1:]:
                if name not in wanted:
                    found = ("EVIDENCE_MISSING", last, name, "-", "-", "-", "-")
                    break
                mine = array.array("H", (free / (name + ".dump.u16")).read_bytes())
                differing = [i for i, (a, b) in enumerate(zip(mine, wanted[name])) if a != b]
                if len(mine) != len(wanted[name]):
                    raise ValueError("{}: shape differs".format(name))
                if differing:
                    i = differing[0]
                    found = ("DIVERGED", last, name, str(len(differing)), str(i), str(mine[i]), str(wanted[name][i]))
                    break
                last = name
            cascade_rows.append("\t".join((label, policy) + (found or ("MATCH", last, "-", "0", "-", "-", "-"))))
    (output / "nodes.tsv").write_text("\n".join(node_rows) + "\n")
    (output / "cascade.tsv").write_text("\n".join(cascade_rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "final_archive", "boundary_archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        if not is_within(output, ROOT / "build"):
            raise ValueError("output directory must be inside build/")
        output.mkdir()
        with qnn_evidence_data.opened(args.final_archive) as final, \
                qnn_evidence_data.opened(args.boundary_archive) as boundary:
            locate(args.inputs, final, boundary, output, runner.POLICIES)
            (output / "identity.tsv").write_text("final_archive\t{}\nboundary_archive\t{}\nreference\t{}\n".format(
                final.sha256, boundary.sha256, digest(ROOT / "tools/fixed/qnn_fixed/block.hpp")))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
