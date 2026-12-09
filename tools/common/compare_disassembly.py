#!/usr/bin/env python3
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Mapping


LABEL = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
INSTRUCTION = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2}\s+){4}[0-9a-fA-F]{8}\s+(.*)$"
)
TARGET = re.compile(r"0x[0-9a-fA-F]+\s+<([^>]+)>")
LOOP_TARGET = re.compile(r"(loop[01]\()0x[0-9a-fA-F]+")
SYMBOL_RENAMES = (
    ("qcs_w8b1", "qcs_decoder_block"),
    ("b1_", "decoder_block_"),
    ("dot_p3", "decoder_linear_dot"),
    ("p3_prefetch", "decoder_linear_prefetch"),
    ("p_amax", "decoder_quant_amax"),
    ("p_qnt_q2", "decoder_quantize_values"),
    ("p_qnt_q1", "decoder_quantize_values_hvx"),
    ("p_qnt_round", "decoder_quantize_round"),
    ("p_tail", "decoder_scale_output"),
)


def rename_symbol(value: str) -> str:
    for old, new in SYMBOL_RENAMES:
        value = value.replace(old, new)
    return value


def normalize_instruction(value: str) -> str:
    def target(match):
        return "<{}>".format(rename_symbol(match.group(1)))

    value = TARGET.sub(target, value)
    value = LOOP_TARGET.sub(r"\1<address>", value)
    for old, new in SYMBOL_RENAMES:
        value = value.replace(old, new)
    return " ".join(value.split())


def parse(path: Path) -> Dict[str, List[str]]:
    functions = {}  # type: Dict[str, List[str]]
    current = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        label = LABEL.match(line)
        if label:
            current = label.group(1)
            functions[current] = []
            continue
        if current is None:
            continue
        instruction = INSTRUCTION.match(line)
        if instruction:
            functions[current].append(normalize_instruction(instruction.group(1)))
    return functions


def compare(old: Mapping[str, List[str]], new: Mapping[str, List[str]],
            function_map: Mapping[str, str]) -> List[str]:
    differences = []
    for old_name, new_name in function_map.items():
        if old_name not in old:
            differences.append("missing legacy function: {}".format(old_name))
            continue
        if new_name not in new:
            differences.append("missing new function: {}".format(new_name))
            continue
        if old[old_name] != new[new_name]:
            detail = "length {} != {}".format(len(old[old_name]), len(new[new_name]))
            for index, (left, right) in enumerate(zip(old[old_name], new[new_name])):
                if left != right:
                    detail = "instruction {}: {!r} != {!r}".format(index, left, right)
                    break
            differences.append("instruction mismatch: {} -> {} ({})".format(old_name, new_name, detail))
    return differences


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("legacy", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--function", action="append", default=[])
    args = parser.parse_args()
    mapping = {}
    for item in args.function:
        if "=" not in item:
            parser.error("--function must be OLD=NEW")
        old, new = item.split("=", 1)
        mapping[old] = new
    if not mapping:
        parser.error("at least one --function is required")
    differences = compare(parse(args.legacy), parse(args.current), mapping)
    if differences:
        for difference in differences:
            print("ERROR: " + difference)
        return 1
    print("disassembly comparison: PASS ({} functions)".format(len(mapping)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
