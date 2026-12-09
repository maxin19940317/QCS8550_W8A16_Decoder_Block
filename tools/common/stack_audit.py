"""Bound DSP stack use of a skel from its disassembly.

Sums the frames along the deepest direct-call chain from the FastRPC entry. A function containing an
indirect call, a recursive chain or a register-sized frame cannot be bounded and fails the audit.
"""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import re
import sys
from pathlib import Path

ENTRY = "qcs_decoder_block_skel_handle_invoke"
LIMIT = 8192
LABEL = re.compile(r"^[0-9a-f]+ <([^>]+)>:")
NUMBER = r"(0x[0-9a-f]+|\d+)"
FRAME = re.compile(r"allocframe\((?:r29,)?#" + NUMBER + r"\)|r29 = add\(r29,#-" + NUMBER + r"\)")
# Realigning the stack pointer can consume up to the alignment.
ALIGN = re.compile(r"r29 = and\(r29,#-" + NUMBER + r"\)")
CALL = re.compile(r"\b(?:call|jump) 0x[0-9a-f]+ <([^>+]+)>")
UNBOUNDED = re.compile(r"\bcallr\b|r29 = (?:sub|add)\(r29,r\d+\)")


def parse(text):
    functions, name = {}, None
    for line in text.splitlines():
        label = LABEL.match(line)
        if label:
            if not label[1].startswith("."):
                name = label[1]
                functions[name] = {"frame": 0, "calls": set(), "unbounded": []}
            continue
        if name is None:
            continue
        body = functions[name]
        for match in FRAME.finditer(line):
            # allocframe also saves the 8-byte FP:LR pair.
            body["frame"] += int(match[1], 0) + 8 if match[1] else int(match[2], 0)
        for match in ALIGN.finditer(line):
            body["frame"] += int(match[1], 0)
        body["calls"].update(t for t in CALL.findall(line) if t != name)
        if UNBOUNDED.search(line):
            body["unbounded"].append(line.strip())
    return functions


def deepest(functions, name, seen=()):
    plain = name[:-4] if name.endswith("@plt") else name
    name = plain if plain in functions else name
    if name in seen:
        raise ValueError("recursive call chain: " + " -> ".join((*seen, name)))
    plain = name[:-4] if name.endswith("@plt") else name
    body = functions.get(plain)
    if body is None:  # imported symbol, resolved outside this image
        return 0, [name + " (external)"]
    if body["unbounded"]:
        raise ValueError(f"{name}: cannot bound stack: {body['unbounded'][0]}")
    below = max((deepest(functions, c, (*seen, name)) for c in sorted(body["calls"])),
                default=(0, []))
    return body["frame"] + below[0], [f"{name}({body['frame']})", *below[1]]


def main(path, entry=ENTRY, limit=LIMIT):
    functions = parse(Path(path).read_text())
    if entry not in functions:
        raise ValueError(f"entry {entry} not found")
    total, chain = deepest(functions, entry)
    print(f"stack_bytes={total} limit={limit} chain={' -> '.join(chain)}")
    return 0 if total <= int(limit) else 1


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except ValueError as error:
        sys.exit(f"stack audit failed: {error}")
