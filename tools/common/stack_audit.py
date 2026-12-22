"""Account for linked-image direct-call stack and explicit external budgets.

Sums the frames along the deepest direct-call chain from the FastRPC entry. A function containing an
indirect call, a recursive chain or a register-sized frame cannot be bounded and fails the audit.
Default exit status preserves the build's subtotal gate, not runtime acceptance.
External budgets are caller assumptions covering the entire external call subtree.
"""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import re
import argparse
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
SELF_CALL = re.compile(r"\bcall 0x[0-9a-f]+ <([^>+]+)>")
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
        body["calls"].update(SELF_CALL.findall(line))
        if UNBOUNDED.search(line):
            body["unbounded"].append(line.strip())
    return functions


def deepest(functions, name, seen=(), external_budgets=None, externals=None):
    plain = name[:-4] if name.endswith("@plt") else name
    name = plain if plain in functions else name
    if name in seen:
        raise ValueError("recursive call chain: " + " -> ".join((*seen, name)))
    plain = name[:-4] if name.endswith("@plt") else name
    body = functions.get(plain)
    if body is None:  # imported symbol, resolved outside this image
        if externals is not None:
            externals.add(plain)
        budget = (external_budgets or {}).get(plain)
        label = "unknown" if budget is None else f"budget={budget}"
        return budget or 0, [plain + f" (external:{label})"]
    if body["unbounded"]:
        raise ValueError(f"{name}: cannot bound stack: {body['unbounded'][0]}")
    below = max((deepest(functions, c, (*seen, name), external_budgets, externals)
                 for c in sorted(body["calls"])),
                default=(0, []))
    return body["frame"] + below[0], [f"{name}({body['frame']})", *below[1]]


def main(path, entry=ENTRY, limit=LIMIT, *, external_budgets=None,
         require_external_budgets=False):
    limit = int(limit)
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    budgets = external_budgets or {}
    for name, value in budgets.items():
        if not isinstance(name, str) or not name or name.endswith("@plt"):
            raise ValueError("external budget requires a plain symbol name")
        if type(value) is not int or value < 0:
            raise ValueError(f"{name}: budget must be a nonnegative integer")
    functions = parse(Path(path).read_text())
    if entry not in functions:
        raise ValueError(f"entry {entry} not found")
    externals = set()
    subtotal, chain = deepest(functions, entry, externals=externals)
    unused = budgets.keys() - externals
    if unused:
        raise ValueError("budget for unreachable/non-external symbol: " + ",".join(sorted(unused)))
    total, budget_chain = deepest(functions, entry, external_budgets=budgets)
    unknown = sorted(externals - budgets.keys())
    failed = total > limit
    print(f"stack_bytes={subtotal} limit={limit} chain={' -> '.join(chain)}")
    print(f"linked_image_subtotal_bytes={subtotal} "
          f"linked_image_status={'PASS' if subtotal <= limit else 'FAIL'}")
    print("external_symbols=" + (",".join(sorted(externals)) or "none"))
    print("unknown_external_symbols=" + (",".join(unknown) or "none"))
    print("external_budgets=" + (",".join(f"{n}={budgets[n]}" for n in sorted(budgets)) or "none"))
    print(f"accounted_stack_bytes={total} accounted_margin_bytes={limit - total} "
          f"budget_status={'FAIL' if failed else 'UNVERIFIED' if unknown else 'PASS'}")
    print("budget_chain=" + " -> ".join(budget_chain))
    print(f"status={'FAIL' if failed else 'UNVERIFIED' if externals else 'PASS'} "
          "scope=linked_image_direct_calls runtime_stack_status=UNVERIFIED")
    if unknown:
        print("note=unknown externals excluded from subtotal; exit 0 is not full-stack acceptance")
    elif budgets:
        print("note=external budgets are assumptions, not measured or verified bounds")
    return 1 if failed else 2 if unknown and require_external_budgets else 0


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("entry", nargs="?", default=ENTRY)
    parser.add_argument("limit", nargs="?", type=int, default=LIMIT)
    parser.add_argument("--external-budget", action="append", default=[], metavar="SYMBOL=BYTES",
                        help="assumed maximum additional stack for an external subtree; repeatable")
    parser.add_argument("--require-external-budgets", action="store_true",
                        help="exit 2 when any reachable external has no explicit budget")
    args = parser.parse_args(argv)
    budgets = {}
    for item in args.external_budget:
        name, separator, value = item.partition("=")
        if not separator or name in budgets:
            raise ValueError("invalid or duplicate external budget: " + item)
        budgets[name] = int(value, 0)
    return main(args.path, args.entry, args.limit, external_budgets=budgets,
                require_external_budgets=args.require_external_budgets)


if __name__ == "__main__":
    try:
        sys.exit(cli())
    except ValueError as error:
        sys.exit(f"stack audit failed: {error}")
