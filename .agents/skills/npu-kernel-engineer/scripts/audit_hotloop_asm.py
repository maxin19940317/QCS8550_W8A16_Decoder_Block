#!/usr/bin/env python3
"""Static Hexagon v73 disassembly efficiency auditor (register residency, spills, VLIW density, hw loops)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LABEL_RE = re.compile(r"^([0-9a-f]+)\s+<([^>]+)>:")
INST_RE = re.compile(r"^\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+){4}[0-9a-f]{8}\s+(.*)$")
LOOP_START_RE = re.compile(r"\bloop([01])\((0x[0-9a-f]+),")
CALL_RE = re.compile(r"\bcall\s+0x[0-9a-f]+\s+<([^>+]+)>")
CALLR_RE = re.compile(r"\bcallr\b")
HVX_STACK_STORE_RE = re.compile(r"\bvmemu?\((?:r29|r30)\b[^)]*\)\s*=")
HVX_STACK_LOAD_RE = re.compile(r"=\s*vmemu?\((?:r29|r30)\b[^)]*\)")
SCALAR_STACK_STORE_RE = re.compile(r"\bmem(?:d|w|h|b)\((?:r29|r30)\b[^)]*\)\s*=")
SCALAR_STACK_LOAD_RE = re.compile(r"=\s*mem(?:d|w|uh|h|ub|b)\((?:r29|r30)\b[^)]*\)")
VREG_PAIR_RE = re.compile(r"\bv(\d+):(\d+)\b")
VREG_SINGLE_RE = re.compile(r"\bv(\d+)\b")


def _extract_vregs(text: str) -> set[int]:
    regs: set[int] = set()
    for hi_s, lo_s in VREG_PAIR_RE.findall(text):
        hi, lo = int(hi_s), int(lo_s)
        if 0 <= lo <= 31 and 0 <= hi <= 31:
            regs.add(lo)
            regs.add(hi)
    for r_s in VREG_SINGLE_RE.findall(text):
        r = int(r_s)
        if 0 <= r <= 31:
            regs.add(r)
    return regs


def _parse_functions(text: str) -> dict[str, list[dict]]:
    """Parse Hexagon objdump disassembly into per-function packet lists."""
    functions: dict[str, list[dict]] = {}
    cur_fn: str | None = None
    cur_pkt: dict | None = None

    for line in text.splitlines():
        m_lbl = LABEL_RE.match(line)
        if m_lbl:
            name = m_lbl.group(2)
            if not name.startswith("."):
                cur_fn = name
                functions.setdefault(cur_fn, [])
                cur_pkt = None
            continue
        if cur_fn is None:
            continue
        m_inst = INST_RE.match(line)
        if not m_inst:
            continue
        addr = int(m_inst.group(1), 16)
        body = m_inst.group(2).strip()

        starts_pkt = body.startswith("{")
        if starts_pkt:
            body = body[1:].strip()

        endloop0 = ":endloop0" in body or ":endloop01" in body
        endloop1 = ":endloop1" in body or ":endloop01" in body
        ends_pkt = "}" in body
        if ends_pkt:
            body = body.split("}", 1)[0].strip()

        if cur_pkt is None or starts_pkt:
            cur_pkt = {
                "start_addr": addr,
                "end_addr": addr,
                "lines": [],
                "endloop0": False,
                "endloop1": False,
            }
            functions[cur_fn].append(cur_pkt)

        cur_pkt["end_addr"] = addr
        if body:
            cur_pkt["lines"].append(body)
        if endloop0:
            cur_pkt["endloop0"] = True
        if endloop1:
            cur_pkt["endloop1"] = True
        if ends_pkt:
            cur_pkt = None

    return functions


def _summarize_packets(pkts: list[dict]) -> dict:
    inst_count = 0
    vregs: set[int] = set()
    hvx_stores = 0
    hvx_loads = 0
    scalar_stores = 0
    scalar_loads = 0
    calls: list[str] = []

    for pkt in pkts:
        for raw in pkt["lines"]:
            # Compound/duplex instructions on one line are separated by ';'
            sub_insts = [s.strip() for s in raw.split(";") if s.strip()]
            inst_count += len(sub_insts)
            for s in sub_insts:
                vregs.update(_extract_vregs(s))
                if HVX_STACK_STORE_RE.search(s):
                    hvx_stores += 1
                if HVX_STACK_LOAD_RE.search(s):
                    hvx_loads += 1
                if SCALAR_STACK_STORE_RE.search(s):
                    scalar_stores += 1
                if SCALAR_STACK_LOAD_RE.search(s):
                    scalar_loads += 1
                for callee in CALL_RE.findall(s):
                    calls.append(callee)
                if CALLR_RE.search(s):
                    calls.append("<indirect:callr>")

    pkt_count = len(pkts)
    return {
        "packets": pkt_count,
        "instructions": inst_count,
        "inst_per_packet": round(inst_count / pkt_count, 2) if pkt_count else 0.0,
        "hvx_vec_regs_used": len(vregs),
        "hvx_stack_stores": hvx_stores,
        "hvx_stack_loads": hvx_loads,
        "hvx_stack_spills": hvx_stores + hvx_loads,
        "scalar_stack_stores": scalar_stores,
        "scalar_stack_loads": scalar_loads,
        "scalar_stack_spills": scalar_stores + scalar_loads,
        "call_count": len(calls),
        "unique_calls": sorted(set(calls)),
    }


def _extract_hw_loops(pkts: list[dict]) -> list[dict]:
    addr_to_idx = {pkt["start_addr"]: idx for idx, pkt in enumerate(pkts)}
    loops: list[dict] = []
    seen: set[tuple[int, int, str]] = set()

    for idx, pkt in enumerate(pkts):
        for raw in pkt["lines"]:
            for loop_id, target_hex in LOOP_START_RE.findall(raw):
                target = int(target_hex, 16)
                start_idx = addr_to_idx.get(target)
                if start_idx is None:
                    continue
                end_flag = "endloop0" if loop_id == "0" else "endloop1"
                end_idx = None
                for j in range(start_idx, len(pkts)):
                    if pkts[j][end_flag]:
                        end_idx = j
                        break
                if end_idx is None:
                    continue
                key = (pkts[start_idx]["start_addr"], pkts[end_idx]["end_addr"], loop_id)
                if key in seen:
                    continue
                seen.add(key)
                summary = _summarize_packets(pkts[start_idx : end_idx + 1])
                summary["loop"] = f"loop{loop_id}"
                summary["start_addr"] = hex(pkts[start_idx]["start_addr"])
                summary["end_addr"] = hex(pkts[end_idx]["end_addr"])
                loops.append(summary)
    return loops


def audit_disassembly(
    text: str,
    func_patterns: list[str] | None = None,
    top_n: int = 20,
) -> dict:
    functions = _parse_functions(text)
    total_packets = sum(len(pkts) for pkts in functions.values())
    missing_patterns: list[str] = []
    if func_patterns:
        selected_set: list[str] = []
        for pat in func_patterns:
            rx = re.compile(pat)
            hits = [fn for fn in functions if rx.search(fn)]
            if not hits:
                missing_patterns.append(pat)
            for fn in hits:
                if fn not in selected_set:
                    selected_set.append(fn)
        selected = selected_set
    else:
        selected = list(functions.keys())

    results = []
    for fn in selected:
        pkts = functions[fn]
        summary = _summarize_packets(pkts)
        summary["function"] = fn
        summary["hw_loops"] = _extract_hw_loops(pkts)
        summary["hw_loop_hvx_spills"] = sum(lp["hvx_stack_spills"] for lp in summary["hw_loops"])
        # R16-P2-02: Deduplicate HVX spills across nested hardware loops by packet address.
        loop_pkt_addrs: set[int] = set()
        for lp in summary["hw_loops"]:
            lo_a = int(lp["start_addr"], 16)
            hi_a = int(lp["end_addr"], 16)
            for pkt in pkts:
                if lo_a <= pkt["start_addr"] <= hi_a:
                    loop_pkt_addrs.add(pkt["start_addr"])
        uniq_loop_pkts = [pkt for pkt in pkts if pkt["start_addr"] in loop_pkt_addrs]
        summary["hw_loop_unique_hvx_spills"] = _summarize_packets(uniq_loop_pkts)["hvx_stack_spills"]
        results.append(summary)

    if not func_patterns:
        results.sort(
            key=lambda r: (r["hw_loop_unique_hvx_spills"], r["hvx_stack_spills"], r["packets"]),
            reverse=True,
        )
        results = results[:top_n]

    ok = total_packets > 0 and len(results) > 0 and not missing_patterns
    return {
        "status": "PASS" if ok else "FAIL",
        "scope": "static_disassembly_efficiency_audit",
        "matched_functions": len(results),
        "total_parsed_packets": total_packets,
        "missing_patterns": missing_patterns,
        "functions": results,
    }


def _print_table(report: dict) -> None:
    print(f"status={report['status']} matched_functions={report['matched_functions']} scope={report['scope']}")
    if report.get("missing_patterns"):
        print(f"missing_patterns={','.join(report['missing_patterns'])}")
    for fn in report["functions"]:
        print(
            f"\n[{fn['function']}] packets={fn['packets']} inst={fn['instructions']} "
            f"ipc_pkt={fn['inst_per_packet']:.2f} vregs={fn['hvx_vec_regs_used']}/32 "
            f"hvx_spill={fn['hvx_stack_spills']}({fn['hvx_stack_stores']}st/{fn['hvx_stack_loads']}ld) "
            f"scalar_spill={fn['scalar_stack_spills']} calls={fn['call_count']}"
        )
        if fn["unique_calls"]:
            print(f"  calls: {', '.join(fn['unique_calls'])}")
        for lp in fn["hw_loops"]:
            flag = " [WARN:HVX_SPILL]" if lp["hvx_stack_spills"] else ""
            cflag = " [WARN:CALL_IN_LOOP]" if lp["call_count"] else ""
            print(
                f"  {lp['loop']} {lp['start_addr']}..{lp['end_addr']}: "
                f"packets={lp['packets']} inst/pkt={lp['inst_per_packet']:.2f} "
                f"vregs={lp['hvx_vec_regs_used']}/32 hvx_spill={lp['hvx_stack_spills']} "
                f"scalar_spill={lp['scalar_stack_spills']} calls={lp['call_count']}{flag}{cflag}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disassembly", help="Path to hexagon-llvm-objdump -d output")
    parser.add_argument("--func", action="append", default=[], help="Regex/substring filter for function names (repeatable)")
    parser.add_argument("--top", type=int, default=15, help="Top N functions when --func is omitted (default: 15)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    p = Path(args.disassembly)
    if not p.is_file():
        print(f"ERROR: file not found: {p}", file=sys.stderr)
        return 2

    report = audit_disassembly(p.read_text(encoding="utf-8", errors="replace"), args.func or None, args.top)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_table(report)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
