#!/usr/bin/env python3
"""Reproduce the T512 optrace node inventory and counter-peak coincidences."""
import collections
import hashlib
import json
import sys
from pathlib import Path

TRACE_SHA256 = "02ca7e67192df16158c999e78c3e18592dcfdc232311fec4fce02eb733b31f11"
COUNTERS = ("VTCM alloc", "VTCM read", "VTCM write", "DRAM read", "DRAM write")
OPERATIONS = {
    "q::ConvLayer_s1.opt", "q::SlicePad_shape_inplace", "q::Concat",
    "q::flat_to_vtcm", "q::flat_from_vtcm", "q::Softmax_Crouton",
    "q::Swish_16", "q::mul_op",
}


def analyze(events):
    names = {
        event["pid"]: event["args"]["name"] for event in events
        if event.get("ph") == "M" and event.get("name") == "process_name"
    }
    instances = [
        event for event in events
        if event.get("ph") == "X" and event["pid"] != 0 and event.get("dur", 0) > 0
    ]
    if not instances:
        raise ValueError("no node-process instances")
    if any(event["pid"] not in names for event in instances):
        raise ValueError("missing node process name")
    origin = min(event["ts"] for event in instances)
    nodes = collections.defaultdict(collections.Counter)
    shapes = collections.defaultdict(collections.Counter)
    for event in instances:
        node = names[event["pid"]]
        nodes[node][event["name"]] += 1
        if event["name"] in OPERATIONS:
            for output in event.get("args", {}).get("outputs", []):
                shape = "%s %s" % (output["dtype"], "x".join(map(str, output["dims"])))
                shapes[(node, event["name"])][shape] += 1

    peaks = {}
    for counter in COUNTERS:
        samples = [event for event in events if event.get("ph") == "C" and
                   event.get("name") == counter and event.get("pid") == 0 and event.get("tid") == 0]
        if not samples:
            raise ValueError("missing counter: " + counter)
        maximum = max(event["args"][""] for event in samples)
        times = sorted(event["ts"] for event in samples if event["args"][""] == maximum)
        first = times[0]
        active = [
            {"node": names[event["pid"]], "operation": event["name"],
             "tid": event["tid"], "start": event["ts"] - origin, "duration": event["dur"]}
            for event in instances if event["ts"] <= first < event["ts"] + event["dur"]
        ]
        peaks[counter] = {
            "records": len(samples), "maximum": maximum, "maximum_records": len(times),
            "first_peak_relative_timestamp": first - origin,
            "active_events": sorted(active, key=lambda x: (x["node"], x["tid"], x["operation"])),
        }
    return {
        "instance_view": "pid != 0; positive duration; pid 0 duplicate view excluded",
        "peak_semantics": "timestamp coincidence only; not event attribution",
        "node_operations": {node: dict(sorted(counts.items())) for node, counts in sorted(nodes.items())},
        "output_shapes": {
            node + " / " + op: dict(sorted(counts.items()))
            for (node, op), counts in sorted(shapes.items())
        },
        "counter_peaks": peaks,
    }


def main(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE_SHA256:
        raise ValueError("T512 optrace SHA-256 mismatch")
    trace = json.loads(data)
    print(json.dumps(analyze(trace["traceEvents"]), indent=2, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze_t512_qnn_memory.py OPTRACE_JSON")
    main(sys.argv[1])
