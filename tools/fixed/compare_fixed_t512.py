#!/usr/bin/env python3
"""Compare a fixed T512 diagnostic run with a hash-bound CPU exact-code reference."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Optional

SCOPE = "fixed_t512_cpu_exact_code_gate_v1"
ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FINAL = (
    "final.prefill.hidden_out", "final.prefill.k", "final.prefill.v",
    "final.next.hidden_out", "final.next.k", "final.next.v",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def registered_sources():
    manifest_path = ROOT / "artifacts/manifest.sha256"
    entries = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        sha256, name = line.split(None, 1)
        entries[name] = sha256
    return {
        "manifest_sha256": digest(manifest_path.read_bytes()),
        "trial_identity_sha256": entries["source/q3-t512-reset-range-trial-identity.txt"],
        "decode_identity_sha256": entries["source/q3-prefill-smoke-graph-identity.txt"],
        "reference_source_sha256": digest((ROOT / "tools/fixed/run_qnn_prefill_candidate.py").read_bytes()),
        "inputs": {
            "hidden_short.f32": entries["hidden_short.f32"],
            "hidden_next.f32": entries["hidden_next.f32"],
        },
    }


def validate_source(identity):
    require(identity.get("source") == registered_sources(), "manifest-bound source identity mismatch")


def read_lengths(path):
    require(path.is_file(), "missing committed lengths")
    lines = path.read_text(encoding="ascii").splitlines()
    require(lines and lines[0] == "phase\tlength", "invalid committed lengths header")
    values = {}
    for line in lines[1:]:
        fields = line.split("\t")
        require(len(fields) == 2 and fields[0] not in values, "invalid committed lengths")
        values[fields[0]] = int(fields[1])
    require(set(values) == {"prefill", "next"}, "invalid committed lengths phases")
    return values


@dataclass(frozen=True)
class Difference:
    tensor: str
    kind: str
    index: int = -1
    expected: int = -1
    actual: int = -1


@dataclass(frozen=True)
class TensorResult:
    tensor: str
    mismatched: int
    count: int
    max_code_diff: int
    first_index: int
    expected: int
    actual: int


@dataclass(frozen=True)
class CompareResult:
    rows: tuple
    first: Optional[Difference]

    @property
    def ok(self):
        return self.first is None


def product(values):
    result = 1
    for value in values:
        require(isinstance(value, int) and value >= 0, "invalid tensor shape")
        result *= value
    return result


def codes(data):
    require(len(data) % 2 == 0, "U16 byte length is odd")
    return tuple(int.from_bytes(data[index:index + 2], "little") for index in range(0, len(data), 2))


def actual_path(root, metadata, name):
    host_name = name[len("final."):] if name.startswith("final.") else name
    candidates = [root / metadata["file"]]
    if name.startswith("final."):
        candidates.append(root / ("rep0." + name + ".u16"))
    candidates.append(root / ("rep0." + host_name + ".u16"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


def compare(reference, actual, selected=None):
    reference, actual = Path(reference), Path(actual)
    identity_path = reference / "identity.json"
    require(identity_path.is_file(), "missing reference identity.json")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    require(identity.get("scope") == SCOPE, "reference scope mismatch")
    validate_source(identity)
    expected_lengths = identity.get("lengths")
    require(expected_lengths == {"prefill": 512, "next": 513}, "reference committed lengths mismatch")
    tensors = identity.get("tensors")
    require(isinstance(tensors, dict) and tensors, "reference tensor identity is empty")
    for name in REQUIRED_FINAL:
        require(name in tensors, "required tensor missing from reference identity: " + name)

    selected_names = set(tensors) if selected is None else set(REQUIRED_FINAL) | {selected}
    require(selected_names <= set(tensors), "selected tensor missing from reference identity")
    rows, first = [], None
    lengths_path = actual / "lengths.tsv"
    if not lengths_path.is_file():
        rows.append(TensorResult("lengths", 1, 2, 0, -1, -1, -1))
        first = Difference("lengths", "missing")
    else:
        actual_lengths = read_lengths(lengths_path)
        for phase in ("prefill", "next"):
            if actual_lengths[phase] != expected_lengths[phase]:
                rows.append(TensorResult("lengths", 1, 2,
                                         abs(expected_lengths[phase] - actual_lengths[phase]), -1,
                                         expected_lengths[phase], actual_lengths[phase]))
                first = Difference("lengths", "length", -1,
                                   expected_lengths[phase], actual_lengths[phase])
                break
    for name in sorted(selected_names):
        metadata = tensors[name]
        require(isinstance(metadata, dict), "invalid tensor identity: " + name)
        filename = metadata.get("file")
        shape = metadata.get("shape")
        require(isinstance(filename, str) and filename == name + ".u16", "invalid tensor filename: " + name)
        require(isinstance(shape, list), "invalid tensor shape: " + name)
        expected_path = reference / filename
        require(expected_path.is_file(), "missing reference tensor: " + name)
        expected_bytes = expected_path.read_bytes()
        require(digest(expected_bytes) == metadata.get("sha256"), "reference SHA-256 mismatch: " + name)
        expected_count = product(shape)
        require(len(expected_bytes) == expected_count * 2, "reference length mismatch: " + name)

        candidate = actual_path(actual, metadata, name)
        if not candidate.is_file():
            difference = Difference(name, "missing")
            rows.append(TensorResult(name, expected_count, expected_count, 65535, -1, -1, -1))
            if first is None:
                first = difference
            continue
        actual_bytes = candidate.read_bytes()
        if len(actual_bytes) != len(expected_bytes) or len(actual_bytes) % 2:
            difference = Difference(name, "length", -1, len(expected_bytes), len(actual_bytes))
            rows.append(TensorResult(name, expected_count, expected_count, 65535, -1,
                                     len(expected_bytes), len(actual_bytes)))
            if first is None:
                first = difference
            continue
        expected_codes, actual_codes = codes(expected_bytes), codes(actual_bytes)
        mismatched = 0
        max_diff = 0
        first_index = first_expected = first_actual = -1
        for index, (want, got) in enumerate(zip(expected_codes, actual_codes)):
            if want != got:
                mismatched += 1
                max_diff = max(max_diff, abs(want - got))
                if first_index < 0:
                    first_index, first_expected, first_actual = index, want, got
        rows.append(TensorResult(name, mismatched, expected_count, max_diff,
                                 first_index, first_expected, first_actual))
        if mismatched and first is None:
            first = Difference(name, "code", first_index, first_expected, first_actual)
    return CompareResult(tuple(rows), first)


def format_tsv(result):
    lines = ["tensor\tmismatched\tcount\tmax_code_diff\tfirst_index\texpected\tactual"]
    lines.extend("{}\t{}\t{}\t{}\t{}\t{}\t{}".format(
        row.tensor, row.mismatched, row.count, row.max_code_diff,
        row.first_index, row.expected, row.actual) for row in result.rows)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--tensor")
    try:
        args = parser.parse_args()
        result = compare(args.reference, args.actual, args.tensor)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print("fixed T512 compare: {}".format(error), file=sys.stderr)
        return 2
    sys.stdout.write(format_tsv(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
