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
CANONICAL_TENSORS = {
    "prefill.rms1": ([512, 896], {"scale": 0.0010729968780651689, "offset": -28632}),
    "prefill.q": ([512, 896], {"scale": 0.0006013261736370623, "offset": -23270}),
    "prefill.k": ([512, 128], {"scale": 0.00035004038363695145, "offset": -31262}),
    "prefill.v": ([512, 128], {"scale": 0.00012457260163500905, "offset": -34128}),
    "prefill.q_rope": ([14, 512, 64], {"scale": 0.0007360749295912683, "offset": -31007}),
    "prefill.k_out": ([512, 2, 64], {"scale": 0.0004804637865163386, "offset": -30388}),
    "prefill.qk": ([14, 512, 512], {"scale": 0.006726051680743694, "offset": -36830}),
    "prefill.attention_probs": ([14, 512, 512], {"scale": 1.52587890625e-05, "offset": 0}),
    "prefill.av": ([14, 512, 64], {"scale": 0.00011635835835477337, "offset": -34090}),
    "prefill.o": ([512, 896], {"scale": 8.895684004528448e-05, "offset": -19260}),
    "prefill.residual1": ([512, 896], {"scale": 0.026798732578754425, "offset": -3859}),
    "prefill.rms2": ([512, 896], {"scale": 0.000702570891007781, "offset": -26969}),
    "prefill.gate": ([512, 4864], {"scale": 0.00023143597354646772, "offset": -36625}),
    "prefill.up": ([512, 4864], {"scale": 0.00014188297791406512, "offset": -30356}),
    "prefill.silu_product": ([512, 4864], {"scale": 0.00019785032782237977, "offset": -34305}),
    "prefill.down": ([512, 896], {"scale": 0.0001339116570306942, "offset": -36801}),
    "prefill.hidden_out": ([512, 896], {"scale": 0.026809655129909515, "offset": -3848}),
    "next.rms1": ([1, 896], {"scale": 0.0008427695138379931, "offset": -40828}),
    "next.q": ([1, 896], {"scale": 0.0006593391881324351, "offset": -23570}),
    "next.k": ([1, 128], {"scale": 0.00039652068517170846, "offset": -30492}),
    "next.v": ([1, 128], {"scale": 0.00013445298827718943, "offset": -35742}),
    "next.q_rope": ([14, 1, 64], {"scale": 0.00080898153828457, "offset": -34079}),
    "next.k_out": ([2, 1, 64], {"scale": 0.0004804637865163386, "offset": -30388}),
    "next.qk": ([14, 1, 513], {"scale": 0.0081598786637187, "offset": -42653}),
    "next.attention_probs": ([14, 1, 513], {"scale": 1.52587890625e-05, "offset": 0}),
    "next.av": ([14, 1, 64], {"scale": 0.0001032328509609215, "offset": -33896}),
    "next.o": ([1, 896], {"scale": 9.12252435227856e-05, "offset": -18401}),
    "next.residual1": ([1, 896], {"scale": 0.0003406360629014671, "offset": -26239}),
    "next.rms2": ([1, 896], {"scale": 0.0004794047272298485, "offset": -37724}),
    "next.gate": ([1, 4864], {"scale": 0.0002160309668397531, "offset": -38918}),
    "next.up": ([1, 4864], {"scale": 0.00016169779701158404, "offset": -28760}),
    "next.silu_product": ([1, 4864], {"scale": 0.00014190864749252796, "offset": -23415}),
    "next.down": ([1, 896], {"scale": 0.00013971033331472427, "offset": -40677}),
    "next.hidden_out": ([1, 896], {"scale": 0.00031767136533744633, "offset": -29535}),
    "final.prefill.hidden_out": ([512, 896], {"scale": 0.026809655129909515, "offset": -3848}),
    "final.prefill.k": ([512, 2, 64], {"scale": 0.0004804637865163386, "offset": -30388}),
    "final.prefill.v": ([512, 2, 64], {"scale": 0.00017038088117260486, "offset": -34393}),
    "final.next.hidden_out": ([1, 896], {"scale": 0.00031767136533744633, "offset": -29535}),
    "final.next.k": ([2, 1, 64], {"scale": 0.0004804637865163386, "offset": -30388}),
    "final.next.v": ([2, 1, 64], {"scale": 0.00017038088117260486, "offset": -34393}),
}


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
    expected = registered_sources()
    source = identity.get("source")
    require(isinstance(source, dict), "manifest-bound source identity mismatch")
    captured = source.get("manifest_sha256")
    if captured != expected["manifest_sha256"]:
        # Evidence entries are appended after capture. Accept an exact complete earlier manifest
        # only while the graph, input and reference-source hashes still match the current entries.
        required = {
            **expected["inputs"],
            "source/q3-t512-reset-range-trial-identity.txt": expected["trial_identity_sha256"],
            "source/q3-prefill-smoke-graph-identity.txt": expected["decode_identity_sha256"],
        }
        prefix = hashlib.sha256()
        seen = {}
        found = False
        for line in (ROOT / "artifacts/manifest.sha256").read_bytes().splitlines(keepends=True):
            prefix.update(line)
            sha, name = line.decode().rstrip("\n").split(None, 1)
            seen[name] = sha
            if line.endswith(b"\n") and prefix.hexdigest() == captured:
                found = all(seen.get(name) == sha for name, sha in required.items())
                break
        require(found, "manifest-bound source identity mismatch")
        expected["manifest_sha256"] = captured
    require(source == expected, "manifest-bound source identity mismatch")


def validate_reference_tensors(root, names):
    root = Path(root)
    identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))
    require(identity.get("scope") == SCOPE, "reference scope mismatch")
    validate_source(identity)
    for name in names:
        shape, encoding = CANONICAL_TENSORS[name]
        metadata = identity["tensors"][name]
        filename = name + ".u16"
        require(metadata.get("file") == filename and metadata.get("shape") == shape and
                metadata.get("encoding") == encoding, "canonical tensor identity mismatch: " + name)
        payload = (root / filename).read_bytes()
        require(len(payload) == product(shape) * 2 and digest(payload) == metadata.get("sha256"),
                "reference tensor bytes mismatch: " + name)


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

    if selected is None:
        require(set(tensors) == set(CANONICAL_TENSORS), "reference canonical tensor set mismatch")
        for name, (shape, encoding) in CANONICAL_TENSORS.items():
            metadata = tensors[name]
            require(isinstance(metadata, dict) and metadata.get("shape") == shape,
                    "canonical tensor shape mismatch: " + name)
            require(metadata.get("encoding") == encoding, "canonical tensor encoding mismatch: " + name)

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
