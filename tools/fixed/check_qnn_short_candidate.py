#!/usr/bin/env python3
"""Verify the offline Q0 short candidate against its recorded identities."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "common"))

from run_device import digest
from verify_bundle import manifest_entries

CONTRACT = ROOT / "contracts/fixed/qnn_collection.json"
COLLECTOR = "tests/qnn_phase0/host/run_formal.py"
RUNNER_SOURCES = "src/host/qnn_stateful"


def git_bytes(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if result.returncode:
        raise ValueError("git {} failed in {}".format(" ".join(args), repo))
    return result.stdout


def check(args):
    protocol = json.loads(CONTRACT.read_text())
    candidate = protocol["short_candidate"]
    reference = candidate["reference_candidate"]
    manifest = manifest_entries(ROOT / protocol["input_manifest"])
    checked = {}

    def verify(name, path, expected):
        actual = digest(path)
        if actual != expected:
            raise ValueError("{} SHA-256 mismatch: {}".format(name, path))
        checked[name] = actual

    runner_commit = candidate["runner_source_commit"]
    binary = args.android / "qcs_qnn_stateful"
    verify("runner", binary, candidate["runner_sha256"])
    build_lines = (args.android / "identity.txt").read_text().splitlines()
    if [line for line in build_lines if line.startswith("source_commit ")] != ["source_commit " + runner_commit]:
        raise ValueError("runner build identity has the wrong source commit")
    committed_sources = git_bytes(args.qnn_worktree, "ls-tree", "-r", "--name-only", runner_commit,
                                  "--", RUNNER_SOURCES).decode().splitlines()
    sources = [name for name in committed_sources if Path(name).suffix in (".cpp", ".hpp")]
    if not sources:
        raise ValueError("runner commit has no build sources")
    for name in sources:
        expected = hashlib.sha256(git_bytes(args.qnn_worktree, "show", runner_commit + ":" + name)).hexdigest()
        if expected + "  " + name not in build_lines:
            raise ValueError("runner build identity differs from the committed source: " + name)

    for name in ("rehearsal_collector", "formal_collector"):
        commit = candidate[name + "_source_commit"]
        expected = candidate[name + "_sha256"]
        recorded = git_bytes(args.qnn_worktree, "show", commit + ":" + COLLECTOR)
        if hashlib.sha256(recorded).hexdigest() != expected:
            raise ValueError(name + " commit differs from the candidate hash")
        checked[name] = expected
    verify("formal_collector_worktree", args.qnn_worktree / COLLECTOR, candidate["formal_collector_sha256"])
    git_bytes(args.qnn_worktree, "cat-file", "-e", candidate["graph_source_commit"] + "^{commit}")
    git_bytes(ROOT, "cat-file", "-e", reference["source_commit"] + "^{commit}")

    for name, expected in candidate["sdk_files_sha256"].items():
        directory = "hexagon-v73/unsigned" if name == "libQnnHtpV73Skel.so" else "aarch64-android"
        verify("sdk/" + name, args.sdk / "lib" / directory / name, expected)
    verify("graph/manifest.txt", args.contexts / "manifest.txt", candidate["graph_manifest_sha256"])
    verify("graph/graph-identity.txt", args.contexts / "graph-identity.txt", candidate["graph_identity_sha256"])
    for name, expected in candidate["graph_contexts_sha256"].items():
        verify("graph/" + name, args.contexts / name, expected)

    inputs = {"source/model.safetensors": args.model, "hidden_short.f32": args.hidden}
    if set(inputs) != set(candidate["input_manifest_keys"]):
        raise ValueError("short candidate input keys differ from the preflight inputs")
    for key, path in inputs.items():
        verify(key, path, manifest[key])
    archive_key = reference["graph_inputs_archive"]
    verify(archive_key, args.archive, manifest[archive_key])
    verify("reference/identity.tsv", args.reference / "identity.tsv", reference["identity_sha256"])
    numeric_path = ROOT / protocol["numeric_contract"].split("#", 1)[0]
    verify("numeric_contract", numeric_path, reference["numeric_gate_sha256"])
    for name, expected in reference["outputs_sha256"].items():
        verify("reference/" + name, args.reference / name, expected)

    return {"result": "OFFLINE_VERIFIED", "protocol_status": protocol["status"],
            "preflight_scope": "local_short_candidate", "protocol_sha256": digest(CONTRACT),
            "proposed_profile": candidate["proposed_profile"], "checked_sha256": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("qnn-worktree", "android", "sdk", "contexts", "model", "hidden", "archive", "reference"):
        parser.add_argument("--" + option, required=True, type=Path)
    try:
        result = check(parser.parse_args())
    except (OSError, ValueError, KeyError) as exc:
        print("Q0 preflight: {}".format(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
