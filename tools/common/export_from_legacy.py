#!/usr/bin/env python3
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import hashlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


SOURCE_COMMIT = "52aae82b78f806693c5601d2700bf591087a5c32"


class ExportError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportRecord:
    source_path: str
    destination_path: str
    sha256: str


BLOCK_FILES = (
    "attn_hvx.h", "block.c", "block.h", "build.sh", "elf_sections.py",
    "ffn_mid.h", "host.c", "host_atomic.c", "host_attr.c", "host_call.h",
    "host_ffn.c", "mt_pool.h", "prepare_inputs.py", "qcs_w8b1.idl",
    "run_attr.py", "run_device.py", "service.c", "stack_audit.py",
    "summarize.py", "summarize_attn.py", "summarize_attr.py",
    "summarize_ff.py", "summarize_mt.py", "summarize_pf.py",
    "test_attn_hvx.c", "test_attn_hvx.sh", "test_attr_runner.py",
    "test_elf_sections.py", "test_host_call.c", "test_host_call.sh",
    "test_runner.py", "test_stack_audit.py", "test_summarize.py",
    "test_summarize_ff.py", "test_summarize_mt.py", "test_summarize_pf.py",
    "verify_wall.awk",
)


DESTINATIONS = {
    "attn_hvx.h": "src/dynamic/dsp/attention_hvx.h",
    "block.c": "src/dynamic/dsp/decoder_block.c",
    "block.h": "src/common/decoder_block.h",
    "build.sh": "scripts/build.sh",
    "elf_sections.py": "tools/elf_sections.py",
    "ffn_mid.h": "src/dynamic/dsp/ffn_parallel.h",
    "host.c": "src/dynamic/host/benchmark.c",
    "host_atomic.c": "tests/integration/host_atomic.c",
    "host_attr.c": "src/dynamic/host/profile.c",
    "host_call.h": "src/dynamic/host/call_guard.h",
    "host_ffn.c": "tests/integration/host_ffn.c",
    "mt_pool.h": "src/dynamic/dsp/worker_pool.h",
    "prepare_inputs.py": "tools/dynamic/prepare_inputs.py",
    "qcs_w8b1.idl": "src/common/qcs_decoder_block.idl",
    "run_attr.py": "tools/dynamic/run_profile.py",
    "run_device.py": "tools/common/run_device.py",
    "service.c": "src/dynamic/rpc/service.c",
    "stack_audit.py": "tools/common/stack_audit.py",
    "summarize.py": "tools/common/summarize.py",
    "summarize_attn.py": "tools/summarize_attention.py",
    "summarize_attr.py": "tools/summarize_profile.py",
    "summarize_ff.py": "tools/summarize_ffn.py",
    "summarize_mt.py": "tools/summarize_workers.py",
    "summarize_pf.py": "tools/summarize_prefill.py",
    "test_attn_hvx.c": "tests/dynamic/unit/test_attention_hvx.c",
    "test_attn_hvx.sh": "tests/dynamic/unit/test_attention_hvx.sh",
    "test_attr_runner.py": "tests/dynamic/fake_adb/test_run_profile.py",
    "test_elf_sections.py": "tests/unit/test_elf_sections.py",
    "test_host_call.c": "tests/dynamic/integration/test_call_guard.c",
    "test_host_call.sh": "tests/dynamic/integration/test_call_guard.sh",
    "test_runner.py": "tests/dynamic/fake_adb/test_run_device.py",
    "test_stack_audit.py": "tests/common/unit/test_stack_audit.py",
    "test_summarize.py": "tests/common/unit/test_summarize.py",
    "test_summarize_ff.py": "tests/unit/test_summarize_ffn.py",
    "test_summarize_mt.py": "tests/unit/test_summarize_workers.py",
    "test_summarize_pf.py": "tests/unit/test_summarize_prefill.py",
    "verify_wall.awk": "tools/verify_wall.awk",
}


def build_whitelist() -> Dict[str, str]:
    entries = {
        "tests/w7_b1_block/" + name: DESTINATIONS[name]
        for name in BLOCK_FILES
    }
    entries.update({
        "tests/w8pc_linear_probe/k_dot_p3.c": "src/common/linear_hvx.c",
        "tests/w8pc_linear_probe/k_dot_p3.h": "src/common/linear_hvx.h",
        "tests/w7_budget_probe/p_amax.c": "src/dynamic/dsp/quantize_amax.c",
        "tests/w7_budget_probe/p_qnt.c": "src/dynamic/dsp/quantize_values.c",
        "tests/w7_budget_probe/p_tail.c": "src/dynamic/dsp/scale_output.c",
        "tests/w7_budget_probe/probe.h": "src/dynamic/dsp/kernels.h",
        "tools/w8a16_block_ref.cpp": "tools/dynamic/decoder_block_ref.cpp",
        "docs/contracts/a16_activation_v2.md": "contracts/common/activation_format.md",
        "docs/contracts/w8_perchannel_format_v2.md": "contracts/common/weight_format.md",
        "docs/contracts/w8a16_pc_v2_candidate.md": "contracts/common/decoder_block.md",
        "docs/validation/2026-12-03-w8pc-linear-device-probe/sim-identity.txt": "artifacts/source-linear-identity.txt",
        "docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/freeze.txt": "artifacts/source-hidden-identity.txt",
        "docs/validation/2026-12-07-w8a16-b1-attribution-v0.1.md": "docs/evidence/source-attribution.md",
        "docs/validation/2026-12-07-w8a16-b1-b8-attribution-v0.1.md": "docs/evidence/source-prefill-attribution.md",
        "docs/validation/2026-12-07-w8a16-b1-attn-hvx-promotion-v0.1.md": "docs/evidence/source-attention-promotion.md",
        "docs/validation/2026-12-07-w8a16-b1-mt-linear-promotion-v0.1.md": "docs/evidence/source-linear-promotion.md",
        "docs/validation/2026-12-07-w8a16-b1-prefill-block-promotion-v0.1.md": "docs/evidence/source-prefill-promotion.md",
        "docs/validation/2026-12-07-w8a16-b1-ffn-prefill-promotion-v0.1.md": "docs/evidence/source-ffn-promotion.md",
    })
    return entries


WHITELIST = build_whitelist()


def validate_entries(entries: Iterable[Tuple[str, str]]) -> None:
    destinations = set()
    for source, destination in entries:
        for value, label in ((source, "source"), (destination, "destination")):
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or not value:
                raise ExportError("invalid {} path: {}".format(label, value))
        if destination in destinations:
            raise ExportError("duplicate destination: {}".format(destination))
        destinations.add(destination)


def git_bytes(repo: Path, arguments: Sequence[str]) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo)] + list(arguments),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise ExportError(message or "git command failed")
    return result.stdout


def export_files(repo: Path, commit: str, mapping: Mapping[str, str], output: Path) -> List[ExportRecord]:
    validate_entries(mapping.items())
    resolved = git_bytes(repo, ["rev-parse", "--verify", commit + "^{commit}"]).decode().strip()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for source, destination in sorted(mapping.items()):
        data = git_bytes(repo, ["show", "{}:{}".format(resolved, source)])
        target = output / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append(ExportRecord(source, destination, hashlib.sha256(data).hexdigest()))
    return records


def write_manifest(path: Path, records: Iterable[ExportRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# sha256\tlegacy_path\tnew_path"]
    lines.extend("{}\t{}\t{}".format(item.sha256, item.source_path, item.destination_path) for item in records)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, default=Path("build/source-export"))
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    if args.commit != SOURCE_COMMIT:
        print("ERROR: migration commit must be {}".format(SOURCE_COMMIT), file=sys.stderr)
        return 2
    try:
        records = export_files(args.legacy, args.commit, WHITELIST, args.output)
        write_manifest(args.manifest, records)
    except ExportError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 1
    print("exported {} files from {}".format(len(records), args.commit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
