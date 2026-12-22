#!/usr/bin/env python3
"""Freeze a single immutable source snapshot and verify 0-mismatch provenance across builds and TSan."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_snapshot(root: Path, dirs: list, out_manifest: Path) -> dict:
    entries = []
    for d in dirs:
        base = root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                rel = p.relative_to(root).as_posix()
                entries.append((sha256_file(p), rel))
    entries.sort(key=lambda x: x[1])
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(f"{h}  {rel}" for h, rel in entries) + "\n", encoding="utf-8")
    return {"status": "FROZEN", "files": len(entries), "manifest": str(out_manifest)}


def load_manifest(path: Path, root: Path) -> dict:
    out = {}
    root_prefix = root.resolve().as_posix() + "/"
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64 and all(c in "0123456789abcdef" for c in parts[0]):
            rel = parts[1].strip().lstrip("*")
            if rel.startswith(root_prefix):
                rel = rel[len(root_prefix):]
            out[rel] = parts[0]
    return out


def verify_provenance(root: Path, frozen_manifest: Path, identities: list, tsan_manifests: list) -> dict:
    frozen = load_manifest(frozen_manifest, root)
    if not frozen:
        raise ValueError(f"empty frozen manifest: {frozen_manifest}")

    worktree_mismatches = []
    for rel, expected in frozen.items():
        p = root / rel
        if not p.is_file():
            worktree_mismatches.append({"file": rel, "error": "missing"})
        else:
            actual = sha256_file(p)
            if actual != expected:
                worktree_mismatches.append({"file": rel, "expected": expected, "actual": actual})

    build_results = {}
    all_ok = len(worktree_mismatches) == 0
    for ident_path in identities:
        ident_hashes = load_manifest(ident_path, root)
        checked = 0
        mismatches = []
        for rel, h in ident_hashes.items():
            if rel in frozen:
                checked += 1
                if frozen[rel] != h:
                    mismatches.append({"file": rel, "build": h, "frozen": frozen[rel]})
        if checked == 0 or mismatches:
            all_ok = False
        build_results[str(ident_path)] = {"repo_files_checked": checked, "mismatches": mismatches}

    tsan_results = {}
    for tm_path in tsan_manifests:
        tm_hashes = load_manifest(tm_path, root)
        mismatches = []
        for rel, h in tm_hashes.items():
            if frozen.get(rel) != h:
                mismatches.append({"file": rel, "tsan": h, "frozen": frozen.get(rel)})
        if not tm_hashes or mismatches:
            all_ok = False
        tsan_results[str(tm_path)] = {"files_checked": len(tm_hashes), "mismatches": mismatches}

    return {
        "status": "PASS" if all_ok else "FAIL",
        "frozen_files": len(frozen),
        "worktree_mismatches": worktree_mismatches,
        "builds": build_results,
        "tsan": tsan_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("freeze")
    p_f.add_argument("--root", type=Path, required=True)
    p_f.add_argument("--dirs", nargs="+", default=["src", "scripts", "tests", "tools"])
    p_f.add_argument("--output", type=Path, required=True)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--root", type=Path, required=True)
    p_v.add_argument("--frozen", type=Path, required=True)
    p_v.add_argument("--identity", type=Path, action="append", default=[])
    p_v.add_argument("--tsan", type=Path, action="append", default=[])

    args = ap.parse_args()
    if args.cmd == "freeze":
        print(json.dumps(freeze_snapshot(args.root, args.dirs, args.output), indent=2))
        return 0
    res = verify_provenance(args.root, args.frozen, args.identity, args.tsan)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
