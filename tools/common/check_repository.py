#!/usr/bin/env python3
import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import List


# Two schemes live in one repository: the dynamic A16 route and the QNN-aligned fixed A16 route.
# Everything under these roots belongs to exactly one subtree, so a path says which scheme owns it.
ROUTES = ("common", "dynamic", "fixed")
ROUTE_ROOTS = ("src", "tools", "tests", "contracts", "docs")
ROOT_FILES = {
    "tests": ("tests/run_all.sh",),  # runs every route
    "docs": (),  # only *.md documents that describe the whole repository, see below
}
REQUIRED_DIRECTORIES = ("artifacts", "scripts") + tuple(
    f"{root}/{route}" for root in ROUTE_ROOTS for route in ROUTES
)
FORBIDDEN_PREFIXES = ("build/", "docs/stages/", "docs/workpacks/", "tests/qnn_phase0/")
FORBIDDEN_PATH_TERMS = re.compile(r"(^|[/_.-])(w7|b1)([/_.-]|$)", re.IGNORECASE)
CURRENT_DOCS = ("README.md", "docs/design.md", "docs/architecture.md", "docs/performance-baseline.md")
FORBIDDEN_DOC_TERMS = re.compile(r"\b(?:W7|B1|G[1-6])\b|phase\s*0\.", re.IGNORECASE)


def repository_files(root: Path) -> List[str]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "not a Git repository")
    files = set()
    # NUL delimiters preserve filenames that Git would otherwise quote or escape.
    for line in result.stdout.split("\0"):
        path = root / line
        if line and (path.exists() or path.is_symlink()):
            files.add(line)
    return sorted(files)


def check(root: Path) -> List[str]:
    errors = []  # type: List[str]
    for directory in REQUIRED_DIRECTORIES:
        if not (root / directory).is_dir():
            errors.append(f"missing required directory: {directory}")

    try:
        tracked = repository_files(root)
    except RuntimeError as error:
        return [str(error)]

    for path in tracked:
        normalized = path.replace("\\", "/")
        if normalized.startswith(FORBIDDEN_PREFIXES):
            errors.append(f"forbidden tracked path: {normalized}")
        if FORBIDDEN_PATH_TERMS.search(normalized):
            errors.append(f"legacy identifier in tracked path: {normalized}")

    for path in tracked:
        parts = path.replace("\\", "/").split("/")
        if parts[0] not in ROUTE_ROOTS or path in ROOT_FILES.get(parts[0], ()):
            continue
        if parts[0] == "docs" and len(parts) == 2 and parts[1].endswith(".md"):
            continue  # architecture, design, performance baseline, provenance
        if len(parts) < 3 or parts[1] not in ROUTES:
            errors.append(f"path outside common/dynamic/fixed: {path}")

    for relative in CURRENT_DOCS:
        path = root / relative
        if not path.is_file():
            continue
        match = FORBIDDEN_DOC_TERMS.search(path.read_text(encoding="utf-8"))
        if match:
            errors.append(f"legacy terminology in {relative}: {match.group(0)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    errors = check(root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("repository layout: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
