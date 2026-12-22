#!/usr/bin/env python3
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List


HASH_LINE = re.compile(r"^([0-9a-f]{64})  (\S+)$")


def parse_hashes(path: Path) -> Dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = HASH_LINE.fullmatch(line)
        if not match or match.group(2) in result:
            raise ValueError("invalid hash list: {}".format(path))
        result[match.group(2)] = match.group(1)
    if not result:
        raise ValueError("empty hash list: {}".format(path))
    return result


MANIFEST_PREFIXES = ("evidence", "source", "qnn-evidence", "fixed")


def manifest_name(name: str) -> str:
    # Historical engineering archives also use repository-relative source paths.
    return name[len("artifacts/"):] if name.startswith("artifacts/source/") else name


def manifest_entries(path: Path) -> Dict[str, str]:
    """Return every manifest entry after checking its namespace.

    A bare name is a device input of the dynamic route, fixed/NAME a device input of the fixed route,
    evidence/NAME an accepted device result, source/NAME a host-only source and qnn-evidence/NAME raw QNN
    evidence; nothing else is allowed."""
    entries = parse_hashes(path)
    seen = set()
    for name in entries:
        canonical = manifest_name(name)
        prefix, slash, rest = canonical.partition("/")
        if canonical in seen:
            raise ValueError("duplicate manifest alias: {}".format(name))
        seen.add(canonical)
        if slash and (prefix not in MANIFEST_PREFIXES or not rest or "/" in rest or rest in (".", "..")):
            raise ValueError("unknown path in manifest: {}".format(path))
    return entries


def manifest_inputs(path: Path) -> Dict[str, str]:
    """Return the entries that are pushed to the device."""
    return {name: value for name, value in manifest_entries(path).items() if "/" not in name}


def manifest_group(path: Path, prefix: str) -> Dict[str, str]:
    if prefix not in MANIFEST_PREFIXES:
        raise ValueError("unknown manifest prefix: {}".format(prefix))
    marker = prefix + "/"
    return {manifest_name(name)[len(marker):]: value for name, value in manifest_entries(path).items()
            if manifest_name(name).startswith(marker)}


def verify(root: Path) -> List[str]:
    errors = []  # type: List[str]
    if not root.is_dir():
        return ["bundle directory does not exist"]
    for path in root.rglob("*"):
        if path.is_symlink():
            errors.append("symbolic link is not allowed: {}".format(path.relative_to(root)))

    completed = root / "completed.txt"
    if not completed.is_file():
        return errors + ["missing completed.txt"]
    fields = tuple(completed.read_text(encoding="utf-8").split())
    identity = root / "build-identity.txt"
    fixed = identity.is_file() and bool(re.search(r"^route qnn_aligned_fixed_a16_v1$",
                                                  identity.read_text(encoding="utf-8"), re.M))
    allowed_scenes = ("short", "long") if fixed else ("short", "long", "prefill")
    selected_scenes = fields[1:]
    if (not fields or fields[0] not in ("smoke", "formal") or not selected_scenes or
            len(set(selected_scenes)) != len(selected_scenes) or
            any(scene not in allowed_scenes for scene in selected_scenes)):
        return errors + ["invalid completed.txt"]
    mode, scenes = fields[0], selected_scenes
    try:
        local = parse_hashes(root / "inputs.sha256")
        device = parse_hashes(root / "device-inputs.sha256")
        if local != device:
            errors.append("device input hashes differ from local inputs")
    except (OSError, ValueError) as error:
        errors.append(str(error))

    repetitions = 1 if mode == "smoke" else 6
    for scene in scenes:
        folder = root / scene
        console = folder / "console.txt"
        if not console.is_file() or re.findall(r"^DECODER_BLOCK_RC=(\d+)$",
                                                console.read_text(encoding="utf-8"), re.M) != ["0"]:
            errors.append("{}: invalid console completion marker".format(scene))
        raw = folder / "raw"
        required = ["steps.tsv"]
        for repetition in range(repetitions):
            if fixed:
                required.extend("rep{}.{}.u16".format(repetition, tensor) for tensor in ("hidden_out", "k", "v"))
                continue
            required.extend("rep{}.{}.f32".format(repetition, tensor) for tensor in ("y", "k", "v"))
            if scene == "prefill":
                required.append("rep{}.next_y.f32".format(repetition))
        if scene == "long" and not fixed:
            required.extend(("rep0.initial_k.f32", "rep0.initial_v.f32"))
        for name in required:
            path = raw / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                errors.append("{}: missing or empty {}".format(scene, name))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    errors = verify(args.bundle.resolve())
    if errors:
        for error in errors:
            print("ERROR: " + error)
        return 1
    print("result bundle: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
