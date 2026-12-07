#!/usr/bin/env python3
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


def manifest_inputs(path: Path) -> Dict[str, str]:
    """Return the input entries of the manifest.

    A bare name is an input file and evidence/NAME is an archived device result; nothing else is allowed."""
    entries = parse_hashes(path)
    if any("/" in name and not re.fullmatch(r"evidence/[^/]+", name) for name in entries):
        raise ValueError("unknown path in manifest: {}".format(path))
    return {name: value for name, value in entries.items() if "/" not in name}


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
    if fields not in (("smoke", "short", "long", "prefill"),
                      ("formal", "short", "long", "prefill")):
        return errors + ["invalid completed.txt"]
    mode = fields[0]
    try:
        local = parse_hashes(root / "inputs.sha256")
        device = parse_hashes(root / "device-inputs.sha256")
        if local != device:
            errors.append("device input hashes differ from local inputs")
    except (OSError, ValueError) as error:
        errors.append(str(error))

    repetitions = 1 if mode == "smoke" else 6
    for scene in ("short", "long", "prefill"):
        folder = root / scene
        console = folder / "console.txt"
        if not console.is_file() or re.findall(r"^DECODER_BLOCK_RC=(\d+)$",
                                                console.read_text(encoding="utf-8"), re.M) != ["0"]:
            errors.append("{}: invalid console completion marker".format(scene))
        raw = folder / "raw"
        required = ["steps.tsv"]
        for repetition in range(repetitions):
            required.extend("rep{}.{}.f32".format(repetition, tensor) for tensor in ("y", "k", "v"))
            if scene == "prefill":
                required.append("rep{}.next_y.f32".format(repetition))
        if scene == "long":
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
