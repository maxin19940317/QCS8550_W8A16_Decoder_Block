"""Archive an accepted device bundle, and re-judge an archive listed in the manifest."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import gzip
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import summarize
from run_device import digest
from verify_bundle import parse_hashes

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "artifacts" / "manifest.sha256"
TABLES = ("errors.tsv", "timing.tsv", "verdict.tsv")
FIXED_TABLES = ("timing.tsv", "verdict.tsv")  # The fixed route keeps no per-row error table.


def normalized(member):
    member.mtime, member.uid, member.gid, member.uname, member.gname = 0, 0, 0, "", ""
    member.mode = 0o644
    return member


def pack(bundle, summary, archive):
    """Write a reproducible archive of an accepted run and return its manifest line."""
    rows = (summary / "verdict.tsv").read_text().splitlines()
    if not rows or rows[-1].split("\t")[:2] != ["acceptance", "PASS"]:
        raise ValueError("only an accepted run can be archived")
    members = []
    for prefix, root in (("bundle", bundle), ("summary", summary)):
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"symbolic link is not allowed: {path}")
            if path.is_file():
                members.append((f"{prefix}/{path.relative_to(root).as_posix()}", path))
    raw = archive.open("xb")  # Outside the try: an archive that already exists is never removed.
    try:
        with raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
            with tarfile.open(fileobj=packed, mode="w", format=tarfile.GNU_FORMAT) as tar:
                for name, path in members:
                    tar.add(str(path), arcname=name, filter=normalized)
        return f"{digest(archive)}  evidence/{archive.name}"
    except BaseException:
        archive.unlink()
        raise


def extract(archive, target):
    with tarfile.open(str(archive), "r:gz") as tar:
        for member in tar.getmembers():
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                raise ValueError(f"unsafe archive member: {member.name}")
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(member).read())


def verify(archive, reference):
    """The archive must be listed, and judging its bundle again must reproduce its tables.

    `reference` is what summarize takes for the route: the CPU reference directory, or the QNN archive."""
    if parse_hashes(MANIFEST).get(f"evidence/{archive.name}") != digest(archive):
        raise ValueError("archive is not accepted by the manifest")
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        tmp = Path(tmp)
        extract(archive, tmp)
        args = argparse.Namespace(raw=tmp / "bundle", reference=reference, output=tmp / "again", workers=4)
        if not summarize.summarize(args):
            raise ValueError("archived bundle does not pass acceptance")
        fixed = summarize.read_build_identity(tmp / "bundle")[0]["route"] == summarize.FIXED_ROUTE
        for name in FIXED_TABLES if fixed else TABLES:
            if (tmp / "again" / name).read_bytes() != (tmp / "summary" / name).read_bytes():
                raise ValueError(f"archived {name} differs from the new judgement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in (("pack", ("bundle", "summary", "archive")), ("verify", ("archive", "reference"))):
        sub = commands.add_parser(command)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "pack":
            print(pack(args.bundle, args.summary, args.archive))
        else:
            verify(args.archive, args.reference)
            print("device evidence: PASS")
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
