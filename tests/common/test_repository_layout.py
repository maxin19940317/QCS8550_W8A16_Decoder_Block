import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ["artifacts", "scripts"] + [
    "{}/{}".format(top, route)
    for top in ("src", "tools", "tests", "contracts", "docs")
    for route in ("common", "dynamic", "fixed")
]
CHECKER = ROOT / "tools" / "common" / "check_repository.py"


class RepositoryLayoutTest(unittest.TestCase):
    def run_checker(self, root: Path) -> Any:
        return subprocess.run(
            [sys.executable, str(CHECKER), str(root)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def test_current_repository_is_valid(self) -> None:
        result = self.run_checker(ROOT)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_forbidden_tracked_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            forbidden = root / "docs" / "stages" / "old.md"
            forbidden.parent.mkdir(parents=True)
            forbidden.write_text("legacy\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "docs/stages/old.md"], check=True)
            result = self.run_checker(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("docs/stages", result.stdout)

    def test_file_outside_route_trees_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            for stray in ("src/stray.c", "tools/dynamic_or_fixed.py", "tests/unit/test_stray.py"):
                (root / stray).parent.mkdir(parents=True, exist_ok=True)
                (root / stray).write_text("x\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(root), "add", stray], check=True)
            result = self.run_checker(root)
            self.assertNotEqual(result.returncode, 0)
            for stray in ("src/stray.c", "tools/dynamic_or_fixed.py", "tests/unit/test_stray.py"):
                self.assertIn("path outside common/dynamic/fixed: " + stray, result.stdout)

    def test_files_inside_route_trees_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            for ok in ("src/fixed/dsp/a.c", "docs/design.md", "tests/run_all.sh", "contracts/common/x.md"):
                (root / ok).parent.mkdir(parents=True, exist_ok=True)
                (root / ok).write_text("x\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(root), "add", ok], check=True)
            result = self.run_checker(root)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_unstaged_move_is_checked_at_its_worktree_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            old = root / "docs/design/review.pdf"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"review")
            subprocess.run(["git", "-C", str(root), "add", "docs/design/review.pdf"], check=True)
            new = root / "docs/common/design/review.pdf"
            new.parent.mkdir(parents=True)
            old.rename(new)

            result = self.run_checker(root)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_untracked_experiment_and_quoted_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(root), "config", "core.quotePath", "true"], check=True)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            for name in ("probe.c", "\u6d4b\u8bd5.c", "line\nbreak.c"):
                with self.subTest(name=name):
                    stray = root / "src/qwen_w8a16_v2" / name
                    stray.parent.mkdir(parents=True, exist_ok=True)
                    stray.write_bytes(b"experiment\n")
                    result = self.run_checker(root)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("path outside common/dynamic/fixed: src/qwen_w8a16_v2/" + name,
                                  result.stdout)
                    stray.unlink()

    def test_ignored_archive_is_allowed_but_tracked_build_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
            for path in REQUIRED:
                (root / path).mkdir(parents=True, exist_ok=True)
            (root / ".gitignore").write_text("/build/\n", encoding="utf-8")
            archive = root / "build/archive/qwen_w8a16_v2/probe.c"
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"experiment\n")
            result = self.run_checker(root)
            self.assertEqual(result.returncode, 0, result.stdout)
            subprocess.run(["git", "-C", str(root), "add", "-f", str(archive)], check=True)
            result = self.run_checker(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("forbidden tracked path: build/archive/qwen_w8a16_v2/probe.c", result.stdout)


if __name__ == "__main__":
    unittest.main()
