import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "check_repository.py"


class RepositoryLayoutTest(unittest.TestCase):
    def run_checker(self, root: Path) -> subprocess.CompletedProcess[str]:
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
            for path in ("contracts", "src/dsp", "src/host", "src/rpc", "tools", "tests", "docs", "artifacts"):
                (root / path).mkdir(parents=True, exist_ok=True)
            forbidden = root / "docs" / "stages" / "old.md"
            forbidden.parent.mkdir(parents=True)
            forbidden.write_text("legacy\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "docs/stages/old.md"], check=True)
            result = self.run_checker(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("docs/stages", result.stdout)


if __name__ == "__main__":
    unittest.main()
