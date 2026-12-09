import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tools" / "common" / "export_from_legacy.py"


def load_module():
    spec = importlib.util.spec_from_file_location("export_from_legacy", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load exporter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExportFromLegacyTest(unittest.TestCase):
    def make_repo(self, files: Dict[str, str]) -> Tuple[Path, str, tempfile.TemporaryDirectory]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "test"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
        for relative, content in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "fixture"], check=True, stdout=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        return root, commit, temporary

    def test_export_reads_commit_not_worktree(self) -> None:
        module = load_module()
        repo, commit, temporary = self.make_repo({"source.txt": "committed\n"})
        self.addCleanup(temporary.cleanup)
        (repo / "source.txt").write_text("dirty\n", encoding="utf-8")
        with tempfile.TemporaryDirectory() as output:
            records = module.export_files(repo, commit, {"source.txt": "new.txt"}, Path(output))
            self.assertEqual((Path(output) / "new.txt").read_text(encoding="utf-8"), "committed\n")
            self.assertEqual(records[0].source_path, "source.txt")

    def test_wrong_commit_is_rejected(self) -> None:
        module = load_module()
        repo, _, temporary = self.make_repo({"source.txt": "content\n"})
        self.addCleanup(temporary.cleanup)
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaises(module.ExportError):
                module.export_files(repo, "0" * 40, {"source.txt": "new.txt"}, Path(output))

    def test_missing_member_is_rejected(self) -> None:
        module = load_module()
        repo, commit, temporary = self.make_repo({"source.txt": "content\n"})
        self.addCleanup(temporary.cleanup)
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaises(module.ExportError):
                module.export_files(repo, commit, {"missing.txt": "new.txt"}, Path(output))

    def test_duplicate_destination_is_rejected(self) -> None:
        module = load_module()
        with self.assertRaises(module.ExportError):
            module.validate_entries([("one", "same"), ("two", "same")])


if __name__ == "__main__":
    unittest.main()
