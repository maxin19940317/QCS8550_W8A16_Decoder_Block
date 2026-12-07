"""The summary accepts only invocations that report the expected worker count."""
import array
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import summarize


def fake_run(root, workers):
    (root / "run").mkdir()
    (root / "run/completed.txt").write_text("smoke short long prefill\n")
    for scene, (first, end, batch) in summarize.SCENES.items():
        raw, ref = root / "run" / scene / "raw", root / "ref" / scene
        raw.mkdir(parents=True)
        ref.mkdir(parents=True)
        calls = [("initial", l, 1) for l in range(first)]
        calls += [("measured", l, batch) for l in range(first, end, batch)]
        calls += [("next", end, 1)] if scene == "prefill" else []
        lines = ["phase	rep	L	T	start_ns	end_ns	transport	status	magic	backend	workers	length	ok"]
        lines += [f"{p}	0	{l}	{t}	{2 * i + 1}	{2 * i + 2}	0	0	{0x57374231}	1	{workers}	{l + t}	1"
                  for i, (p, l, t) in enumerate(calls)]
        (raw / "steps.tsv").write_text("\n".join(lines) + "\n")
        extra = int(scene == "prefill")
        zeros = lambda rows, width: array.array("f", bytes(rows * width * 4)).tobytes()
        for tensor, width in (("y", 896), ("k", 128), ("v", 128)):
            rows = end - first + (extra if tensor != "y" else 0)
            (ref / f"{tensor}.f32").write_bytes(zeros(end + extra, width))
            (raw / f"rep0.{tensor}.f32").write_bytes(zeros(rows, width))
            if first and tensor != "y":
                (raw / f"rep0.initial_{tensor}.f32").write_bytes(zeros(first, width))
        if extra:
            (raw / "rep0.next_y.f32").write_bytes(zeros(1, 896))


class WorkerCheckTest(unittest.TestCase):
    def test_worker_count(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "summarize.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root, 4)
            for name, extra, ok in (("match", ["--workers", "4"], True), ("default", [], True),
                                    ("other", ["--workers", "2"], False)):
                with self.subTest(name=name):
                    run = subprocess.run([sys.executable, str(script), str(root / "run"), str(root / "ref"),
                                          str(root / name), *extra], capture_output=True, text=True)
                    self.assertEqual(run.returncode == 0, ok, run.stderr)


if __name__ == "__main__":
    unittest.main()
