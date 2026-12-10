"""The summary passes a bundle only when every item of the acceptance contract holds."""
import array
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import summarize
from run_device import digest
from verify_bundle import manifest_inputs

# Same shapes as the real scenes with a handful of rows, so every case stays fast.
SCENES = {"short": (0, 2, 1), "long": (2, 4, 1), "prefill": (0, 2, 2)}
SOURCES = ("scripts/build.sh", "src/dynamic/dsp/decoder_block.c", "src/dynamic/dsp/linear_hmx.c",
           "src/dynamic/host/benchmark.c")
PAIR = ("decoder_block_host", "libqcs_decoder_block_skel.so")
THERMAL = "/sys/class/thermal/thermal_zone0 fake 30000\n"
CPUFREQ = "/sys/devices/system/cpu/cpufreq/policy0 walt 300000 300000 2016000\n"
ENVIRONMENT = THERMAL + CPUFREQ + "\nDECODER_BLOCK_ENV_RC=0\n"


def build_identity():
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lines = [f"source_commit {commit}", "route dynamic_a16_v1", "performance_profile regression_default",
             "dsp_flags -O2", "host_flags -O2"]
    for name in SOURCES:
        data = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{name}"])
        lines.append(f"{hashlib.sha256(data).hexdigest()}  /elsewhere/{name}")
    lines += [f"{hashlib.sha256(n.encode()).hexdigest()}  {n}" for n in PAIR]
    return "\n".join(lines) + "\n"


def values(rows, width):
    return array.array("f", [1.0]) * (rows * width)


def fake_run(root, mode="formal", step_ns=1000):
    run, reference = root / "run", root / "ref"
    run.mkdir()
    total = 1 if mode == "smoke" else 6
    manifest = manifest_inputs(ROOT / "artifacts/manifest.sha256")
    pair = {n: hashlib.sha256(n.encode()).hexdigest() for n in PAIR}
    hashes = "".join(f"{h}  {n}\n" for n, h in {**pair, **manifest}.items())
    (run / "inputs.sha256").write_text(hashes)
    (run / "device-inputs.sha256").write_text(hashes)
    (run / "build-identity.txt").write_text(build_identity())
    device = json.loads(summarize.CONTRACT.read_text())["device"]
    (run / "device.txt").write_text(f"kalama\n{device['fingerprint']}\naarch64\n")
    (run / "serial.sha256").write_text(device["serial_sha256"] + "\n")
    (run / "env-before.txt").write_text(ENVIRONMENT)
    (run / "env-after.txt").write_text(ENVIRONMENT)
    (run / "completed.txt").write_text(f"{mode} short long prefill\n")
    outputs = []
    for scene, (first, end, batch) in SCENES.items():
        raw, ref = run / scene / "raw", reference / scene
        raw.mkdir(parents=True)
        ref.mkdir(parents=True)
        (run / scene / "console.txt").write_text("DECODER_BLOCK_RC=0\n")
        calls = [("initial", 0, l, 1) for l in range(first)]
        for rep in range(total):
            calls += [("measured", rep, l, batch) for l in range(first, end, batch)]
            calls += [("next", rep, end, 1)] if scene == "prefill" else []
        lines = ["phase	rep	L	T	start_ns	end_ns	transport	status	magic	backend	workers	length	ok"]
        lines += [f"{p}	{r}	{l}	{t}	{2 * step_ns * i + 1}	{2 * step_ns * i + 1 + step_ns}	0	0	{0x57374231}	2	4	{l + t}	1"
                  for i, (p, r, l, t) in enumerate(calls)]
        (raw / "steps.tsv").write_text("\n".join(lines) + "\n")
        extra = int(scene == "prefill")
        for tensor, width in (("y", 896), ("k", 128), ("v", 128)):
            rows = end - first + (extra if tensor != "y" else 0)
            (ref / f"{tensor}.f32").write_bytes(values(end + extra, width).tobytes())
            outputs.append(f"{scene}/{tensor}.f32")
            for rep in range(total):
                (raw / f"rep{rep}.{tensor}.f32").write_bytes(values(rows, width).tobytes())
            if first and tensor != "y":
                (raw / f"rep0.initial_{tensor}.f32").write_bytes(values(first, width).tobytes())
        for rep in range(total if extra else 0):
            (raw / f"rep{rep}.next_y.f32").write_bytes(values(1, 896).tobytes())
    lines = [f"{digest(ROOT / 'tools/dynamic/decoder_block_ref.cpp')}  decoder_block_ref.cpp"]
    lines += [f"{h}  {n}" for n, h in manifest.items()]
    lines += [f"{digest(reference / n)}  {n}" for n in outputs]
    (reference / "reference.sha256").write_text("\n".join(lines) + "\n")


def judge(root, workers=4, contract=None, target_contract=None):
    args = argparse.Namespace(raw=root / "run", reference=root / "ref", output=root / "out", workers=workers)
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.dict(summarize.SCENES, SCENES, clear=True))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for value, name, filename in ((contract, "CONTRACT", "acceptance.json"),
                                      (target_contract, "TARGET_CONTRACT", "qnn_target.json")):
            if value is not None:
                path = root / filename
                path.write_text(json.dumps(value))
                stack.enter_context(mock.patch.object(summarize, name, path))
        accepted = summarize.summarize(args)
    rows = (root / "out/verdict.tsv").read_text().splitlines()[1:]
    rows += (root / "out/targets.tsv").read_text().splitlines()[1:]
    return accepted, dict(row.split("\t")[:2] for row in rows)


def failed(verdict):
    return {item for item, status in verdict.items() if status == "FAIL" and item != "acceptance"}


def perturb(path, index, delta):
    data = array.array("f", path.read_bytes())
    data[index] += delta
    path.write_bytes(data.tobytes())


def replace(path, old, new):
    path.write_text(path.read_text().replace(old, new))


class AcceptanceTest(unittest.TestCase):
    def case(self, mutate=None, **options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root, **options)
            if mutate:
                mutate(root)
            return judge(root)

    def test_complete_formal_run_passes_and_names_unmeasured_items(self):
        accepted, verdict = self.case()
        self.assertTrue(accepted, verdict)
        self.assertEqual(verdict["acceptance"], "PASS")
        self.assertEqual(verdict["power"], "NOT_MEASURED")
        self.assertEqual(verdict["target.short"], "TARGET_NOT_APPLICABLE")
        self.assertEqual(verdict["target.long"], "TARGET_NOT_APPLICABLE")
        self.assertEqual(verdict["target.prefill"], "TARGET_NOT_APPLICABLE")

    def test_target_rows_are_bound_to_the_target_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root)
            judge(root)
            rows = (root / "out/targets.tsv").read_text().splitlines()
            self.assertEqual(rows[0].split("\t"),
                             ["item", "status", "observed", "limit", "contract_sha256"])
            self.assertEqual({row.split("\t")[4] for row in rows[1:]},
                             {digest(summarize.TARGET_CONTRACT)})

    def test_each_violation_fails_its_item(self):
        cases = {
            "y beyond limit": ("accuracy.short", lambda r: perturb(r / "run/short/raw/rep3.y.f32", 0, 0.01)),
            "next_y": ("accuracy.prefill", lambda r: perturb(r / "run/prefill/raw/rep5.next_y.f32", 5, 0.01)),
            "one kv bit": ("kv.long", lambda r: perturb(r / "run/long/raw/rep0.initial_v.f32", 1, 2e-7)),
            "other firmware": ("device", lambda r: replace(r / "run/device.txt", "/328:", "/329:")),
            "other unit": ("device", lambda r: (r / "run/serial.sha256").write_text("0" * 64 + "\n")),
            "no serial": ("device", lambda r: (r / "run/serial.sha256").unlink()),
            "environment adb error": ("environment", lambda r: (r / "run/env-before.txt").write_text(
                "error: device offline\n\nDECODER_BLOCK_ENV_RC=1\n")),
            "environment partial": ("environment", lambda r: replace(r / "run/env-after.txt", "ENV_RC=0", "ENV_RC=1")),
            "no temperature": ("environment", lambda r: replace(r / "run/env-after.txt", THERMAL, "")),
            "no frequency": ("environment", lambda r: replace(r / "run/env-after.txt", CPUFREQ, "")),
            "variant build": ("build", lambda r: replace(r / "run/build-identity.txt", "dsp_flags -O2",
                                                         "dsp_flags -O2 -DDECODER_BLOCK_ATTN_FORCE_SCALAR")),
            "missing HMX source": ("build", lambda r: replace(
                r / "run/build-identity.txt",
                next(line + "\n" for line in build_identity().splitlines()
                     if line.endswith("src/dynamic/dsp/linear_hmx.c")),
                "")),
            "uncommitted source": ("build", lambda r: replace(r / "run/build-identity.txt",
                                                              build_identity().splitlines()[6][:64], "0" * 64)),
            "inputs": ("inputs", lambda r: [replace(r / "run" / f, "weights.bin", "other.bin")
                                            for f in ("inputs.sha256", "device-inputs.sha256")]),
            "reference": ("reference", lambda r: replace(r / "ref/reference.sha256", "  long/y.f32", "  long/x.f32")),
            "environment": ("environment", lambda r: (r / "run/env-after.txt").unlink()),
        }
        for name, (item, mutate) in cases.items():
            with self.subTest(name=name):
                accepted, verdict = self.case(mutate)
                self.assertFalse(accepted)
                self.assertEqual(failed(verdict), {item})

    def test_old_hvx_backend_is_not_accepted_as_the_dynamic_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root)
            replace(root / "run/short/raw/steps.tsv",
                    f"\t{0x57374231}\t2\t4\t", f"\t{0x57374231}\t1\t4\t")
            with self.assertRaisesRegex(ValueError, "short: invalid invocation"):
                judge(root)

    def build_row(self, mutate=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root)
            if mutate:
                mutate(root / "run/build-identity.txt")
            accepted, verdict = judge(root)
            rows = (root / "out/verdict.tsv").read_text().splitlines()
            return accepted, verdict, [row for row in rows if row.startswith("build\t")]

    def test_legacy_identity_is_the_dynamic_route_with_an_unchanged_build_row(self):
        def legacy(path):
            replace(path, "route dynamic_a16_v1\n", "")
            replace(path, "performance_profile regression_default\n", "")

        commit = build_identity().split()[1]
        accepted, verdict, row = self.build_row(legacy)
        self.assertTrue(accepted, verdict)
        self.assertEqual(row, [f"build\tPASS\t{commit}\t"])
        self.assertEqual(self.build_row()[2], row)

    def test_bad_route_identity_fails_the_build_item(self):
        cases = {
            "route alone": lambda p: replace(p, "performance_profile regression_default\n", ""),
            "profile alone": lambda p: replace(p, "route dynamic_a16_v1\n", ""),
            "unknown route": lambda p: replace(p, "route dynamic_a16_v1", "route other"),
            "legacy variant": lambda p: [replace(p, "route dynamic_a16_v1\n", ""),
                                         replace(p, "performance_profile regression_default\n", ""),
                                         replace(p, "dsp_flags -O2", "dsp_flags -O2 -DDECODER_BLOCK_MT_AB")],
            "dynamic variant": lambda p: replace(p, "host_flags -O2", "host_flags -O2 -DDECODER_BLOCK_MT_AB"),
            "fixed without its flag": lambda p: replace(p, "route dynamic_a16_v1",
                                                        "route qnn_aligned_fixed_a16_v1"),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                accepted, verdict, _ = self.build_row(mutate)
                self.assertFalse(accepted)
                self.assertEqual(verdict["build"], "FAIL")

    def test_fixed_route_uses_its_own_contract_and_cannot_pass(self):
        def fixed(path):
            replace(path, "route dynamic_a16_v1", "route qnn_aligned_fixed_a16_v1")
            for field in ("dsp_flags", "host_flags"):
                replace(path, f"{field} -O2", f"{field} -O2 -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16")

        accepted, verdict, _ = self.build_row(fixed)
        self.assertFalse(accepted)
        self.assertEqual(verdict["build"], "FAIL")  # Its recorded sources are those of the dynamic route.
        self.assertEqual(verdict["acceptance"], "FAIL")
        # A dynamic-shaped bundle is never judged by the dynamic items.
        self.assertFalse([item for item in verdict if item.startswith(("accuracy.", "kv.", "performance."))])

    def test_slow_run_fails_performance(self):
        # Two calls of 3 s each exceed every scene limit; prefill has one measured and one next call.
        accepted, verdict = self.case(step_ns=3000000000)
        self.assertFalse(accepted)
        self.assertEqual(failed(verdict), {"performance.short", "performance.long", "performance.prefill"})

    def test_smoke_run_is_not_accepted(self):
        accepted, verdict = self.case(mode="smoke")
        self.assertFalse(accepted)
        self.assertEqual(failed(verdict), {"collection", "performance.short", "performance.long",
                                           "performance.prefill"})

    def test_worker_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_run(Path(tmp))
            with self.assertRaises(ValueError):
                judge(Path(tmp), workers=2)

    def test_command_exits_non_zero(self):
        # The real scene sizes do not match the tiny fixture, so the command must fail.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_run(root)
            run = subprocess.run([sys.executable, str(ROOT / "tools/common/summarize.py"), str(root / "run"),
                                  str(root / "ref"), str(root / "out")], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)


class FixedNumericTest(unittest.TestCase):
    LIMITS = {"max_relative_l2": 0.02, "max_median_relative_l2": 0.005, "max_abs": 3.0}

    def judge(self, measured, limits=LIMITS):
        # Three rows of two codes; real = 1 * (code - 10), so every expected row is {100, 100}.
        return summarize.judge_fixed_numeric(measured, [110] * 6, [{"scale": 1.0, "offset": -10}] * 3, 2, limits)

    def test_identical_output_passes(self):
        self.assertEqual(self.judge([110] * 6), (True, 0.0, 0.0, 0.0, 0))

    def test_row_and_absolute_limits_reject_a_row(self):
        passed, worst, middle, largest, rejected = self.judge([113, 113] + [110] * 4)
        self.assertEqual((passed, middle, largest, rejected), (False, 0.0, 3.0, 1))
        self.assertAlmostEqual(worst, 0.03)
        self.assertEqual(self.judge([114] + [110] * 5, dict(self.LIMITS, max_relative_l2=1.0))[4], 1)

    def test_median_limit_catches_drift_below_the_row_limit(self):
        passed, _, middle, _, rejected = self.judge([111] * 6)
        self.assertEqual((passed, rejected), (False, 0))
        self.assertAlmostEqual(middle, 0.01)

    def test_size_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.judge([110] * 4)

    def test_contract_names_every_output(self):
        numeric = json.loads(summarize.FIXED_CONTRACT.read_text())["numeric"]
        self.assertEqual(set(numeric["tensors"]), {"hidden_out", "k_out", "v_out"})


class QnnTargetTest(unittest.TestCase):
    FIXED = "qnn_aligned_fixed_a16_v1"

    def status(self, route=FIXED, profile="balanced", gap=0.05, observed=105.0, registered=("q.tar.gz",),
               **changes):
        contract = json.loads(summarize.TARGET_CONTRACT.read_text())
        entry = {"baseline_ms": 100.0, "qualified": True, "evidence": "qnn-evidence/q.tar.gz",
                 "qualification": {"identity": "PASS", "numeric": "PASS", "collection": "PASS"}}
        entry.update(changes)
        contract["profiles"]["balanced"] = {"allowed_gap": gap, "scenes": {s: entry for s in summarize.SCENES}}
        rows = summarize.judge_qnn_targets(route, profile, {s: observed for s in summarize.SCENES},
                                           contract, {name: "0" * 64 for name in registered})
        self.assertEqual([row[0] for row in rows], ["target." + s for s in summarize.SCENES])
        self.assertEqual(len({row[1] for row in rows}), 1)
        return rows[0][1]

    def test_route_is_checked_first(self):
        self.assertEqual(self.status("dynamic_a16_v1", "regression_default"), "TARGET_NOT_APPLICABLE")
        self.assertEqual(self.status(None, None), "TARGET_NOT_APPLICABLE")

    def test_anything_unfrozen_is_pending(self):
        for changes in ({"gap": None}, {"profile": "other"}, {"profile": "latency"}, {"qualified": False},
                        {"baseline_ms": None}, {"baseline_ms": 0}, {"evidence": None},
                        {"evidence": "evidence/q.tar.gz"}, {"registered": ()},
                        {"qualification": {"identity": "PASS", "numeric": "PENDING", "collection": "PASS"}}):
            with self.subTest(changes=changes):
                self.assertEqual(self.status(**changes), "TARGET_PENDING")

    def test_qualified_values_use_the_profile_gap(self):
        self.assertEqual(self.status(observed=105.0), "TARGET_MET")
        self.assertEqual(self.status(observed=105.001), "TARGET_MISSED")

    def test_checked_in_contract_keeps_unfrozen_gaps_pending(self):
        contract = json.loads(summarize.TARGET_CONTRACT.read_text())
        self.assertNotIn("allowed_gap", contract)
        evidence = summarize.manifest_group(summarize.ROOT / "artifacts/manifest.sha256", "qnn-evidence")
        for profile in ("balanced", "latency"):
            self.assertIsNone(contract["profiles"][profile]["allowed_gap"])
            for entry in contract["profiles"][profile]["scenes"].values():
                if entry["qualified"]:
                    self.assertGreater(entry["baseline_ms"], 0)
                    self.assertEqual(set(entry["qualification"].values()), {"PASS"})
                    self.assertTrue(entry["evidence"].startswith("qnn-evidence/"))
                    self.assertIn(entry["evidence"].split("/", 1)[1], evidence)
                else:
                    self.assertIsNone(entry["baseline_ms"])
            rows = summarize.judge_qnn_targets(self.FIXED, profile, {s: 1.0 for s in summarize.SCENES}, contract, evidence)
            self.assertEqual({row[1] for row in rows}, {"TARGET_PENDING"})
        legacy = contract["legacy_candidates"]["legacy_burst_no_polling"]["scenes"]
        self.assertEqual(legacy["short"], {"baseline_ms": 679.945, "status": "NUMERIC_REJECTED"})


if __name__ == "__main__":
    unittest.main()
