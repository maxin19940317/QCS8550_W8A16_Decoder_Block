"""Collect a fixed-route bundle through a fake adb and judge it: identity, repeats and the numeric limits."""
import argparse
import array
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import evidence as archives
import summarize
from verify_bundle import manifest_group, manifest_inputs

# The real tensor widths with a handful of rows.
SCENES = {"short": (0, 2), "long": (3968, 3970)}
PAIR = ("decoder_block_host", "libqcs_decoder_block_skel.so")
IMAGES = ("fixed_weights.bin", "fixed_c512.bin", "fixed_c4096.bin", "fixed_prefix_k.u16", "fixed_prefix_v.u16")
FAKE = """#!/usr/bin/env python3
import hashlib, json, os, shutil, sys
from pathlib import Path
verb, *args = sys.argv[3:]
root = Path(os.environ['DECODER_BLOCK_FAKE_ROOT'])
device = json.loads(os.environ['DECODER_BLOCK_DEVICE'])
if verb == 'get-serialno':
    print('FAKESERIAL')
elif verb == 'push':
    shutil.copyfile(args[0], root / Path(args[1]).name)
elif verb == 'shell':
    cmd = args[0]
    if 'getprop' in cmd:
        print('kalama\\n%s\\naarch64' % device['fingerprint'])
    elif 'sha256sum ' in cmd:
        for name in cmd.partition('sha256sum ')[2].split():
            value = hashlib.sha256((root/name).read_bytes()).hexdigest()
            if os.environ.get('DECODER_BLOCK_CORRUPT_HASH') == name:
                value = '0' * 64
            print(value + '  ' + name)
    elif 'timeout ' in cmd:
        if ' prefill ' in cmd:
            required = {'decoder_block_host', 'libqcs_decoder_block_skel.so', 'fixed_weights.bin',
                        'fixed_t512.bin', 'hidden_short.f32', 'hidden_next.f32'}
            forbidden = {'fixed_c4096.bin', 'fixed_prefix_k.u16', 'fixed_prefix_v.u16', 'hidden_long.f32'}
            if not required.issubset({p.name for p in root.iterdir()}) or forbidden & {p.name for p in root.iterdir()}:
                sys.exit(9)
        print('DECODER_BLOCK_RC=0')
    elif 'thermal_zone' in cmd:
        print('/sys/class/thermal/thermal_zone0 fake 30000')
        print('/sys/devices/system/cpu/cpufreq/policy0 walt 300000 300000 2016000')
elif verb == 'pull':
    shutil.copytree(str(root / 'outputs' / Path(args[0]).name), args[1])
"""


def outputs(directory, first, end, total):
    directory.mkdir(parents=True)
    lines = ["phase\trep\tL\tT\tstart_ns\tend_ns\ttransport\tstatus\tmagic\tbackend\tworkers\tlength\tok"]
    calls = [(rep, l) for rep in range(total) for l in range(first, end)]
    lines += ["measured\t{}\t{}\t1\t{}\t{}\t0\t0\t{}\t2\t4\t{}\t1".format(r, l, 10 * i + 1, 10 * i + 5, 0x57374231, l + 1)
              for i, (r, l) in enumerate(calls)]
    (directory / "steps.tsv").write_text("\n".join(lines) + "\n")
    for rep in range(total):
        for name, width in (("hidden_out", 896), ("k", 128), ("v", 128)):
            (directory / "rep{}.{}.u16".format(rep, name)).write_bytes(
                (array.array("H", [40000]) * ((end - first) * width)).tobytes())


def prefill_outputs(directory, total):
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["phase\trep\tL\tT\tstart_ns\tend_ns\ttransport\tstatus\tmagic\tbackend\tworkers\tlength\tok"]
    for rep in range(total):
        lines.append("measured\t{}\t0\t512\t1\t5\t0\t0\t{}\t2\t4\t512\t1".format(rep, 0x57374231))
        lines.append("measured\t{}\t512\t1\t6\t9\t0\t0\t{}\t2\t4\t513\t1".format(rep, 0x57374231))
        for prefix, rows in (("prefill", 512), ("next", 1)):
            for name, width in (("hidden_out", 896), ("k", 128), ("v", 128)):
                (directory / "rep{}.{}.{}.u16".format(rep, prefix, name)).write_bytes(
                    (array.array("H", [40000]) * (rows * width)).tobytes())
    (directory / "steps.tsv").write_text("\n".join(lines) + "\n")


class Evidence:
    def codes(self, scene, tensor):
        first, end = SCENES[scene]
        return array.array("H", [40000]) * ((end - first) * summarize.FIXED_WIDTHS[tensor])


class FixedRouteRunTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="decoder-fixed-test-", dir=str(ROOT / "build"))
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        fake = self.tmp / "adb"
        fake.write_text(FAKE)
        fake.chmod(0o755)
        for name in PAIR + IMAGES + ("fixed_t512.bin", "hidden_short.f32", "hidden_long.f32", "hidden_next.f32"):
            (self.tmp / name).write_text(name)
        commit = "0" * 40  # The judge reads "committed" sources from the working tree; see judge().
        flag = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16"
        lines = ["source_commit " + commit, "route qnn_aligned_fixed_a16_v1",
                 "performance_profile regression_default", "dsp_flags -O2 " + flag, "host_flags -O2 " + flag]
        for name in ("scripts/build.sh", "src/fixed/dsp/fixed_block.c", "src/fixed/dsp/fixed_kernels.c",
                     "src/fixed/host/fixed.c"):
            data = (ROOT / name).read_bytes()
            lines.append("{}  /elsewhere/{}".format(hashlib.sha256(data).hexdigest(), name))
        lines += ["{}  {}".format(hashlib.sha256(n.encode()).hexdigest(), n) for n in PAIR]
        (self.tmp / "build-identity.txt").write_text("\n".join(lines) + "\n")
        self.device = json.loads(summarize.CONTRACT.read_text())["device"]

    def collect(self, mode="formal", extra=("--fixed-inputs",), scenes=None, optimize=False, corrupt=None):
        fake_root = self.tmp / "device"
        total = 1 if mode == "smoke" else 6
        selected = tuple(scenes or SCENES)
        for scene in selected:
            if scene == "prefill":
                prefill_outputs(fake_root / "outputs" / scene, total)
            else:
                first, end = SCENES[scene]
                outputs(fake_root / "outputs" / scene, first, end, total)
        command = [sys.executable]
        if optimize:
            command.append("-O")
        command += [str(ROOT / "tools/common/run_device.py"), "--adb", str(self.tmp / "adb"),
                   "--transport", "7", "--build", str(self.tmp), "--inputs", str(self.tmp),
                   "--output", str(self.tmp / "run"), "--mode", mode]
        if scenes:
            command += ["--scenes", *scenes]
        command += [x for flag in extra for x in (flag, str(self.tmp))]
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=dict(os.environ, DECODER_BLOCK_FAKE_ROOT=str(fake_root),
                                       DECODER_BLOCK_DEVICE=json.dumps(self.device),
                                       DECODER_BLOCK_CORRUPT_HASH=corrupt or ""))

    def judge(self, status="READY", then=None):
        """Judge the collected bundle with the manifest and the device serial of this fixture."""
        run = self.tmp / "run"
        real = summarize.ROOT / "artifacts" / "manifest.sha256"
        contract = json.loads(summarize.FIXED_CONTRACT.read_text())
        contract["status"] = status
        fixed_contract = self.tmp / "fixed.json"
        fixed_contract.write_text(json.dumps(contract))
        base = json.loads(summarize.CONTRACT.read_text())
        base["device"]["serial_sha256"] = hashlib.sha256(b"FAKESERIAL").hexdigest()
        base_contract = self.tmp / "acceptance.json"
        base_contract.write_text(json.dumps(base))
        hashes = {n: hashlib.sha256(n.encode()).hexdigest() for n in IMAGES + ("hidden_short.f32", "hidden_long.f32")}
        self.assertEqual(set(manifest_group(real, "fixed")), set(IMAGES))
        self.assertIn("hidden_long.f32", manifest_inputs(real))
        output = self.tmp / "verdict"
        archive = self.tmp / contract["numeric"]["evidence"].split("/")[1]
        args = argparse.Namespace(raw=run, reference=archive, output=output, workers=4)

        @contextlib.contextmanager
        def evidence(_):
            yield Evidence()

        def git_show(command, **_):
            name = command[-1].split(":", 1)[1]
            return subprocess.CompletedProcess(command, 0, stdout=(ROOT / name).read_bytes())

        with mock.patch.dict(summarize.FIXED_SCENES, SCENES, clear=True), \
                mock.patch.object(summarize.subprocess, "run", git_show), \
                mock.patch.object(summarize, "FIXED_CONTRACT", fixed_contract), \
                mock.patch.object(summarize, "CONTRACT", base_contract), \
                mock.patch.object(summarize, "open_evidence", evidence), \
                mock.patch.object(summarize, "manifest_group",
                                  lambda path, prefix: {n: hashes[n] for n in IMAGES} if prefix == "fixed" else {}), \
                mock.patch.object(summarize, "manifest_inputs", lambda path: hashes), \
                contextlib.redirect_stdout(io.StringIO()):
            accepted = summarize.summarize(args)
            if then:
                then(archive)
        rows = (output / "verdict.tsv").read_text().splitlines()[1:]
        return accepted, {row.split("\t")[0]: row.split("\t")[1] for row in rows}

    def failed(self, verdict):
        return {item for item, status in verdict.items() if status == "FAIL" and item != "acceptance"}

    def test_formal_bundle_passes_only_with_a_ready_contract(self):
        run = self.collect()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((self.tmp / "run/completed.txt").read_text(), "formal short long\n")
        accepted, verdict = self.judge()
        self.assertTrue(accepted, verdict)
        self.assertEqual(verdict["numeric.long.v_out"], "PASS")
        self.assertEqual(verdict["repeat.short"], "PASS")
        (self.tmp / "verdict").rename(self.tmp / "first")
        accepted, verdict = self.judge(status="NOT_READY")
        self.assertFalse(accepted)
        self.assertEqual(self.failed(verdict), {"contract.not_ready"})

    def test_accepted_bundle_is_archived_and_judged_again(self):
        self.assertEqual(self.collect().returncode, 0)

        def round_trip(reference):
            packed = self.tmp / "fixed.tar.gz"
            line = archives.pack(self.tmp / "run", self.tmp / "verdict", packed)
            manifest = self.tmp / "manifest.sha256"
            manifest.write_text(line + "\n")
            with mock.patch.object(archives, "MANIFEST", manifest):
                archives.verify(packed, reference)

        accepted, verdict = self.judge(then=round_trip)
        self.assertTrue(accepted, verdict)

    def test_limit_repeat_and_identity_failures(self):
        def exceed(run):
            # Every repetition equally, so only the numeric item fails.
            for path in (run / "short/raw").glob("rep*.k.u16"):
                codes = array.array("H", path.read_bytes())
                codes[3] += 4000
                path.write_bytes(codes.tobytes())

        def differ(run):
            path = run / "long/raw/rep4.hidden_out.u16"
            codes = array.array("H", path.read_bytes())
            codes[0] += 1
            path.write_bytes(codes.tobytes())

        def other_binary(run):
            path = run / "inputs.sha256"
            text = path.read_text().replace(hashlib.sha256(PAIR[1].encode()).hexdigest(), "0" * 64)
            path.write_text(text)
            (run / "device-inputs.sha256").write_text(text)

        for change, expected in ((exceed, "numeric.short.k_out"), (differ, "repeat.long"), (other_binary, "build")):
            with self.subTest(change=change.__name__):
                self.setUp()
                run = self.collect()
                self.assertEqual(run.returncode, 0, run.stderr)
                change(self.tmp / "run")
                accepted, verdict = self.judge()
                self.assertFalse(accepted)
                self.assertEqual(self.failed(verdict), {expected})

    def test_fixed_images_are_required(self):
        run = self.collect(extra=())
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("--fixed-inputs", run.stderr)
        self.assertFalse((self.tmp / "run").exists())

    def test_prefill_pushes_only_the_combined_profile_inputs(self):
        identity = self.tmp / "build-identity.txt"
        identity.write_text(identity.read_text().replace(
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16",
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512"))
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                if (self.tmp / "run").exists():
                    import shutil
                    shutil.rmtree(self.tmp / "run")
                run = self.collect(mode="smoke", scenes=("prefill",), optimize=optimize)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual((self.tmp / "run/completed.txt").read_text(), "smoke prefill\n")
                command = (self.tmp / "run/prefill/command.txt").read_text()
                self.assertIn("timeout 3600", command)
                self.assertIn("decoder_block_host prefill smoke", command)
                raw = self.tmp / "run/prefill/raw"
                self.assertTrue((raw / "rep0.prefill.hidden_out.u16").is_file())
                self.assertTrue((raw / "rep0.next.v.u16").is_file())

    def test_prefill_memory_trace_requires_device_output(self):
        identity = self.tmp / "build-identity.txt"
        text = identity.read_text()
        text = text.replace("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16\n",
                            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512 "
                            "-DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE\n")
        identity.write_text(text)
        run = self.collect(mode="smoke", scenes=("prefill",))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("missing or empty device output", run.stderr)

    def test_prefill_memory_trace_is_collected(self):
        identity = self.tmp / "build-identity.txt"
        text = identity.read_text()
        text = text.replace("-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16\n",
                            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512 "
                            "-DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE\n")
        identity.write_text(text)
        trace = self.tmp / "device/outputs/prefill/memory-stages.tsv"
        trace.parent.mkdir(parents=True)
        trace.write_text("trace\n")
        run = self.collect(mode="smoke", scenes=("prefill",))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((self.tmp / "run/prefill/raw/memory-stages.tsv").read_text(), "trace\n")
    def test_prefill_fails_closed_on_identity_and_device_hash(self):
        identity = self.tmp / "build-identity.txt"
        original = identity.read_text()
        identity.write_text(original.replace(
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16",
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512"))
        run = self.collect(mode="smoke", scenes=("prefill",), corrupt="fixed_t512.bin")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("hashes differ", run.stderr)
        import shutil
        shutil.rmtree(self.tmp / "run")
        identity.unlink()
        run = self.collect(mode="smoke", scenes=("prefill",))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("build-identity", run.stderr)


if __name__ == "__main__":
    unittest.main()
