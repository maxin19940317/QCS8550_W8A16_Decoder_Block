"""Host-only protocol and build-preflight regressions; never accesses a device."""
import hashlib
import csv
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
spec = importlib.util.spec_from_file_location("rpc_probe_builder", HERE / "build_host.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="rpc-preflight-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.build = self.root / "candidate"
        self.inputs = self.root / "inputs"
        self.build.mkdir(); self.inputs.mkdir()
        fields = ["route qnn_aligned_fixed_a16_v1"]
        flags = "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512"
        fields += ["host_flags " + flags, "dsp_flags " + flags]
        for name in ("decoder_block_host", "libqcs_decoder_block_skel.so", "qcs_decoder_block_stub.c"):
            (self.build / name).write_bytes((name + " qcs_decoder_block_release").encode())
            fields.append(builder.digest(self.build / name) + "  " + name)
        for name in ("src/common/decoder_block.h", "src/common/qcs_decoder_block.idl", "src/fixed/rpc/service_fixed.c"):
            p = self.root / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(name.encode())
            fields.append(builder.digest(p) + "  " + str(p))
        (self.build / "qcs_decoder_block.h").write_text("int qcs_decoder_block_release(remote_handle64, int *);")
        (self.build / "build-identity.txt").write_text("\n".join(fields) + "\n")
        (self.root / "artifacts").mkdir()
        manifest = []
        for name, registered in builder.INPUTS.items():
            (self.inputs / name).write_bytes(name.encode())
            manifest.append(builder.digest(self.inputs / name) + "  " + registered)
        (self.root / "artifacts/manifest.sha256").write_text("\n".join(manifest) + "\n")

    def test_bound_build_and_inputs(self):
        self.assertEqual(len(builder.preflight(self.build, self.inputs, self.root)[1]), 3)

    def test_changed_abi_rejected(self):
        (self.root / "src/common/decoder_block.h").write_text("changed")
        with self.assertRaisesRegex(ValueError, "current source differs"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_changed_stub_rejected(self):
        (self.build / "qcs_decoder_block_stub.c").write_text("changed")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_smoke_hidden_rejected(self):
        (self.inputs / "hidden_short.f32").write_bytes(b"smoke")
        with self.assertRaisesRegex(ValueError, "not manifest-bound"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_response_flags_must_match(self):
        p = self.build / "build-identity.txt"
        p.write_text(p.read_text().replace("host_flags ", "host_flags -DDECODER_BLOCK_PROFILE "))
        with self.assertRaisesRegex(ValueError, "host/DSP decoder flags differ"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_dump_build_rejected(self):
        p = self.build / "build-identity.txt"
        p.write_text(p.read_text().replace("_T512\n", "_T512 -DDECODER_BLOCK_FIXED_T512_DUMP=1\n"))
        with self.assertRaisesRegex(ValueError, "dump builds are unsupported"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_old_generated_header_rejected(self):
        (self.build / "qcs_decoder_block.h").write_text("old header without release")
        with self.assertRaisesRegex(ValueError, "release missing"):
            builder.preflight(self.build, self.inputs, self.root)

    def test_old_generated_stub_rejected_even_when_hash_bound(self):
        p = self.build / "qcs_decoder_block_stub.c"
        old_hash = builder.digest(p)
        p.write_text("old stub without release")
        identity = self.build / "build-identity.txt"
        identity.write_text(identity.read_text().replace(old_hash, builder.digest(p)))
        with self.assertRaisesRegex(ValueError, "release missing"):
            builder.preflight(self.build, self.inputs, self.root)


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Path("/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0")
        if not shutil.which("gcc") or not cls.sdk.is_dir():
            raise unittest.SkipTest("gcc and local SDK headers required")
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="rpc-lifecycle-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.directory = Path(cls.temp.name)
        cls.binary = cls.directory / "fake_probe"
        subprocess.run(["gcc", "-std=c11", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror",
            "-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16", "-DDECODER_BLOCK_FIXED_T512",
            "-DRPC_LIFECYCLE_FAKE_RPC", "-I" + str(ROOT / "src/common"), "-I" + str(HERE / "fake_include"),
            "-isystem", str(cls.sdk / "incs"), "-isystem", str(cls.sdk / "incs/stddef"),
            str(HERE / "main.c"), str(HERE / "fake_rpc.c"), "-o", str(cls.binary)], check=True)
        cls.inputs = cls.directory / "inputs"; cls.inputs.mkdir()
        for name, size in (("fixed_weights.bin", 14960128), ("fixed_t512.bin", 16), ("hidden_short.f32", 1835008)):
            with (cls.inputs / name).open("wb") as stream: stream.truncate(size)

    def invoke(self, name, **env):
        out = self.directory / name
        result = subprocess.run([str(self.binary), str(self.inputs), str(out)], capture_output=True,
                                text=True, timeout=20, env=dict(os.environ, **env))
        return result, out

    def events(self, out):
        return {row["op"]: row for row in csv.DictReader(
            (line for line in (out / "events.tsv").read_text().splitlines() if not line.startswith("#")),
            delimiter="\t")}

    def test_busy_completion_retry_and_outputs(self):
        result, out = self.invoke("success")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(out.glob("*.u16"))), 30)
        self.assertEqual((out / "events.tsv").read_text().count("BUSY_OBSERVED"), 4)
        self.assertIn("BADSTATE_REFUSED", (out / "events.tsv").read_text())
        for tensor in ("hidden_out", "k", "v"):
            expected = hashlib.sha256((out / f"baseline.{tensor}.u16").read_bytes()).digest()
            for path in out.glob(f"*.{tensor}.u16"):
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), expected)

    def test_busy_read_wire_mutation_does_not_commit_public_outputs(self):
        result, out = self.invoke("mutate_read", FAKE_MUTATE_READ="1", FAKE_REMOTE_ERRORS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = self.events(out)["read_kv"]
        self.assertEqual((row["wire_changed"], row["outputs_unchanged"], row["public_committed"]), ("1", "1", "0"))
        self.assertEqual(row["result"], "BUSY_OBSERVED")
        self.assertEqual(len(list(out.glob("*.u16"))), 30)
        self.assertIn("serial_close rc=0", result.stderr)

    def test_busy_and_idle_run_wire_mutation_does_not_commit_public_outputs(self):
        result, out = self.invoke("mutate_run", FAKE_MUTATE_RUN="1", FAKE_REMOTE_ERRORS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        for op in ("run", "idle_cross_thread_run"):
            row = self.events(out)[op]
            self.assertEqual((row["wire_changed"], row["outputs_unchanged"], row["public_committed"]), ("1", "1", "0"))

    def test_valid_wire_envelope_with_transport_error_is_not_committed(self):
        result, out = self.invoke("forged_wire", FAKE_FORGE_RUN="1", FAKE_REMOTE_ERRORS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        for op in ("run", "idle_cross_thread_run"):
            row = self.events(out)[op]
            self.assertEqual((row["wire_changed"], row["outputs_unchanged"], row["public_committed"]), ("1", "1", "0"))

    def test_success_transport_invalid_envelope_fails_without_public_commit(self):
        result, out = self.invoke("bad_envelope", FAKE_INVALID_ENVELOPE="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        row = self.events(out)["run"]
        self.assertEqual((row["contender_rc"], row["wire_changed"], row["outputs_unchanged"], row["public_committed"]),
                         ("0", "1", "1", "0"))
        self.assertEqual(row["result"], "FAIL")

    def test_committed_kv_difference_still_fails_and_preserves_bytes(self):
        result, out = self.invoke("kv_corrupt", FAKE_MUTATE_READ="1", FAKE_CORRUPT_KV="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotEqual((out / "baseline.k.u16").read_bytes(), (out / "truncate.concurrent.k.u16").read_bytes())

    def test_serialized_transport_is_unverified(self):
        result, out = self.invoke("serialized", FAKE_SERIALIZE="1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("UNVERIFIED_NO_BUSY", (out / "events.tsv").read_text())

    def test_failed_serial_close_fails(self):
        result, _ = self.invoke("close_fail", FAKE_CLOSE_FAIL="1")
        self.assertEqual(result.returncode, 1, result.stderr)

    def test_release_transport_failure_never_raw_closes(self):
        result, out = self.invoke("release_transport_fail", FAKE_RELEASE_TRANSPORT_FAIL="1", FAKE_REMOTE_ERRORS="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("serial_release rc=-2147482611", result.stderr)
        self.assertIn("status=0 status_valid=0", result.stderr)
        self.assertNotIn("serial_close rc=", result.stderr)
        self.assertIn("SKIPPED_RELEASE_FAILED", (out / "events.tsv").read_text())

    def test_release_status_failure_never_raw_closes(self):
        result, out = self.invoke("release_status_fail", FAKE_RELEASE_STATUS_FAIL="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("status=7 status_valid=1", result.stderr)
        self.assertNotIn("serial_close rc=", result.stderr)
        self.assertIn("SKIPPED_RELEASE_FAILED", (out / "events.tsv").read_text())

    def test_existing_output_is_not_overwritten(self):
        out = self.directory / "existing"; out.mkdir()
        sentinel = out / "sentinel"; sentinel.write_text("keep")
        result = subprocess.run([str(self.binary), str(self.inputs), str(out)], capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_dsp_offset_busy_and_idle_badstate(self):
        result, out = self.invoke("dsp_codes", FAKE_REMOTE_ERRORS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (out / "events.tsv").read_text()
        self.assertEqual(text.count("BUSY_OBSERVED"), 4)
        self.assertIn("0x80000420", text)
        self.assertIn("0x8000040d", text)
        self.assertIn("BADSTATE_REFUSED", text)

    def test_original_primary_badstate_remains_failure(self):
        result, out = self.invoke("original_failure", FAKE_REMOTE_ERRORS="1",
                                  FAKE_PRIMARY_BADSTATE="1", FAKE_CLOSE_FAIL="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        text = (out / "events.tsv").read_text()
        self.assertIn("0x8000040d\t0x80000420\tBADSTATE\tITEMBUSY", text)
        self.assertIn("\tFAIL\t", text)
        self.assertNotIn("UNVERIFIED_NO_BUSY", text)
        self.assertIn("serial_close rc=-2147482611", result.stderr)

    def test_unknown_error_prefix_is_not_busy(self):
        result, out = self.invoke("unknown_prefix", FAKE_UNKNOWN_PREFIX="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        text = (out / "events.tsv").read_text()
        self.assertIn("0x90000420", text)
        self.assertNotIn("BUSY_OBSERVED", text)

    def test_idle_cross_thread_execution_is_failure(self):
        result, out = self.invoke("missing_owner", FAKE_ALLOW_CROSS_THREAD="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        text = (out / "events.tsv").read_text()
        self.assertIn("idle_cross_thread_run", text)
        self.assertNotIn("BADSTATE_REFUSED", text)
        row = self.events(out)["idle_cross_thread_run"]
        self.assertEqual(row["public_committed"], "1")


if __name__ == "__main__":
    unittest.main()
