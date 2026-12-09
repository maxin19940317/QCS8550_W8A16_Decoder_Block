"""The QNN numeric contract comes only from committed bytes and fails closed on a bad table."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import import_qnn_numeric_contract as module

HEADER = "tensor\tclass\troot\tcalib_min\tcalib_max\tmin\tmax\tscale\toffset\n"


def row(tensor, kind="own", root=None, scale="0.1", offset="-1"):
    return "\t".join((tensor, kind, root or tensor, "0", "1", "0", "1", scale, offset)) + "\n"


def table(*rows):
    return (HEADER + "".join(rows)).encode()


def fixture_files():
    files = {path: "fixture {}\n".format(path) for path in module.ALLOWLIST}
    classes = "graph\ttensor\tclass\troot\tscale\toffset\n" + "".join(
        "{}\t{}\town\t{}\t0.1\t-1\n".format(label, name, name)
        for label, kind in (("stateful", "stateful"), ("L0", "l0")) for name in module.graph_tensors(kind))
    converted = "graph\ttensor\tdtype\tscale\toffset\n" + "".join(
        "{}\t{}_expand_converted_UFIXED_POINT_8\t0x408\t0.5\t-3\n".format(graph, side)
        for graph in ("stateful", "L0", "control") for side in ("k", "v"))
    for scene in ("c512", "c4096"):
        for graph in ("l0", "stateful"):
            files[module.activation_path(scene, graph)] = HEADER + "".join(
                row(name) for name in module.graph_tensors(graph))
        files[module.STEP_A + scene + "_classes.tsv"] = classes
        files[module.STEP_A + scene + "_converted8.tsv"] = converted
    files[module.CONSTANTS_TSV] = "constant\tdtype\tscale\n" + "".join(
        "{}\t{}\t0\n".format(name, module.DTYPE_CODES[spec[0]])
        for name, spec in module.CONSTANTS.items() if name.endswith(("_weight", "_gamma", "_bias")))
    files[module.QREF] = "".join("'{}'\n".format(name) for name in module.CONSTANTS)
    files[module.REPORT] = "679.945 923.138 NUMERIC_REJECTED\n"
    return files


class ImporterTest(unittest.TestCase):
    def repository(self, files):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name)
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.check_call(git + ["init", "-q"])
        for name, text in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
        subprocess.check_call(git + ["add", "-A"])
        subprocess.check_call(git + ["commit", "-q", "-m", "fixture"])
        commit = subprocess.check_output(git + ["rev-parse", "HEAD"], universal_newlines=True).strip()
        pinned = {name: hashlib.sha256(files[name].encode()).hexdigest()
                  for name in module.PINNED if name in files}
        return repo, commit, pinned

    def test_output_is_deterministic_and_ignores_the_worktree(self):
        repo, commit, pinned = self.repository(fixture_files())
        first = module.build_contract(repo, commit, pinned)
        (repo / module.activation_path("c512", "l0")).write_text("dirty")
        second = module.build_contract(repo, commit, pinned)
        self.assertEqual(first, second)
        module.write_contract(repo / "a.json", first)
        module.write_contract(repo / "b.json", second)
        self.assertEqual((repo / "a.json").read_bytes(), (repo / "b.json").read_bytes())

    def test_missing_file_wrong_commit_and_changed_pin_are_rejected(self):
        files = fixture_files()
        del files[module.QREF]
        repo, commit, pinned = self.repository(files)
        with self.assertRaisesRegex(module.ContractError, "cannot read"):
            module.build_contract(repo, commit, pinned)
        repo, commit, pinned = self.repository(fixture_files())
        with self.assertRaisesRegex(module.ContractError, "cannot read"):
            module.build_contract(repo, "0" * 40, pinned)
        with self.assertRaisesRegex(module.ContractError, "hash differs"):
            module.build_contract(repo, commit, dict(pinned, **{module.REPORT: "0" * 64}))

    def test_bad_tables_are_rejected(self):
        cases = {
            "scale": [row("a", scale="0")],
            "scale ": [row("a", scale="nan")],
            "scale  ": [row("a", scale="-0.1")],
            "offset": [row("a", offset="1")],
            "offset ": [row("a", offset="-65536")],
            "offset  ": [row("a", offset="-1.5")],
            "duplicate": [row("a"), row("a")],
            "missing root": [row("a", "inherited", "missing")],
            "cycle": [row("a", "inherited", "b"), row("b", "inherited", "a")],
            "differs from its root": [row("a"), row("b", "inherited", "a", scale="0.2")],
        }
        for message, rows in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(module.ContractError, message.strip()):
                module.parse_activation_tsv(table(*rows))

    def test_failed_write_keeps_the_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contract.json"
            path.write_text("old")
            with self.assertRaises(TypeError):
                module.write_contract(path, {"bad": object()})
            self.assertEqual(path.read_text(), "old")
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["contract.json"])


class GraphTest(unittest.TestCase):
    def test_missing_or_extra_tensor_is_rejected(self):
        names = module.graph_tensors("l0")
        module.check_graph("l0", names)
        for changed in (names[:-1], names + ["extra"]):
            with self.assertRaisesRegex(module.ContractError, "differ"):
                module.check_graph("l0", changed)

    def test_layout_reorders_keep_their_encoding(self):
        contract = json.loads((ROOT / "contracts/fixed/qnn_aligned_numeric.json").read_text())
        for scenario in ("short_stateful", "long_stateful"):
            tensors = contract["activation_encodings"][scenario]["tensors"]
            for reordered, source in (("scaled_qk_nfc", "scaled_qk"), ("masked_qk_ncf", "masked_qk")):
                self.assertEqual((tensors[reordered]["scale"], tensors[reordered]["offset"]),
                                 (tensors[source]["scale"], tensors[source]["offset"]))
        self.assertEqual(contract["graphs"], module.GRAPHS)
        self.assertEqual({k: len(module.graph_tensors(k)) for k in module.GRAPHS}, {"stateful": 58, "l0": 50})
        self.assertEqual(contract["constant_summaries"]["rms1_gamma"], "0.02682")
        self.assertEqual(len(contract["constant_summaries"]), 5)


class CheckedInContractTest(unittest.TestCase):
    """Reads only this repository."""

    def setUp(self):
        self.contract = json.loads((ROOT / "contracts/fixed/qnn_aligned_numeric.json").read_text())

    def test_identity_and_statuses(self):
        self.assertEqual(self.contract["source"]["commit"], "52aae82b78f806693c5601d2700bf591087a5c32")
        self.assertEqual(set(self.contract["source"]["files"]), set(module.ALLOWLIST))
        self.assertEqual({k: v["status"] for k, v in self.contract["scenarios"].items()},
                         {"short_l0": "PARSED", "short_stateful": "PARSED", "long_stateful": "PARSED",
                          "long_l0_control": "PREFIX_ROW0_AND_CONTROL", "prefill": "ENCODING_UNRESOLVED"})
        self.assertEqual(self.contract["legacy_performance"],
                         {"profile": "legacy_burst_no_polling", "short_ms": 679.945,
                          "short_status": "NUMERIC_REJECTED", "long_ms": 923.138})

    def test_encodings_and_boundaries(self):
        maps = self.contract["activation_encodings"]
        self.assertEqual({k: (v["tensor_count"], len(v["tensors"])) for k, v in maps.items()},
                         {"short_stateful": (58, 58), "long_stateful": (58, 58),
                          "short_l0": (50, 50), "long_l0_control": (50, 50)})
        tensors = maps["short_stateful"]["tensors"]
        self.assertEqual(tensors["hidden_in"],
                         {"dtype": "UFIXED_POINT_16", "class": "own", "root": "hidden_in",
                          "scale": 0.0003062864998355508, "offset": -28956})
        self.assertEqual((tensors["av_t"]["class"], tensors["av_t"]["root"]), ("inherited", "av"))
        self.assertEqual(set(self.contract["boundaries"]), set(maps))
        for scenario, projections in self.contract["boundaries"].items():
            for projection in "qkv":
                steps = projections[projection]
                self.assertEqual([s["operation"] for s in steps], ["MatMul", "BiasAdd"])
                self.assertEqual(steps[1]["bias"], projection + "_bias")
                for step in steps:
                    self.assertEqual(step["encoding_ref"], scenario + "." + step["name"])
                    self.assertIn(step["name"], maps[scenario]["tensors"])

    def test_constants_and_missing_evidence(self):
        constants = self.contract["constants"]
        self.assertEqual(set(constants), set(module.CONSTANTS))
        self.assertEqual(len(constants), 18)
        for name, entry in constants.items():
            self.assertEqual(entry["code_status"], "QUALIFIED_BY_EVIDENCE", name)
            self.assertNotIn("offset", entry)
        ids = [item["id"] for item in self.contract["missing_evidence"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, ["boundaries.device", "rounding.activation", "t512.encodings", "t512.tensors"])
        self.assertFalse([i for i in ids if i.startswith(("weights.", "constants.", "final.", "prefix."))])
        self.assertEqual(self.contract["rounding"],
                         {"activation": "ROUNDING_UNRESOLVED", "weight": "QUALIFIED_BY_EVIDENCE"})
        manifest = (ROOT / "artifacts/manifest.sha256").read_text()
        for evidence in (self.contract["evidence"], self.contract["boundary_evidence"]):
            self.assertIn("{}  {}\n".format(evidence["sha256"], evidence["archive"]), manifest)
        for item in self.contract["missing_evidence"]:
            self.assertEqual(set(item), {"id", "kind", "status", "required_for", "reason"})


if __name__ == "__main__":
    unittest.main()
