#!/usr/bin/env python3
"""Pack QNN files that already exist in the sibling repository into a qnn-evidence archive.

Nothing is converted or run. Committed records come from `git show`; every other file must be anchored
in them, which tools/fixed/qnn_evidence.py checks before the archive is written."""
import sys as _sys
from pathlib import Path as _Path
_tools_dirs = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("common", "dynamic", "fixed")]
_sys.path[:0] = [_d for _d in _tools_dirs if _d not in _sys.path]
import argparse
import array
import gzip
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import qnn_evidence
from evidence import normalized
from import_qnn_numeric_contract import CONSTANTS
from run_device import digest

DTYPES = {0x308: "SFIXED_POINT_8", 0x408: "UFIXED_POINT_8", 0x416: "UFIXED_POINT_16",
          0x332: "SFIXED_POINT_32", 0x32: "INDEX"}
BUILD = "build/qnn-phase0/"
OUTPUTS = ("hidden_out", "k_out", "v_out", "cos", "sin")

PLAN = {
    "commit": qnn_evidence.SOURCE_COMMIT,
    "roots": {"freeze": qnn_evidence.FORMAL + "freeze.txt",
              "P1": qnn_evidence.FORMAL + "P1-sequence/rep-outputs.sha256",
              "P2": qnn_evidence.FORMAL + "P2-sequence/rep-outputs.sha256"},
    "graphs": ("c512_stateful", "c512_l0", "c4096_stateful", "c4096_l0"),
    "constants": tuple(CONSTANTS),
    "constants_graph": "c512_stateful",
    "device": {"product": "kalama",
               "fingerprint": "qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys"},
    # unit -> (scene, graph, rows)
    "units": {"P1": ("short", "c512_stateful", 512), "P2": ("long", "c4096_stateful", 128)},
    "shapes": {"hidden_out": [896], "k_out": [2, 64], "v_out": [2, 64], "cos": [64], "sin": [64]},
    "freeze_dir": BUILD + "p03c-host/formal-freeze-8d61092/",
    "output_dir": BUILD + "p03c-host/formal-d2/{}/sequence/process1/out/",
    "graph_dir": BUILD + "p03c/graphs/",
    "prefix_graph": "c4096_stateful",
    "prefix": {"past_k": ("initial_P2.k.u16", [2, 64, 4096], "[kv][head_dim][capacity]"),
               "past_v": ("initial_P2.v.u16", [2, 4096, 64], "[kv][capacity][head_dim]")},
    "inputs": {"hidden_short.f32": "hidden_P1.f32", "hidden_long.f32": "hidden_P2.f32"},
}


def git_bytes(repo, commit, path):
    shown = subprocess.run(["git", "-C", str(repo), "show", "{}:{}".format(commit, path)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if shown.returncode:
        raise ValueError("cannot read {} at {}".format(path, commit))
    return shown.stdout


def listed_hash(record, name):
    for line in record.splitlines():
        fields = line.split()
        if fields and fields[-1] == name:
            for field in fields[:-1]:
                if len(field) == 64:
                    return field
    raise ValueError("{} is not recorded".format(name))


def stage(repo, root, plan, roots):
    """Copy the payloads under root and write metadata.json and files.sha256."""
    chain, tensors = [], []

    def put(payload, data=None, source=None, **anchor):
        path = root / payload
        path.parent.mkdir(parents=True, exist_ok=True)
        if source is None:
            path.write_bytes(data)
        else:
            shutil.copyfile(str(repo / source), str(path))
        chain.append(dict(anchor, payload=payload))
        return path

    records = {}
    for key, path in plan["roots"].items():
        data = git_bytes(repo, plan["commit"], path)
        records[key] = put("committed/{}.txt".format(key), data, root=path)

    listing = plan["graph_dir"] + "identity.txt"
    put("graphs/identity.txt", source=listing, listed_in="committed/freeze.txt", name=listing)
    graphs, nets = [], {}
    for graph in plan["graphs"]:
        for name in ("graph.bin", "graph_net.json"):
            put("graphs/{}/{}".format(graph, name), source=plan["graph_dir"] + graph + "/" + name,
                listed_in="graphs/identity.txt", name=graph + "/" + name)
        binary = "graphs/{}/graph.bin".format(graph)
        graphs.append({"id": graph, "file": binary, "net": "graphs/{}/graph_net.json".format(graph),
                       "sha256": digest(root / binary)})
        nets[graph] = qnn_evidence.graph_tensors(root / "graphs" / graph / "graph_net.json")

    def tensor(scenario, name, payload, shape, graph, layout=None, source=None):
        info = nets[graph][source or name]
        dtype = DTYPES[info["data_type"]]
        encoding = None
        if dtype != "INDEX":
            quant = info["quant_params"]
            if "axis_scale_offset" in quant:
                rows = quant["axis_scale_offset"]["scale_offsets"]
                if any(r["offset"] for r in rows) or quant["axis_scale_offset"]["axis"] != 0:
                    raise ValueError("{}: unexpected per-row encoding".format(name))
                scales = "constants/{}.scales.f32".format(name)
                put(scales, array.array("f", [r["scale"] for r in rows]).tobytes(),
                    scales_of="graphs/{}/graph_net.json".format(graph), name=name)
                encoding = {"scale_file": scales}
            else:
                encoding = {"scale": quant["scale_offset"]["scale"], "offset": quant["scale_offset"]["offset"]}
        tensors.append({"scenario": scenario, "name": name, "file": payload, "shape": shape, "dtype": dtype,
                        "encoding": encoding, "graph": graph, "layout": layout})

    graph = plan["constants_graph"]
    with tarfile.open(str(root / "graphs" / graph / "graph.bin")) as tar:
        for name in plan["constants"]:
            payload = "constants/{}.raw".format(name)
            put(payload, tar.extractfile(name + ".raw").read(),
                member_of="graphs/{}/graph.bin".format(graph), name=name + ".raw")
            tensor("constants", name, payload, nets[graph][name]["dims"], graph)

    for unit, (scene, graph, rows) in plan["units"].items():
        for name in OUTPUTS:
            file = "rep0.{}.u16".format(name)
            payload = "outputs/{}/{}".format(unit, file)
            put(payload, source=plan["output_dir"].format(unit) + file,
                listed_in="committed/{}.txt".format(unit), name=file)
            tensor(scene, name, payload, [rows] + plan["shapes"][name], graph)

    for name, (file, shape, layout) in plan["prefix"].items():
        payload = "inputs/" + file
        put(payload, source=plan["freeze_dir"] + file, listed_in="committed/freeze.txt", name=file)
        tensor("long_prefix", name, payload, shape, plan["prefix_graph"], layout)

    freeze = records["freeze"].read_text(encoding="utf-8")
    metadata = {"version": 2, "source_commit": qnn_evidence.SOURCE_COMMIT, "graphs": graphs,
                "device": plan["device"], "chain": chain, "tensors": tensors,
                "inputs": {ours: listed_hash(freeze, theirs) for ours, theirs in plan["inputs"].items()}}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=1, sort_keys=True) + "\n")
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    (root / "files.sha256").write_text("".join("{}  {}\n".format(digest(root / n), n) for n in names))


BOUNDARY_PLAN = {
    "commit": qnn_evidence.CAPTURE_COMMIT,
    "root": qnn_evidence.CAPTURE + "identity.txt",
    "capture_dir": BUILD + "p03c-boundaries/",
    "graph_dir": PLAN["graph_dir"],
    "device": PLAN["device"],
    # Hashes of the manifest inputs the reconstructed hidden_in came from.
    "inputs": {"hidden_short.f32": "500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c",
               "hidden_long.f32": "cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688"},
}


def stage_boundaries(repo, root, plan, roots):
    """The emulator tensors of the positions that reproduced the device outputs byte for byte."""
    chain, tensors = [], []

    def put(payload, data=None, source=None, **anchor):
        path = root / payload
        path.parent.mkdir(parents=True, exist_ok=True)
        if source is None:
            path.write_bytes(data)
        else:
            shutil.copyfile(str(repo / source), str(path))
        chain.append(dict(anchor, payload=payload))
        return path

    identity = put("committed/capture.txt", git_bytes(repo, plan["commit"], plan["root"]), root=plan["root"])
    names = [line.split()[-1] for line in identity.read_text(encoding="utf-8").splitlines()]
    put("graphs/identity.txt", source=plan["graph_dir"] + "identity.txt",
        listed_in="committed/capture.txt", name="graphs/identity.txt")
    put("positions.tsv", source=plan["capture_dir"] + "positions.tsv",
        listed_in="committed/capture.txt", name="positions.tsv")
    positions = {}
    for line in (root / "positions.tsv").read_text().splitlines()[1:]:
        unit, position, graph, status = line.split("\t")
        if status == "REPRODUCED":
            positions["{}_L{}".format(unit, position)] = graph
    graphs, nets = [], {}
    for graph in sorted(set(positions.values())):
        for name in ("graph.bin", "graph_net.json"):
            put("graphs/{}/{}".format(graph, name), source=plan["graph_dir"] + graph + "/" + name,
                listed_in="graphs/identity.txt", name=graph + "/" + name)
        binary = "graphs/{}/graph.bin".format(graph)
        graphs.append({"id": graph, "file": binary, "net": "graphs/{}/graph_net.json".format(graph),
                       "sha256": digest(root / binary)})
        nets[graph] = qnn_evidence.graph_tensors(root / "graphs" / graph / "graph_net.json")
    for name in names:
        parts = name.split("/")
        if len(parts) != 3 or parts[0] != "tensors":
            continue
        _, scenario, file = parts
        put(name, source=plan["capture_dir"] + name, listed_in="committed/capture.txt", name=name)
        graph, tensor = positions[scenario], file[:-len(".raw")]
        info = nets[graph][tensor]
        quant = info["quant_params"]["scale_offset"]
        tensors.append({"scenario": scenario, "name": tensor, "file": name, "shape": info["dims"],
                        "dtype": DTYPES[info["data_type"]], "graph": graph, "layout": None,
                        "encoding": {"scale": quant["scale"], "offset": quant["offset"]}})
    metadata = {"version": 2, "source_commit": qnn_evidence.CAPTURE_COMMIT, "graphs": graphs,
                "device": plan["device"], "inputs": plan["inputs"], "chain": chain, "tensors": tensors,
                "producer": "x86_htp_emulator"}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=1, sort_keys=True) + "\n")
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    (root / "files.sha256").write_text("".join("{}  {}\n".format(digest(root / n), n) for n in names))


def pack(repo, archive, plan=PLAN, roots=None, stage=stage):
    """Write a reproducible archive; return its manifest line. Leaves nothing behind on failure."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage(Path(repo), root, plan, roots)
        qnn_evidence.load(root, roots)
        raw = archive.open("xb")  # Outside the try: an existing archive is never removed.
        try:
            with raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
                with tarfile.open(fileobj=packed, mode="w", format=tarfile.GNU_FORMAT) as tar:
                    for path in sorted(root.rglob("*")):
                        if path.is_file():
                            tar.add(str(path), arcname=path.relative_to(root).as_posix(), filter=normalized)
        except BaseException:
            archive.unlink()
            raise
    return "{}  qnn-evidence/{}".format(digest(archive), archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sibling_repo", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--boundaries", action="store_true", help="pack the x86 boundary capture")
    args = parser.parse_args()
    try:
        if args.boundaries:
            print(pack(args.sibling_repo, args.archive, BOUNDARY_PLAN, None, stage_boundaries))
        else:
            print(pack(args.sibling_repo, args.archive))
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, "{}\n".format(error))


if __name__ == "__main__":
    main()
