"""Generate a causal softmax fixture from the hash-bound Q3 trial graph."""
import argparse
import json
from pathlib import Path
import struct
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools" / name) for name in ("common", "fixed")]
from run_device import digest, is_within
from run_qnn_prefill_candidate import Graph, ROWS, rope_rows, require, verified
from verify_bundle import manifest_entries


def prepare(trial, archive, hidden, output):
    output = output.resolve()
    require(is_within(output, ROOT / "build") and not output.exists(), "use a new directory under build/")
    manifest = manifest_entries(ROOT / "artifacts/manifest.sha256")
    key = "qnn-evidence/" + archive.name
    require(key in manifest, "the trial archive is not registered")
    archive_sha = verified(archive, manifest[key])
    with tarfile.open(archive) as evidence:
        lines = evidence.extractfile("identity/prefill-build.txt").read().decode().splitlines()
    graph_hashes = {}
    for name in ("graph_net.json", "graph.bin"):
        suffix = "  " + name
        matches = [line[:-len(suffix)] for line in lines if line.endswith(suffix)]
        require(len(matches) == 1, "trial identity must bind " + name)
        graph_hashes[name] = verified(trial / name, matches[0])
    hidden_sha = verified(hidden, manifest["hidden_short.f32"])
    graph = Graph(trial)
    cos, sin = rope_rows()
    causal = np.arange(ROWS)[None, :] <= np.arange(ROWS)[:, None]
    graph.run({"hidden_in": np.fromfile(hidden, "<f4").reshape(ROWS, 896),
               "cos": cos[:ROWS], "sin": sin[:ROWS], "mask": np.where(causal, 0.0, -100.0)[None]})
    scores = graph.values["masked_qk_ncf"]
    probabilities = graph.values["attention_probs"]
    require(scores.shape == probabilities.shape == (14, ROWS, ROWS), "unexpected T512 attention shape")
    require(graph.enc("attention_probs") == (1 / 65536, 0), "unexpected probability encoding")
    require(not np.any(probabilities[:, ~causal]), "masked future positions have nonzero probability")
    scale, offset = graph.enc("masked_qk_ncf")
    lut = np.floor(np.exp(-np.arange(65536, dtype=np.float64) * scale) * 32768).astype("<u2")
    end = np.nonzero(lut == 0)[0]
    if end.size:
        lut = lut[: int(end[0]) + 1]
    require(len(lut) <= 32768, "exponent table exceeds the halfword gather range")
    output.mkdir()
    fixture = output / "scores.bin"
    with fixture.open("xb") as file:
        file.write(struct.pack("<4sIII", b"Q3SM", len(lut), 14, ROWS))
        for value in (lut, scores, probabilities):
            file.write(value.astype("<u2", copy=False).tobytes())
    identity = {"graph": graph_hashes, "archive_sha256": archive_sha, "hidden_sha256": hidden_sha,
                "input_encoding": {"scale": scale, "offset": offset}, "entries": len(lut),
                "visible_scores": 14 * ROWS * (ROWS + 1) // 2, "fixture_sha256": digest(fixture),
                "generator_sha256": digest(Path(__file__)),
                "reference_sha256": digest(ROOT / "tools/fixed/run_qnn_prefill_candidate.py")}
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "archive", "hidden", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.trial, args.archive, args.hidden, args.output)
