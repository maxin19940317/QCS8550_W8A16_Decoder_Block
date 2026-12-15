#!/usr/bin/env python3
"""Offline T512 and follow-up reference. Uses trial graph metadata and constants, never QNN execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

import numpy as np

from check_qnn_short_candidate import ROOT
from run_device import digest, is_within
from verify_bundle import manifest_entries

ROWS, HIDDEN, HEADS, DIM, CAPACITY = 512, 896, 2, 64, 4096
U16, U8, I8, I32, INDEX = 0x416, 0x408, 0x308, 0x332, 0x32
DTYPE = {U16: "<u2", U8: "u1", I8: "i1", I32: "<i4", INDEX: "<i4"}
OUTPUTS = ("hidden_out", "k_out", "v_out")
DUMP_TENSORS = ("rms1", "q", "k", "v", "q_rope", "k_out", "qk",
                "attention_probs", "av", "o", "residual1", "rms2",
                "gate", "up", "silu_product", "down", "hidden_out")
DUMP_SCOPE = "fixed_t512_cpu_exact_code_gate_v1"
CALIBRATION_SHA = "0cf399a7f92be490b168047c99c3e0ef4af4c9c112e16307d3358d1ea1288fd7"
DECODE_IDENTITY_SHA = "2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified(path, expected):
    actual = digest(path)
    require(actual == expected, "SHA-256 differs: " + str(path))
    return actual


def graph_files(directory, identity, expected_sha, prefix=""):
    verified(identity, expected_sha)
    lines = identity.read_text().splitlines()
    for name in ("graph_net.json", "graph.bin"):
        suffix = "  " + prefix + name
        matches = [line[:-len(suffix)] for line in lines if line.endswith(suffix)]
        require(len(matches) == 1, "identity must bind exactly one " + prefix + name)
        verified(directory / name, matches[0])


def encode_real(values, output, mode="nearest"):
    scale, offset = output
    unrounded = values / scale - offset
    return np.floor(unrounded if mode == "floor" else unrounded + 0.5)


def mix_add(a, ea, b, eb, out):
    ma, mb = ea[0] / out[0], eb[0] / out[0]
    exponent = math.frexp(max(ma, mb))[1]
    ia, ib = (math.floor(math.ldexp(m, 15 - exponent) + 0.5) for m in (ma, mb))
    total = (a.astype(np.int64) + ea[1]) * ia + (b.astype(np.int64) + eb[1]) * ib
    return np.floor(np.ldexp(total.astype(np.float64), exponent - 15) + 0.5) - out[1]


def htp_product(a, ea, weight, w_scale, out):
    # Float64 BLAS represents the integer products and partial sums exactly for these bounds.
    require(a.shape[-1] * 65535 * 255 < 2**53 and np.max(np.abs(weight)) <= 255, "dot exceeds exact integer range")
    total = a.astype(np.float64) @ weight
    correction = np.expand_dims(weight.sum(axis=-2) * ea[1], axis=-2)
    acc = (np.floor(total / 256) + np.floor((correction + 127) / 256)) * 256
    value = acc * (w_scale * ea[0] / out[0])
    return np.floor(np.floor(value * 256 + 0.5) / 256 + 0.5) - out[1]


class DumpSink:
    def __init__(self, root, source):
        self.root = Path(root)
        require(self.root.parent.is_dir() and not self.root.exists(), "dump directory must be new")
        self.root.mkdir()
        self.source = source
        self.tensors = {}

    def put(self, phase, name, codes, encoding):
        canonical = phase + "." + name
        require(canonical not in self.tensors, "duplicate dump tensor: " + canonical)
        stored = codes.astype("<u2", copy=False)
        if canonical == "prefill.qk":
            require(stored.ndim == 3 and stored.shape[-2:] == (ROWS, ROWS), "unexpected qk dump shape")
            stored = stored.copy()
            upper = np.triu_indices(ROWS, 1)
            stored[..., upper[0], upper[1]] = 0
        elif phase == "next" and name in ("qk", "attention_probs"):
            require(stored.shape == (14, 1, CAPACITY + 1), "unexpected next attention dump shape")
            stored = np.concatenate((stored[..., :ROWS], stored[..., -1:]), axis=-1)
        data = stored.tobytes(order="C")
        path = self.root / (canonical + ".u16")
        path.write_bytes(data)
        self.tensors[canonical] = {
            "file": canonical + ".u16",
            "shape": list(stored.shape),
            "encoding": {"scale": encoding[0], "offset": encoding[1]},
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def finish(self, finals):
        for canonical, item in finals.items():
            codes, encoding = item
            self.put(*canonical.split(".", 1), codes, encoding)
        marker = self.root / "identity.json"
        marker.write_text(json.dumps({"scope": DUMP_SCOPE,
                                      "lengths": {"prefill": ROWS, "next": ROWS + 1},
                                      "source": self.source,
                                      "tensors": self.tensors},
                                     indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Graph:
    def __init__(self, directory, dump_sink=None, dump_phase="prefill"):
        self.spec = json.loads((directory / "graph_net.json").read_text())["graph"]
        self.tensors = self.spec["tensors"]
        self.values, self.saturation = {}, {}
        with tarfile.open(directory / "graph.bin") as constants:
            for name, t in self.tensors.items():
                if t["type"] == 4:
                    raw = constants.extractfile(name + ".raw")
                    require(raw is not None, "missing graph constant: " + name)
                    with raw:
                        self.values[name] = np.frombuffer(raw.read(), DTYPE[t["data_type"]]).reshape(t["dims"])
        self.direct_value = None
        self.dump_sink = dump_sink
        self.dump_phase = dump_phase

    def enc(self, name):
        t = self.tensors[name]["quant_params"]["scale_offset"]
        require(math.isfinite(t["scale"]) and t["scale"] > 0, "invalid tensor scale: " + name)
        return t["scale"], t["offset"]

    def real(self, name):
        scale, offset = self.enc(name)
        return (self.values[name].astype(np.float64) + offset) * scale

    def put(self, name, codes):
        t = self.tensors[name]
        require(t["data_type"] in (U16, U8) and list(codes.shape) == t["dims"] and np.isfinite(codes).all(),
                "bad result: " + name)
        high = np.iinfo(DTYPE[t["data_type"]]).max
        self.saturation[name] = {"low": int(np.count_nonzero(codes < 0)), "high": int(np.count_nonzero(codes > high))}
        self.values[name] = np.clip(codes, 0, high).astype(DTYPE[t["data_type"]])
        if self.dump_sink is not None and name in DUMP_TENSORS:
            self.dump_sink.put(self.dump_phase, name, self.values[name], self.enc(name))

    def host_input(self, name, values):
        scale, offset = self.enc(name)
        low = np.float32(offset * scale)
        high = (65535 + offset) * scale
        # Keep the QNN host-input mapping independent of NumPy scalar-promotion changes.
        span = np.float32(high) - low
        self.put(name, np.floor(65535 * (values.astype(np.float64) - low) / span + 0.5))

    def node(self, n):
        op = n["type"]
        inputs = n["input_names"]
        require(len(n["output_names"]) == 1, "unsupported graph node output arity")
        out = n["output_names"][0]
        a = inputs[0]
        x, eo = self.values[a], self.enc(out)

        def scalar(key):
            return next(iter(n["scalar_params"][key].values()))

        def tensor(key):
            return next(iter(n["tensor_params"][key].values()))["data"]

        if op == "RmsNorm":
            v = self.real(a)
            result = encode_real(v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + scalar("epsilon")) *
                                 self.real(inputs[1]) + self.real(inputs[2]), eo, "floor")
        elif op == "FullyConnected":
            require(len(inputs) == 2, "fused FC bias is outside the reference")
            b = inputs[1]
            e = self.tensors[b]["quant_params"]["axis_scale_offset"]
            rows = e["scale_offsets"]
            require(e["axis"] == 0 and all(r["offset"] == 0 for r in rows), "unsupported FC weight encoding")
            scale = np.array([r["scale"] for r in rows])
            result = htp_product(x, self.enc(a), self.values[b].astype(np.float64).T, scale, eo)
        elif op == "MatMul":
            require(not any(scalar("transpose_in%d" % i) for i in (0, 1)), "unexpected transposed MatMul")
            b = inputs[1]
            eb = self.enc(b)
            result = htp_product(x, self.enc(a), self.values[b].astype(np.float64) + eb[1], eb[0], eo)
        elif op == "Eltwise_Binary":
            b = inputs[1]
            mode = scalar("operation")
            if mode == 0 and out != "o_in_2d":
                result = mix_add(x, self.enc(a), self.values[b], self.enc(b), eo)
                if out == "v":
                    # Decode adjudication: v_out uses the BiasAdd inputs before v is narrowed.
                    self.direct_value = mix_add(x, self.enc(a), self.values[b], self.enc(b), self.enc("v_out"))
            else:
                require(mode in (0, 13), "unsupported binary operation")
                p, q = self.real(a), self.real(b)
                result = encode_real(p + q if mode == 0 else p * q, eo)
        elif op == "Softmax":
            require(scalar("axis") == x.ndim - 1 and scalar("beta") == 1.0, "unexpected Softmax configuration")
            centered = x.astype(np.int32) - x.max(axis=-1, keepdims=True)
            exponent = np.floor(np.exp(centered * self.enc(a)[0]) * 32768)
            result = np.floor(exponent / exponent.sum(axis=-1, keepdims=True) / eo[0]) - eo[1]
        elif op == "ElementWiseNeuron":
            require(scalar("operation") == 6, "unsupported activation function")
            result = encode_real(1 / (1 + np.exp(-self.real(a))), eo)
        elif op == "Convert":
            ea = self.enc(a)
            require(abs(eo[0] / ea[0] - 256) < 1e-4, "not a C4096 KV narrowing conversion")
            offset = ea[1] - 256 * eo[1]
            result = (x.astype(np.int32) + offset + 128 + (offset & 1)) // 256
        else:
            if op == "Transpose":
                real = self.real(a).transpose(tensor("perm"))
            elif op == "Reshape":
                real = self.real(a).reshape(self.tensors[out]["dims"])
            elif op == "StridedSlice":
                require(not any(scalar(k) for k in ("begin_mask", "end_mask", "new_axes_mask", "shrink_axes")),
                        "unsupported StridedSlice masks")
                real = self.real(a)[tuple(slice(*r) for r in tensor("ranges"))]
            elif op == "Concat":
                real = np.concatenate([self.real(item) for item in inputs], axis=scalar("axis"))
            elif op == "Gather":
                real = np.take(self.real(a), self.values[inputs[1]], axis=scalar("axis"))
            else:
                raise ValueError("unsupported node: " + op)
            if out == "v_out":
                require(self.direct_value is not None, "v_out without v BiasAdd")
                result = self.direct_value.reshape(self.tensors[out]["dims"])
            else:
                result = encode_real(real, eo)
        self.put(out, result)

    def run(self, supplied, already_encoded=()):
        require(set(supplied) == {n for n, t in self.tensors.items() if t["type"] == 0}, "graph input set differs")
        for name, value in supplied.items():
            if name in already_encoded:
                self.put(name, value)
            else:
                self.host_input(name, value)
        for node in self.spec["nodes"].values():
            self.node(node)
        return {name: self.values[name] for name in OUTPUTS}


def rope_rows():
    angles = (np.arange(ROWS + 1)[:, None] * 1e6**(-np.arange(DIM // 2)[None, :] / (DIM // 2))) % (2 * np.pi)
    angles = np.concatenate((angles, angles), axis=1).astype(np.float32)
    return np.cos(angles), np.sin(angles)


def reference(prefill, decode, hidden, following):
    cos, sin = rope_rows()
    mask = np.where(np.arange(ROWS)[None, :] > np.arange(ROWS)[:, None], -100.0, 0.0)
    outputs = prefill.run({"hidden_in": hidden, "cos": cos[:ROWS], "sin": sin[:ROWS], "mask": mask[None]})
    past = {}
    for side, axes, slot in (("k", (1, 2, 0), np.s_[:, :, :ROWS]), ("v", (1, 0, 2), np.s_[:, :ROWS, :])):
        name, out = "past_" + side, side + "_out"
        require(prefill.enc(out) == decode.enc(name), "prefill and follow-up KV encodings differ: " + side)
        cache = np.full(decode.tensors[name]["dims"], -decode.enc(name)[1], dtype="<u2")
        cache[slot] = outputs[out].transpose(axes)
        past[name] = cache
    pos = np.arange(CAPACITY + 1)
    next_mask = np.where((pos < ROWS) | (pos == CAPACITY), 0.0, -100.0)
    next_outputs = decode.run({**past, "hidden_in": following, "cos": cos[ROWS], "sin": sin[ROWS],
                               "mask": next_mask.reshape(decode.tensors["mask"]["dims"])}, past.keys())
    return outputs, next_outputs


def run(args):
    root = args.output.resolve()
    require(is_within(root, ROOT / "build") and root.parent.is_dir() and not root.exists(), "output must be new and inside build/")
    require(root != ROOT / "build", "output cannot be the build root")
    graph_files(args.trial, args.trial / "identity.txt", args.trial_identity_sha256)
    graph_files(args.decode / "c4096_stateful", args.decode / "identity.txt", DECODE_IDENTITY_SHA, "c4096_stateful/")
    if args.calibration:
        input_identity = {"q6": verified(args.calibration, CALIBRATION_SHA)}
        arr = np.fromfile(args.calibration, "<f4").reshape(4096, HIDDEN)
        hidden, following = arr[:ROWS], arr[ROWS:ROWS + 1]
    else:
        manifest = manifest_entries(ROOT / "artifacts/manifest.sha256")
        input_identity = {name: verified(args.inputs / name, manifest[name]) for name in ("hidden_short.f32", "hidden_next.f32")}
        hidden = np.fromfile(args.inputs / "hidden_short.f32", "<f4").reshape(ROWS, HIDDEN)
        following = np.fromfile(args.inputs / "hidden_next.f32", "<f4").reshape(1, HIDDEN)
    dump_root = args.dump_dir.resolve() if args.dump_dir else None
    if dump_root is not None:
        require(is_within(dump_root, ROOT / "build") and dump_root.parent.is_dir() and not dump_root.exists(),
                "dump-dir must be new and inside build/")
        require(dump_root != ROOT / "build" and dump_root != root, "dump-dir must be separate from output")
    source_identity = {
        "manifest_sha256": digest(ROOT / "artifacts/manifest.sha256"),
        "trial_identity_sha256": args.trial_identity_sha256,
        "decode_identity_sha256": DECODE_IDENTITY_SHA,
        "reference_source_sha256": digest(Path(__file__)),
        "inputs": input_identity,
    }
    sink = DumpSink(dump_root, source_identity) if dump_root is not None else None
    prefill = Graph(args.trial, sink, "prefill")
    decode = Graph(args.decode / "c4096_stateful", sink, "next")
    prefill_out, next_out = reference(prefill, decode, hidden, following)
    outputs = {phase + "." + name + ".u16": data for phase, result in (("prefill", prefill_out), ("next", next_out))
               for name, data in result.items()}
    root.mkdir()
    created = []
    try:
        for name, data in outputs.items():
            path = root / name
            created.append(path)
            data.astype("<u2", copy=False).tofile(path)
        identity = {"scope": "offline_prefill_candidate", "status": "DRAFT", "arithmetic": "fp64_decode_rules_on_t512_trial",
                    "trial_identity_sha256": args.trial_identity_sha256, "decode_identity_sha256": DECODE_IDENTITY_SHA,
                    "reference_source_sha256": digest(Path(__file__)), "inputs": input_identity,
                    "outputs": {name: digest(root / name) for name in outputs},
                    "saturation": {"prefill": prefill.saturation, "next": decode.saturation}}
        marker = root / "identity.json"
        created.append(marker)
        marker.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
        if sink is not None:
            sink.finish({
                "final.prefill.hidden_out": (prefill_out["hidden_out"], prefill.enc("hidden_out")),
                "final.prefill.k": (prefill_out["k_out"], prefill.enc("k_out")),
                "final.prefill.v": (prefill_out["v_out"], prefill.enc("v_out")),
                "final.next.hidden_out": (next_out["hidden_out"], decode.enc("hidden_out")),
                "final.next.k": (next_out["k_out"], decode.enc("k_out")),
                "final.next.v": (next_out["v_out"], decode.enc("v_out")),
            })
    except (OSError, ValueError):
        for path in reversed(created):
            path.unlink(missing_ok=True)
        if root.exists():
            root.rmdir()
        if dump_root is not None and dump_root.exists():
            for path in dump_root.iterdir():
                path.unlink()
            dump_root.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "decode", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trial-identity-sha256", required=True)
    parser.add_argument("--dump-dir", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", type=Path)
    inputs.add_argument("--calibration", type=Path)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("Q3 prefill reference: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
