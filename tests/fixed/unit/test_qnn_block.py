"""The C++ block reference matches an independent pure-Python evaluation and commits all or nothing."""
import array
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
import import_qnn_numeric_contract as contract
import run_qnn_reference as runner

DIMS = {"hidden": 8, "heads": 2, "kv_heads": 1, "head_dim": 4, "ffn": 12}
H, HEADS, D, FFN = 8, 2, 4, 12
EPS = 1e-6


def half_away(x):
    return math.copysign(math.floor(abs(x) + 0.5), x)


def code(x, e, qmax=65535):
    return int(min(qmax, max(0, half_away(x / e["scale"] - e["offset"]))))


def snap(values, e, qmax=65535):
    return [e["scale"] * (code(v, e, qmax) + e["offset"]) for v in values]


class Model:
    def __init__(self, seed=3):
        rng = random.Random(seed)
        # Coarse and distinct encodings, so a missing quantization step changes codes.
        self.enc = {}
        for i, name in enumerate(contract.graph_tensors("stateful")):
            self.enc[name] = {"scale": (1 + i % 5) / 1024.0, "offset": -32768}
        for name in ("past_k", "k_cat"):
            self.enc[name] = self.enc["k_out"]
        for name in ("past_v", "v_cat"):
            self.enc[name] = self.enc["v_out"]
        self.enc["attention_probs"] = {"scale": 1.0 / 65536, "offset": 0}
        self.kv8 = {"k": {"scale": 0.1, "offset": -128}, "v": {"scale": 0.07, "offset": -128}}
        for side in "kv":  # An odd combined offset and the 1:256 ratio of the real encodings.
            self.enc[side + "_expand"] = {"scale": self.enc[side + "_expand"]["scale"], "offset": -32767}
            self.kv8[side] = {"scale": 256 * self.enc[side + "_expand"]["scale"], "offset": -128}
        shapes = {"q": (H, H), "k": (D, H), "v": (D, H), "o": (H, H), "gate": (FFN, H), "up": (FFN, H),
                  "down": (H, FFN)}
        self.weights = {n: ([[rng.randint(-127, 127) for _ in range(w)] for _ in range(r)],
                            [array.array("f", [rng.uniform(0.001, 0.01)])[0] for _ in range(r)])
                        for n, (r, w) in shapes.items()}
        self.const = {"rms1_gamma": [rng.uniform(0.5, 2) for _ in range(H)],
                      "rms2_gamma": [rng.uniform(0.5, 2) for _ in range(H)],
                      "rms1_bias_reshape": [0.0] * H, "rms2_bias_reshape": [0.0] * H,
                      "q_bias": [rng.uniform(-1, 1) for _ in range(H)],
                      "k_bias": [rng.uniform(-1, 1) for _ in range(D)],
                      "v_bias": [rng.uniform(-1, 1) for _ in range(D)],
                      "rope_sign": [-1.0] * 2 + [1.0] * 2, "attention_scale": [0.5], "o_in_zero": [0.0] * H}
        for name in ("q_bias", "k_bias", "v_bias"):
            self.enc[name] = {"scale": 1.0 / 3000, "offset": -32768}
            self.const[name] = snap(self.const[name], self.enc[name])
        self.hidden = [array.array("f", [rng.uniform(-3, 3) for _ in range(H)]) for _ in range(4)]
        self.rope = [array.array("f", [rng.uniform(-1, 1) for _ in range(D)]) for _ in range(4)]

    def write(self, root, graph):
        files = {}
        for name, (rows, scales) in self.weights.items():
            data = array.array("b", [c for row in rows for c in row]).tobytes()
            (root / (name + ".w8pc")).write_bytes(data + array.array("f", scales).tobytes())
            files[name + "_weight"] = (name + ".w8pc", len(rows), len(rows[0]))
        used = {t: self.enc[t] for t in list(contract.graph_tensors(graph)) + ["q_bias", "k_bias", "v_bias"]}
        (root / "hidden.f32").write_bytes(b"".join(h.tobytes() for h in self.hidden))
        (root / "rope.f32").write_bytes(b"".join(r.tobytes() for r in self.rope))
        return runner.write_spec(root, graph, DIMS, contract.GRAPHS[graph], used, self.kv8, files, self.const)

    # Independent evaluation, written from the model structure rather than the node table.
    def linear(self, x, in_name, out_name, weight):
        e = self.enc[in_name]
        u = [code(v, e) for v in x]
        rows, scales = self.weights[weight]
        out, result = self.enc[out_name], []
        for row, s in zip(rows, scales):
            acc = (sum(w * c for w, c in zip(row, u)) // 256 + (sum(row) * e["offset"] + 127) // 256) * 256
            value = acc * (s * e["scale"] / out["scale"])
            rounded = math.floor(math.floor(value * 256 + 0.5) / 256 + 0.5)
            result.append(out["scale"] * (min(65535, max(0, rounded - out["offset"])) + out["offset"]))
        return result

    def narrow(self, values, side):
        a, b = self.enc[side + "_expand"], self.kv8[side]
        if abs(b["scale"] / a["scale"] - 256) >= 1e-4:
            return snap(snap(values, a), b, 255)
        c = a["offset"] - 256 * b["offset"]
        return [b["scale"] * (min(255, max(0, (code(v, a) + c + 128 + (c & 1)) // 256)) + b["offset"])
                for v in values]

    def dot(self, x, in_name, weights, side, out_name):
        a, w, out = self.enc[in_name], self.kv8[side], self.enc[out_name]
        u = [code(v, a) for v in x]
        s = [int(round(v / w["scale"])) for v in weights]  # code + offset
        acc = (sum(p * q for p, q in zip(u, s)) // 256 + (sum(s) * a["offset"] + 127) // 256) * 256
        value = acc * (w["scale"] * a["scale"] / out["scale"])
        rounded = math.floor(math.floor(value * 256 + 0.5) / 256 + 0.5)
        return out["scale"] * (min(65535, max(0, rounded - out["offset"])) + out["offset"])

    def softmax(self, scores, in_name):
        e, out = self.enc[in_name], self.enc["attention_probs"]
        u = [code(v, e) for v in scores]
        w = [math.floor(math.exp((c - max(u)) * e["scale"]) * 32768) for c in u]
        total = sum(w)
        return [out["scale"] * min(65535, math.floor(v / total / out["scale"])) for v in w]

    def add(self, x, in_a, y, in_b, out_name):
        a, b, out = self.enc[in_a], self.enc[in_b], self.enc[out_name]
        ma, mb = a["scale"] / out["scale"], b["scale"] / out["scale"]
        shift = 15 - math.frexp(max(ma, mb))[1]
        ia, ib = (int(math.floor(math.ldexp(m, shift) + 0.5)) for m in (ma, mb))
        result = []
        for u, v in zip(x, y):
            total = (code(u, a) + a["offset"]) * ia + (code(v, b) + b["offset"]) * ib
            value = math.floor(math.ldexp(total, -shift) + 0.5) - out["offset"]
            result.append(out["scale"] * (min(65535, max(0, value)) + out["offset"]))
        return result

    def rms(self, x, gamma, name):
        root = math.sqrt(sum(v * v for v in x) / len(x) + EPS)
        e = self.enc[name]  # RmsNorm truncates toward minus infinity under every policy.
        return [e["scale"] * (min(65535, max(0, math.floor(v / root * g / e["scale"] - e["offset"]))) + e["offset"])
                for v, g in zip(x, self.const[gamma])]

    def rope_apply(self, x, p, result, position):
        en = self.enc
        x = snap(snap(x, en[p + "_heads_reshape"]), en[p + "_heads"])
        cos = snap([self.rope[position][i % 2] for i in range(D)], en["cos"])
        sin = snap([self.rope[position][2 + i % 2] for i in range(D)], en["sin"])
        out = []
        for h in range(len(x) // D):
            head = x[h * D:(h + 1) * D]
            swap = snap(snap(head[2:], en[p + "_rope_hi"]) + snap(head[:2], en[p + "_rope_lo"]),
                        en[p + "_rope_swap"])
            signed = snap([s * g for s, g in zip(swap, self.const["rope_sign"])], en[p + "_rope_signed"])
            a = snap([v * c for v, c in zip(head, cos)], en[p + "_rope_cos"])
            b = snap([v * s for v, s in zip(signed, sin)], en[p + "_rope_sin"])
            out += self.add(a, p + "_rope_cos", b, p + "_rope_sin", result)
        return out

    def step(self, position, past_k, past_v, graph):
        en, stateful = self.enc, graph == "stateful"
        hidden = snap(self.hidden[position], en["hidden_in"])
        x = self.rms(hidden, "rms1_gamma", "rms1")
        projected = {}
        for p in "qkv":
            m = self.linear(x, "rms1", p + "_matmul_split", p)
            projected[p] = self.add(m, p + "_matmul_split", self.const[p + "_bias"], p + "_bias", p)
        q = self.rope_apply(projected["q"], "q", "q_rope", position)
        k = self.rope_apply(projected["k"], "k", "k_out", position)
        v_matmul = self.linear(x, "rms1", "v_matmul_split", "v")
        v = self.add(v_matmul, "v_matmul_split", self.const["v_bias"], "v_bias", "v_out")
        keys, values = [], []
        new_k = snap(k, en["k_new_t"])
        if stateful:
            keys = snap([c for row in past_k for c in row] + new_k, en["k_cat"])
            values = snap([c for row in past_v for c in row] + v, en["v_cat"])
        else:
            keys, values = new_k, v
        narrow_k = self.narrow(keys, "k")
        narrow_v = self.narrow(values, "v")
        length = len(narrow_k) // D
        attention = []
        for h in range(HEADS):
            scores = [self.dot(q[h * D:(h + 1) * D], "q_rope", narrow_k[j * D:(j + 1) * D], "k", "qk")
                      for j in range(length)]
            scores = snap([s * 0.5 for s in scores], en["scaled_qk"])
            if stateful:
                scores = snap(snap(snap(scores, en["scaled_qk_nfc"]), en["masked_qk"]), en["masked_qk_ncf"])
            probabilities = self.softmax(scores, "masked_qk_ncf" if stateful else "scaled_qk")
            attention += [self.dot(probabilities, "attention_probs", narrow_v[i:length * D:D], "v", "av")
                          for i in range(D)]
        attention = snap(snap(snap(attention, en["av_t"]), en["attn_out"]), en["o_in_2d"])
        o = self.linear(attention, "o_in_2d", "o", "o")
        residual = self.add(o, "o", hidden, "hidden_in", "residual1")
        m = self.rms(residual, "rms2_gamma", "rms2")
        gate = self.linear(m, "rms2", "gate", "gate")
        up = self.linear(m, "rms2", "up", "up")
        sigmoid = snap([1 / (1 + math.exp(-g)) for g in gate], en["gate_sigmoid"])
        silu = snap([g * s for g, s in zip(gate, sigmoid)], en["silu"])
        product = snap([a * b for a, b in zip(silu, up)], en["silu_product"])
        down = self.linear(product, "silu_product", "down", "down")
        output = self.add(down, "down", residual, "residual1", "hidden_out")
        return ([code(x, en["hidden_out"]) for x in output],
                snap(k, en["k_out"]), snap(v, en["v_out"]))


class BlockReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, str(cls.build))
        cls.binary = cls.build / "ref"
        runner.compile_reference(cls.binary)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = Model()

    def call(self, graph, first, steps, out, *extra, policy="fp64_combined_half_away"):
        spec = self.model.write(self.root, graph)
        return subprocess.run(
            [str(self.binary), "--policy", policy, "--spec", str(spec), "--hidden", str(self.root / "hidden.f32"),
             "--rope", str(self.root / "rope.f32"), "--first", str(first), "--steps", str(steps),
             "--out", str(self.root / out)] + list(extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def codes(self, out, name):
        return list(array.array("H", (self.root / out / name).read_bytes()))

    def test_l0_then_stateful_matches_the_independent_evaluation(self):
        self.assertEqual(self.call("l0", 0, 1, "a").returncode, 0)
        run = self.call("stateful", 1, 3, "b", "--kv-in", str(self.root / "a"))
        self.assertEqual(run.returncode, 0, run.stderr)
        past_k, past_v, outputs = [], [], []
        for position in range(4):
            output, k, v = self.model.step(position, past_k, past_v, "stateful" if position else "l0")
            outputs += output
            past_k.append(k)
            past_v.append(v)
        self.assertGreater(len(set(outputs)), 20)  # Not a saturated or constant block.
        self.assertEqual(self.codes("a", "hidden_out.u16") + self.codes("b", "hidden_out.u16"), outputs)
        self.assertEqual(self.codes("b", "k.u16"), [code(x, self.model.enc["k_out"]) for r in past_k for x in r])
        self.assertEqual(self.codes("b", "v.u16"), [code(x, self.model.enc["v_out"]) for r in past_v for x in r])

    def test_narrow_kv_conversion_changes_the_result(self):
        self.assertEqual(self.call("l0", 0, 1, "a").returncode, 0)
        self.model.kv8 = {"k": {"scale": 0.001, "offset": -128}, "v": {"scale": 0.001, "offset": -128}}
        self.assertEqual(self.call("l0", 0, 1, "b").returncode, 0)
        self.assertNotEqual(self.codes("a", "hidden_out.u16"), self.codes("b", "hidden_out.u16"))

    def test_prefix_produces_the_same_kv_as_full_steps(self):
        self.assertEqual(self.call("stateful", 0, 3, "full").returncode, 0)
        self.assertEqual(self.call("stateful", 0, 3, "prefix", "--prefix").returncode, 0)
        for name in ("k.u16", "v.u16"):
            self.assertEqual((self.root / "full" / name).read_bytes(), (self.root / "prefix" / name).read_bytes())
        self.assertFalse((self.root / "prefix/hidden_out.u16").exists())

    def test_failures_publish_nothing_and_leave_the_history(self):
        self.assertEqual(self.call("l0", 0, 1, "a").returncode, 0)
        before = {p.name: p.read_bytes() for p in (self.root / "a").iterdir()}
        kv = ("--kv-in", str(self.root / "a"))
        for tensor in ("q_matmul_split", "k_out", "attention_probs", "hidden_out"):
            with self.subTest(tensor=tensor):
                run = self.call("stateful", 1, 2, "bad", "--fail-at", tensor, *kv)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(b"injected", run.stderr)
        self.model.hidden[2][0] = float("nan")  # The second step of the call fails.
        run = self.call("stateful", 1, 2, "bad", *kv)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"non-finite", run.stderr)
        self.assertFalse(list(self.root.glob("bad*")))
        self.assertEqual({p.name: p.read_bytes() for p in (self.root / "a").iterdir()}, before)

    def test_forced_codes_are_compared_and_then_consumed(self):
        self.assertEqual(self.call("l0", 0, 1, "a", "--dump", "rms1", "--dump", "hidden_out").returncode, 0)
        rms1 = self.codes("a", "rms1.dump.u16")
        force = self.root / "force"
        force.mkdir()
        (force / "rms1.i32").write_bytes(array.array("i", rms1).tobytes())
        run = self.call("l0", 0, 1, "b", "--force", str(force))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((self.root / "b/compare.tsv").read_text().splitlines()[1], "rms1\t0\t8\t0\t-\t-\t-")
        self.assertEqual(self.codes("b", "hidden_out.u16"), self.codes("a", "hidden_out.u16"))
        changed = [c + (900 if i == 2 else 0) for i, c in enumerate(rms1)]
        (force / "rms1.i32").write_bytes(array.array("i", changed).tobytes())
        self.assertEqual(self.call("l0", 0, 1, "c", "--force", str(force)).returncode, 0)
        self.assertEqual((self.root / "c/compare.tsv").read_text().splitlines()[1],
                         "rms1\t1\t8\t900\t2\t{}\t{}".format(rms1[2], rms1[2] + 900))
        self.assertNotEqual(self.codes("c", "hidden_out.u16"), self.codes("a", "hidden_out.u16"))

    def test_policy_must_be_named(self):
        run = self.call("l0", 0, 1, "a", policy="default")
        self.assertIn(b"unknown rounding policy", run.stderr)


if __name__ == "__main__":
    unittest.main()
