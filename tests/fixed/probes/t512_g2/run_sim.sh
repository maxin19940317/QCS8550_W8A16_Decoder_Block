#!/usr/bin/env bash
# Build the manifest-bound cropped G2 microprobe fixture and verify it in the v73 simulator.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
out=$(realpath -m "${1:?new output directory}")
case "$out" in "$root"/build/*) ;; *) echo "output must be under build/" >&2; exit 2 ;; esac
mkdir "$out"
fixture=$out/fixture
mkdir "$fixture"
trial=${FIXED_T512_TRIAL:-"$root/../QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial"}
weights=${FIXED_T512_WEIGHTS:-"$root/build/fixed-inputs/fixed_weights.bin"}

OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 - "$trial" "$weights" "$fixture" <<'PY'
from hashlib import sha256
import json, struct, sys
from pathlib import Path
import numpy as np
from run_qnn_prefill_candidate import Graph, rope_rows
from verify_bundle import manifest_entries

root = Path.cwd(); trial, weights, out = map(Path, sys.argv[1:])
scope = "cropped 128x32, one 64-row tile G2 microprobe"
m = manifest_entries(root / "artifacts/manifest.sha256")
def digest(p): return sha256(p.read_bytes()).hexdigest()
def require(v, s):
    if not v: raise ValueError(s)
require(digest(trial / "identity.txt") == m["source/q3-t512-reset-range-trial-identity.txt"], "trial identity mismatch")
bound = {n: h for h, n in (line.split(maxsplit=1) for line in (trial / "identity.txt").read_text().splitlines())}
for name in ("graph_net.json", "graph.bin"): require(digest(trial / name) == bound[name], name + " identity mismatch")
hidden = root / "build/device-inputs/hidden_short.f32"
require(digest(hidden) == m["hidden_short.f32"], "hidden identity mismatch")
manifest_weight = m.get("fixed/fixed_weights.bin")
require(manifest_weight is not None and digest(weights) == manifest_weight, "fixed weight identity mismatch")
g = Graph(trial)
h = np.fromfile(hidden, "<f4").reshape(512, 896)
cos, sin = rope_rows(); mask = np.where(np.arange(512)[None, :] > np.arange(512)[:, None], -100.0, 0.0)
g.run({"hidden_in": h, "cos": cos[:512], "sin": sin[:512], "mask": mask[None]})
full_ops = (("q", "rms1", "q_matmul_split", 896, 896), ("k", "rms1", "k_matmul_split", 896, 128),
            ("v", "rms1", "v_matmul_split", 896, 128), ("o", "o_in_2d", "o", 896, 896),
            ("gate", "rms2", "gate", 896, 4864), ("up", "rms2", "up", 896, 4864),
            ("down", "silu_product", "down", 4864, 896))
products = {}
def write(name, data):
    p = out / name; np.asarray(data).tofile(p); products[name] = digest(p)
records = []
weight_image = weights.read_bytes(); offset = 0; cropped_weight = []
for name, input_name, output_name, full_width, full_outputs in full_ops:
    count = full_width * full_outputs
    w = np.frombuffer(weight_image, dtype="i1", count=count, offset=offset).reshape(full_outputs, full_width)
    scale = np.frombuffer(weight_image, dtype="<f4", count=full_outputs, offset=offset + count)
    offset += count + full_outputs * 4
    width, outputs = 128, 32
    wc = np.ascontiguousarray(w[:outputs, :width]); sc = np.ascontiguousarray(scale[:outputs])
    cropped_weight += [wc.tobytes(), sc.tobytes()]
    x = np.asarray(g.values[input_name][:64, :width], dtype="<u2")
    ie, oe = g.enc(input_name), g.enc(output_name)
    sums = x.astype(np.int64) @ wc.astype(np.int64).T
    row_sum = wc.astype(np.int64).sum(axis=1)
    correction = row_sum * ie[1]
    acc = ((sums >> 8) + ((correction + 127) >> 8)) * 256
    multiplier = sc.astype(np.float64) * ie[0] / oe[0]
    y = np.clip(np.floor(np.floor(acc.astype(np.float64) * multiplier * 256.0 + .5) / 256.0 + .5) - oe[1],
                0, 65535).astype("<u2")
    write(name + ".input.u16", x)
    write(name + ".expected.i64", sums.astype("<i8"))
    write(name + ".expected.u16", y)
    records.append(struct.pack("<IIdiIdiI", width, outputs, ie[0], ie[1], 0, oe[0], oe[1], 0))
(out / "fixed_weights.bin").write_bytes(b"".join(cropped_weight)); products["fixed_weights.bin"] = digest(out / "fixed_weights.bin")
write("swiglu_gate.u16", np.asarray(g.values["gate"], dtype="<u2").reshape(-1)[:4096])
write("swiglu_up.u16", np.asarray(g.values["up"], dtype="<u2").reshape(-1)[:4096])
write("swiglu_product.u16", np.asarray(g.values["silu_product"], dtype="<u2").reshape(-1)[:4096])
table = np.empty(65536, dtype="<u2")
gate_e, sigmoid_e, silu_e = g.enc("gate"), g.enc("gate_sigmoid"), g.enc("silu")
def code(real, e): return np.uint16(np.clip(np.floor(real / e[0] - e[1] + .5), 0, 65535))
for c in range(65536):
    real = gate_e[0] * (c + gate_e[1]); sigmoid = code(1.0 / (1.0 + np.exp(-real)), sigmoid_e)
    table[c] = code(real * (sigmoid_e[0] * (int(sigmoid) + sigmoid_e[1])), silu_e)
write("silu_table.u16", table)
up_e, product_e = g.enc("up"), g.enc("silu_product")
meta = struct.pack("<4sIIIII", b"G2FX", 1, 7, 64, 0, 0) + b"".join(records) + struct.pack(
    "<diIdiIdiI", silu_e[0], silu_e[1], 0, up_e[0], up_e[1], 0, product_e[0], product_e[1], 0)
(out / "meta.bin").write_bytes(meta); products["meta.bin"] = digest(out / "meta.bin")
(out / "identity.json").write_text(json.dumps({"scope": scope, "trial_identity": digest(trial / "identity.txt"),
    "graph": {n: digest(trial / n) for n in ("graph_net.json", "graph.bin")},
    "hidden_short.f32": digest(hidden), "fixed_weights.bin": digest(weights), "products": products},
    indent=2, sort_keys=True) + "\n")
print("G2 fixture PASS", len(products), "products")
PY

python3 - "$fixture" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
fixture = Path(sys.argv[1])
manifest = {name: value for value, name in (line.split(maxsplit=1) for line in
    Path("artifacts/manifest.sha256").read_text().splitlines())}
identity = (fixture / "identity.json").read_bytes()
if sha256(identity).hexdigest() != manifest.get("source/fixed-t512-g2-cropped-fixture-identity.json"):
    raise SystemExit("cropped G2 fixture identity is not externally bound")
products = json.loads(identity)["products"]
if set(products) != {p.name for p in fixture.iterdir() if p.is_file()} - {"identity.json"}:
    raise SystemExit("cropped G2 fixture product set mismatch")
for name, expected in products.items():
    if sha256((fixture / name).read_bytes()).hexdigest() != expected:
        raise SystemExit("cropped G2 fixture product mismatch: " + name)
PY

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
EOF
w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
inc=()
for d in "$root/src/fixed/dsp" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do inc+=("-I$(w "$d")"); done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off \
       -fno-fast-math -Wall -Wextra -Werror -DFIXED_G2_REPS=1 -DFIXED_PREFILL_HMX_PROBE_CROP)
printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

build_run() {
    local name=$1 mutation=${2:-} objects=()
    for source in "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
                  "$root/tests/fixed/probes/t512_g2/probe.c"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${flags[@]}" $mutation "${inc[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/lib$name.so")" "${objects[@]}" "$(w "$lib")" -lc -lm
    (cd "$out" && timeout "${FIXED_G2_TIMEOUT:-1800}" "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
        --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./lib$name.so" report-$name.txt fixture > "$name.txt" 2>&1) || true
    cat "$out/report-$name.txt" 2>/dev/null || { tail -40 "$out/$name.txt"; return 1; }
}

build_run g2
grep -q '^scope=cropped 128x32, one 64-row tile G2 microprobe$' "$out/report-g2.txt"
grep -q '^FIXED_T512_G2_MICROPROBE arm=A workers=1 status=0 checks_per_pass=32768 verified_passes=2 measured_passes=1$' "$out/report-g2.txt"
grep -q '^FIXED_T512_G2_MICROPROBE arm=B workers=4 status=0 checks_per_pass=32768 verified_passes=2 measured_passes=1$' "$out/report-g2.txt"
grep -q '^FIXED_T512_G2_MICROPROBE status=0$' "$out/report-g2.txt"
build_run mutant -DFIXED_PREFILL_HMX_SWAP_PLANES
grep -q '^FIXED_T512_G2_MICROPROBE arm=A workers=1 status=1 ' "$out/report-mutant.txt"
grep -q '^FIXED_T512_G2_MICROPROBE arm=B workers=4 status=1 ' "$out/report-mutant.txt"
grep -Eq 'sum_bad=[1-9][0-9]*|code_bad=[1-9][0-9]*' "$out/report-mutant.txt"
grep -q '^FIXED_T512_G2_MICROPROBE status=1$' "$out/report-mutant.txt"
echo "FIXED_T512_G2_SIM PASS"
