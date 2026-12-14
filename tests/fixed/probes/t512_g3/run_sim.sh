#!/usr/bin/env bash
# Run the full-shape fixed T512 QK/P16/AV exact-code gate in the v73 simulator.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
out=$(realpath -m "${1:?new output directory under build/}")
case "$out" in "$root"/build/*) ;; *) echo "output must be under build/" >&2; exit 2 ;; esac
test ! -e "$out" || { echo "output must be new" >&2; exit 2; }
mkdir "$out"
fixture=$out/fixture
trial=${FIXED_T512_TRIAL:-"$root/../QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial"}
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 \
    "$root/tools/fixed/generate_fixed_t512_g3_fixture.py" "$trial" \
    "$root/build/device-inputs/hidden_short.f32" "$fixture"

verify_fixture='from hashlib import sha256
import json, sys
from pathlib import Path
fixture, manifest = map(Path, sys.argv[1:])
entries = {}
for line in manifest.read_text().splitlines():
    value, name = line.split(maxsplit=1)
    if name in entries: raise SystemExit("duplicate manifest entry: " + name)
    entries[name] = value
identity_path = fixture / "identity.json"
identity = identity_path.read_bytes()
if sha256(identity).hexdigest() != entries.get("source/fixed-t512-g3-fixture-identity.json"):
    raise SystemExit("G3 fixture external identity mismatch")
data = json.loads(identity)
if data.get("scope") != "full-shape fixed T512 G3 exact-code fixture":
    raise SystemExit("G3 fixture scope mismatch")
products = data.get("products")
if not isinstance(products, dict) or set(products) != {p.name for p in fixture.iterdir() if p.is_file()} - {"identity.json"}:
    raise SystemExit("G3 fixture product set mismatch")
for name, expected in products.items():
    if sha256((fixture / name).read_bytes()).hexdigest() != expected:
        raise SystemExit("G3 fixture product mismatch: " + name)'
/usr/bin/python3 -c "$verify_fixture" "$fixture" "$root/artifacts/manifest.sha256"
/usr/bin/python3 -O -c "$verify_fixture" "$fixture" "$root/artifacts/manifest.sha256"

sdk=${FIXED_G3_SDK:-/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0}
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=${FIXED_G3_HEXKL:-/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon}
library=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $library
EOF
w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
includes=()
for directory in "$root/src/common" "$root/src/fixed/dsp" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do includes+=("-I$(w "$directory")"); done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off \
       -fno-fast-math -Wall -Wextra -Werror -DFIXED_PREFILL_HMX_PROBE_CROP \
       -DFIXED_PREFILL_SOFTMAX -DFIXED_THREADS)
sources=("$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
         "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
         "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/common/linear_hvx.c" \
         "$root/tests/fixed/unit/test_fixed_prefill_attention.c")
printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

run_case() {
    local name=$1 mutation=${2:-} objects=()
    for source in "${sources[@]}"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${flags[@]}" $mutation "${includes[@]}" \
            -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/lib$name.so")" "${objects[@]}" "$(w "$library")" -lc -lm
    (cd "$out" && timeout "${FIXED_G3_SIM_TIMEOUT:-900}" "$tool/hexagon-sim.exe" -mv73na_1 \
        --simulated_returnval --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" \
        --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./lib$name.so" "$(w "$fixture")" > "$name.txt" 2>&1) || true
}

run_case g3
tr -d '\r' < "$out/g3.txt" | grep -q '^FIXED_PREFILL_ATTENTION qk_codes=546112 p16_codes=1376256 av_codes=172032 failed=0$'
for mutation in layout causal correction; do
    macro=$(printf '%s' "$mutation" | tr '[:lower:]' '[:upper:]')
    run_case "g3-$mutation" "-DFIXED_PREFILL_ATTENTION_${macro}_MUTATION"
    if tr -d '\r' < "$out/g3-$mutation.txt" | grep -q '^FIXED_PREFILL_ATTENTION .*failed=0$'; then
        echo "G3 $mutation mutation survived" >&2
        exit 1
    fi
    grep -q 'CHECK failed' "$out/g3-$mutation.txt"
done
echo 'G3 cases=3 failed=0 mutations=3'
echo 'FIXED_T512_G3_SIM PASS'
