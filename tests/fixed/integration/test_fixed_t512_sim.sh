#!/usr/bin/env bash
# Build one production v73 diagnostic image per selected tensor and compare T512+next exact codes.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
cd "$root"
mode=full
if [[ ${1:-} == --contract-only ]]; then mode=contract; shift; fi
out=$(realpath -m "${1:?new output directory under build/}")
case $out in "$root"/build/*) ;; *) echo 'output must be under build/' >&2; exit 2 ;; esac
test ! -e "$out" || { echo 'output must be new' >&2; exit 2; }
mkdir "$out"

names=(rms1 q k v q_rope k_out qk attention_probs av o residual1 rms2 gate up silu_product down hidden_out)
for id in $(seq 1 17); do
    gcc -std=gnu11 -Wall -Wextra -Werror -fsyntax-only -DDECODER_BLOCK_FIXED_T512 \
        -DDECODER_BLOCK_FIXED_T512_DUMP=$id -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/tests/fixed/integration/fixed_t512_sim.c"
done
if [[ $mode == contract ]]; then
    mkdir "$out/images"
    python3 "$root/tests/fixed/integration/fixed_images.py" "$out/images"
    python3 - "$out" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
(root / "hidden_short.f32").write_bytes(bytes(512 * 896 * 4))
(root / "hidden_next.f32").write_bytes(bytes(896 * 4))
PY
    gcc -std=gnu11 -O1 -g -ffp-contract=off -Wall -Wextra -Werror \
        -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_DUMP=1 \
        -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_FAKE_PIPELINE -DFIXED_PREFILL_SOFTMAX \
        -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
        "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
        "$root/tests/fixed/integration/fixed_t512_sim.c" -lm -o "$out/contract-driver"
    mkdir "$out/run"
    "$out/contract-driver" "$out/run" "$out/images/fixed_weights.bin" "$out/images/fixed_t512.bin" \
        "$out/hidden_short.f32" "$out/hidden_next.f32" > "$out/run/driver.txt"
    grep -q '^FIXED_T512_SIM tensor=rms1 .* PASS$' "$out/run/driver.txt"
    grep -q $'^prefill\t512$' "$out/run/lengths.tsv"
    grep -q $'^next\t513$' "$out/run/lengths.tsv"
    test "$(stat -c %s "$out/run/rep0.prefill.rms1.u16")" = $((512 * 896 * 2))
    printf 'contract_ids\t17\n' > "$out/status.tsv"
    echo 'FIXED_T512_SIM_CONTRACT PASS'
    exit 0
fi

trial=${FIXED_T512_TRIAL:-/home/maxin/Code/QNN/QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial}
decode=${FIXED_T512_DECODE:-/home/maxin/Code/QNN/QCS8550_Decoder_Quant/build/qnn-phase0/p03c/graphs}
fixed_inputs=${FIXED_T512_FIXED_INPUTS:-$root/build/fixed-inputs}
host_inputs=${FIXED_T512_HOST_INPUTS:-$root/build/device-inputs}
input=$out/input
mkdir "$input"

PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" /usr/bin/python3 - "$root" "$fixed_inputs" "$host_inputs" "$input" <<'PY'
from hashlib import sha256
from pathlib import Path
import shutil, sys
from verify_bundle import manifest_entries

root, fixed, host, output = map(Path, sys.argv[1:])
manifest = manifest_entries(root / "artifacts/manifest.sha256")
sources = {
    "fixed_weights.bin": (fixed / "fixed_weights.bin", "fixed/fixed_weights.bin"),
    "fixed_c4096.bin": (fixed / "fixed_c4096.bin", "fixed/fixed_c4096.bin"),
    "hidden_short.f32": (host / "hidden_short.f32", "hidden_short.f32"),
    "hidden_next.f32": (host / "hidden_next.f32", "hidden_next.f32"),
}
for name, (source, manifest_name) in sources.items():
    expected = manifest.get(manifest_name)
    if expected is None or not source.is_file() or sha256(source.read_bytes()).hexdigest() != expected:
        raise SystemExit("manifest-bound input mismatch: " + name)
    shutil.copyfile(source, output / name)
PY

PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" /usr/bin/python3 \
    "$root/tools/fixed/prepare_fixed_t512.py" "$trial" "$input/fixed_c4096.bin" \
    "$input/fixed_weights.bin" "$input/fixed_t512.bin" > "$out/profile.sha256"
if [[ ${FIXED_T512_CREATE_ONLY:-0} != 1 ]]; then
    OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" /usr/bin/python3 \
        "$root/tools/fixed/run_qnn_prefill_candidate.py" "$trial" "$decode" "$out/cpu" \
        --trial-identity-sha256 f76d63f3b55a8f1a1b4ea39c55b5fa045c76d1a839b3c94d4dbd58dea795e966 \
        --inputs "$input" --dump-dir "$out/reference"
fi

sdk=${FIXED_T512_SDK:-/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0}
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=${FIXED_T512_HEXKL:-/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon}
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
base=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99 -ffp-contract=off \
      -fno-fast-math -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
      -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512 \
      -DFIXED_PREFILL_SOFTMAX -DFIXED_THREADS)
if [[ ${FIXED_T512_CREATE_ONLY:-0} == 1 ]]; then base+=(-DFIXED_T512_CREATE_ONLY); fi
common_sources=("$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_project.c" \
    "$root/src/fixed/dsp/fixed_attention.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/common/linear_hvx.c")
common_objects=()
for source in "${common_sources[@]}"; do
    object=$out/common-$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${base[@]}" "${includes[@]}" -c "$(w "$source")" -o "$(w "$object")"
    common_objects+=("$(w "$object")")
done
printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

mkdir "$out/actual"
ids=${FIXED_T512_SIM_IDS:-"1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17"}
if [[ ${FIXED_T512_CREATE_ONLY:-0} == 1 ]]; then ids=1; fi
printf 'id\ttensor\tseconds\n' > "$out/timing.tsv"
first=1
first_compare=
selected=0
for id in $ids; do
    [[ $id =~ ^([1-9]|1[0-7])$ ]] || { echo "invalid tensor id: $id" >&2; exit 2; }
    name=${names[id-1]}
    run=$out/run-$id-$name
    mkdir "$run"
    objects=()
    for source in "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
                  "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/tests/fixed/integration/fixed_t512_sim.c"; do
        object=$out/$id-$(basename "$source" .c).o
        extra=()
        [[ $(basename "$source") != fixed_prefill_hmx.c ]] || extra=(-mhmx)
        "$tool/hexagon-clang.exe" "${base[@]}" -DDECODER_BLOCK_FIXED_T512_DUMP=$id "${extra[@]}" \
            "${includes[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/libfixed_t512_$id.so")" "${objects[@]}" "${common_objects[@]}" "$(w "$library")" -lc -lm
    start=$(date +%s)
    (cd "$out" && timeout "${FIXED_T512_SIM_TIMEOUT:-3600}" "$tool/hexagon-sim.exe" -mv73na_1 \
        --simulated_returnval --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" \
        --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./libfixed_t512_$id.so" "$(w "$run")" "$(w "$input/fixed_weights.bin")" \
        "$(w "$input/fixed_t512.bin")" "$(w "$input/hidden_short.f32")" "$(w "$input/hidden_next.f32")" \
        > "$run/simulator.txt" 2>&1)
    seconds=$(($(date +%s)-start))
    if [[ ${FIXED_T512_CREATE_ONLY:-0} == 1 ]]; then
        tr -d '\r' < "$run/simulator.txt" | grep -q '^FIXED_T512_SIM create status=0 PASS$'
        printf '%s\t%s\t%s\n' "$id" create "$seconds" >> "$out/timing.tsv"
        echo "fixed T512 production create: PASS (${seconds}s)"
        echo 'FIXED_T512_SIM PASS'
        exit 0
    fi
    tr -d '\r' < "$run/simulator.txt" | grep -q "^FIXED_T512_SIM tensor=$name .* PASS$"
    grep -q $'^prefill\t512$' "$run/lengths.tsv"
    grep -q $'^next\t513$' "$run/lengths.tsv"
    PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" python3 -O \
        "$root/tools/fixed/compare_fixed_t512.py" "$out/reference" "$run" --tensor "prefill.$name" \
        > "$run/compare.tsv"
    selected=$((selected + 1))
    [[ $first_compare ]] || first_compare=$run/compare.tsv
    cp "$run/rep0.prefill.$name.u16" "$out/actual/"
    if [[ $first == 1 ]]; then
        cp "$run"/rep0.final.*.u16 "$out/actual/"
        cp "$run/lengths.tsv" "$out/actual/"
        first=0
    fi
    printf '%s\t%s\t%s\n' "$id" "$name" "$seconds" >> "$out/timing.tsv"
    echo "fixed T512 sim node $id/17 $name: PASS (${seconds}s)"
done
if [[ $selected == 17 ]]; then
    PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" python3 -O \
        "$root/tools/fixed/compare_fixed_t512.py" "$out/reference" "$out/actual" > "$out/compare.tsv"
else
    cp "$first_compare" "$out/compare.tsv"
fi
echo 'FIXED_T512_SIM PASS'
