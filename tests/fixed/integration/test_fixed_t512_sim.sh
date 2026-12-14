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
    gcc -std=gnu11 -O1 -g -ffp-contract=off -Wall -Wextra -Werror \
        -DDECODER_BLOCK_FIXED_T512 -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_FAKE_PIPELINE \
        -DFIXED_PREFILL_SOFTMAX -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
        "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
        "$root/tests/fixed/integration/fixed_t512_sim.c" -lm -o "$out/full-driver"
    mkdir "$out/partial" "$out/full"
    "$out/contract-driver" "$out/partial" "$out/images/fixed_weights.bin" "$out/images/fixed_t512.bin" \
        "$out/hidden_short.f32" "$out/hidden_next.f32" > "$out/partial/driver.txt"
    "$out/full-driver" "$out/full" "$out/images/fixed_weights.bin" "$out/images/fixed_t512.bin" \
        "$out/hidden_short.f32" "$out/hidden_next.f32" > "$out/full/driver.txt"
    grep -q '^FIXED_T512_SIM tensor=rms1 scope=partial .* PASS$' "$out/partial/driver.txt"
    grep -q $'^scope\tpartial$' "$out/partial/identity.tsv"
    grep -q $'^committed_length\t0$' "$out/partial/identity.tsv"
    test ! -e "$out/partial/lengths.tsv"
    ! compgen -G "$out/partial/rep0.final.*.u16" >/dev/null
    test "$(stat -c %s "$out/partial/rep0.prefill.rms1.u16")" = $((512 * 896 * 2))
    grep -q '^FIXED_T512_SIM scope=full lengths=512,513 PASS$' "$out/full/driver.txt"
    grep -q $'^scope\tfull$' "$out/full/identity.tsv"
    grep -q $'^committed_length\t513$' "$out/full/identity.tsv"
    grep -q $'^prefill\t512$' "$out/full/lengths.tsv"
    grep -q $'^next\t513$' "$out/full/lengths.tsv"
    printf 'contract_ids\t17\nfull_runs\t1\n' > "$out/status.tsv"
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

build_image() {
    local label=$1 dump_id=${2:-} source object
    local defines=()
    [[ -z $dump_id ]] || defines=(-DDECODER_BLOCK_FIXED_T512_DUMP="$dump_id")
    objects=()
    for source in "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
                  "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/tests/fixed/integration/fixed_t512_sim.c"; do
        object=$out/$label-$(basename "$source" .c).o
        extra=()
        [[ $(basename "$source") != fixed_prefill_hmx.c ]] || extra=(-mhmx)
        "$tool/hexagon-clang.exe" "${base[@]}" "${defines[@]}" "${extra[@]}" \
            "${includes[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/libfixed_t512_$label.so")" "${objects[@]}" "${common_objects[@]}" "$(w "$library")" -lc -lm
}

run_image() {
    local label=$1 run=$2
    (cd "$out" && timeout "${FIXED_T512_SIM_TIMEOUT:-7200}" "$tool/hexagon-sim.exe" -mv73na_1 \
        --simulated_returnval --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" \
        --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./libfixed_t512_$label.so" "$(w "$run")" "$(w "$input/fixed_weights.bin")" \
        "$(w "$input/fixed_t512.bin")" "$(w "$input/hidden_short.f32")" "$(w "$input/hidden_next.f32")" \
        > "$run/simulator.txt" 2>&1)
}

mkdir "$out/actual"
ids=${FIXED_T512_SIM_IDS:-"1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17"}
for id in $ids; do
    [[ $id =~ ^([1-9]|1[0-7])$ ]] || { echo "invalid tensor id: $id" >&2; exit 2; }
done
printf 'id\ttensor\tseconds\tscope\n' > "$out/timing.tsv"
printf 'id\ttensor\tcompare_status\tfirst_failure\n' > "$out/failures.tsv"
overall_start=$(date +%s)
reuse_full=${FIXED_T512_REUSE_FULL:-}
if [[ -n $reuse_full ]]; then
    reuse_full=$(realpath "$reuse_full")
    for file in fixed_weights.bin fixed_t512.bin hidden_short.f32 hidden_next.f32; do
        cmp "$input/$file" "$reuse_full/input/$file"
    done
    full=$reuse_full/run-full
    full_seconds=0
else
    build_image full
    full=$out/run-full
    mkdir "$full"
    start=$(date +%s)
    run_image full "$full"
    full_seconds=$(($(date +%s)-start))
fi
if [[ ${FIXED_T512_CREATE_ONLY:-0} == 1 ]]; then
    tr -d '\r' < "$full/simulator.txt" | grep -q '^FIXED_T512_SIM create status=0 PASS$'
    printf '0\tcreate\t%s\tfull\n' "$full_seconds" >> "$out/timing.tsv"
    echo "fixed T512 production create: PASS (${full_seconds}s)"
    echo 'FIXED_T512_SIM PASS'
    exit 0
fi
tr -d '\r' < "$full/simulator.txt" | grep -q '^FIXED_T512_SIM scope=full lengths=512,513 PASS$'
grep -q $'^scope\tfull$' "$full/identity.tsv"
grep -q $'^committed_length\t513$' "$full/identity.tsv"
grep -q $'^prefill\t512$' "$full/lengths.tsv"
grep -q $'^next\t513$' "$full/lengths.tsv"
cp "$full"/rep0.final.*.u16 "$out/actual/"
cp "$full/lengths.tsv" "$out/actual/"
printf '0\tfinal+next\t%s\tfull\n' "$full_seconds" >> "$out/timing.tsv"
echo "fixed T512 sim full prefill+next: PASS (${full_seconds}s)"

first_compare=
selected=0
failed=0
for id in $ids; do
    name=${names[id-1]}
    if [[ $id == 17 ]]; then
        cp "$full/rep0.final.prefill.hidden_out.u16" "$out/actual/rep0.prefill.hidden_out.u16"
        run=$full
        seconds=0
        scope=full-reuse
    else
        run=$out/run-$id-$name
        mkdir "$run"
        build_image "$id" "$id"
        start=$(date +%s)
        run_image "$id" "$run"
        seconds=$(($(date +%s)-start))
        tr -d '\r' < "$run/simulator.txt" | grep -q "^FIXED_T512_SIM tensor=$name scope=partial .* PASS$"
        grep -q $'^scope\tpartial$' "$run/identity.tsv"
        grep -q $'^committed_length\t0$' "$run/identity.tsv"
        grep -q $'^tensor\tprefill\.'"$name"'$' "$run/identity.tsv"
        test ! -e "$run/lengths.tsv"
        ! compgen -G "$run/rep0.final.*.u16" >/dev/null
        cp "$run/rep0.prefill.$name.u16" "$out/actual/"
        scope=partial
    fi
    compare_status=0
    if ! PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" python3 -O \
        "$root/tools/fixed/compare_fixed_t512.py" "$out/reference" "$out/actual" --tensor "prefill.$name" \
        > "$run/compare.tsv"; then
        compare_status=1
        failed=$((failed + 1))
    fi
    first_failure=$(awk -F '\t' 'NR > 1 && $2 != 0 {print $1 ":" $5 ":" $6 ":" $7; exit}' "$run/compare.tsv")
    printf '%s\t%s\t%s\t%s\n' "$id" "$name" "$compare_status" "${first_failure:--}" >> "$out/failures.tsv"
    selected=$((selected + 1))
    [[ $first_compare ]] || first_compare=$run/compare.tsv
    printf '%s\t%s\t%s\t%s\n' "$id" "$name" "$seconds" "$scope" >> "$out/timing.tsv"
    if [[ $compare_status == 0 ]]; then
        echo "fixed T512 sim node $id/17 $name: PASS (${seconds}s, $scope)"
    else
        echo "fixed T512 sim node $id/17 $name: MISMATCH (${seconds}s, $scope, first=$first_failure)"
    fi
done
if [[ $selected == 17 ]]; then
    if ! PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" python3 -O \
        "$root/tools/fixed/compare_fixed_t512.py" "$out/reference" "$out/actual" > "$out/compare.tsv"; then
        failed=$((failed + 1))
    fi
else
    cp "$first_compare" "$out/compare.tsv"
fi
overall_seconds=$(($(date +%s)-overall_start))
printf 'scope\tfixed_t512_sim_exact_code_gate\nfull_runs\t1\nselected_nodes\t%s\ntotal_seconds\t%s\n' \
    "$selected" "$overall_seconds" > "$out/status.tsv"
if [[ $failed != 0 ]]; then
    echo "FIXED_T512_SIM MISMATCH failures=$failed"
    exit 1
fi
echo 'FIXED_T512_SIM PASS'
