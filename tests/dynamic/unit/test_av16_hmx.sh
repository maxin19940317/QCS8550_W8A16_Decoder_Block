#!/usr/bin/env bash
# Device kernel regression; creates a unique output and device directory, never removes them.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new build directory required}")
transport=${2:?explicit adb transport required}
[[ "$out" == "$root"/build/* && "$transport" =~ ^[1-9][0-9]*$ ]]
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
EOF
w() { wslpath -w "$1"; }
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt"; do
    includes+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off
    -fno-fast-math -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -Werror
    -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_ATTN_BATCH=3 -DDECODER_BLOCK_T512_AV16_HMX)
"$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" -c "$(w "$root/tests/dynamic/unit/test_av16_hmx.c")" -o "$(w "$out/test.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -Wl,--gc-sections -o "$(w "$out/libav16test.so")" "$(w "$out/test.o")" "$(w "$lib")" -lc -lm
runner=$sdk/libs/run_main_on_hexagon/ship
sha256sum "$root/tests/dynamic/unit/test_av16_hmx.c" "$root/src/dynamic/dsp/linear_hmx.c" \
    "$out/libav16test.so" "$runner/android_aarch64/run_main_on_hexagon" \
    "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" > "$out/identity.sha256"
adb -t "$transport" shell 'getprop ro.product.device; getprop ro.build.fingerprint; uname -m' | tr -d '\r' > "$out/device.txt"
adb -t "$transport" get-serialno | python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.read().strip().encode()).hexdigest())' > "$out/serial.sha256"
python3 - "$root/contracts/dynamic/acceptance.json" "$out/device.txt" "$out/serial.sha256" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    device = json.load(f)["device"]
with open(sys.argv[2]) as f:
    actual = f.read().splitlines()
with open(sys.argv[3]) as f:
    serial = f.read().strip()
if actual != [device[k] for k in ("product", "fingerprint", "arch")] or serial != device["serial_sha256"]:
    raise SystemExit("unexpected device identity")
PY
remote="/data/local/qcs_av16_kernel_$(date +%Y%m%d%H%M%S)_$$"
printf '%s\n' "$remote" > "$out/device-path.txt"
adb -t "$transport" shell "mkdir $remote"
for pair in "$runner/android_aarch64/run_main_on_hexagon:run_main_on_hexagon" \
    "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so:librun_main_on_hexagon_skel.so" \
    "$out/libav16test.so:libav16test.so"; do
    file=${pair%:*}; name=${pair##*:}
    adb -t "$transport" push "$file" "$remote/$name" > "$out/push-$name.txt" 2>&1
    localhash=$(sha256sum "$file" | cut -d' ' -f1)
    remotehash=$(adb -t "$transport" shell "sha256sum $remote/$name" | cut -d' ' -f1 | tr -d '\r')
    [[ "$localhash" == "$remotehash" ]]
done
adb -t "$transport" shell "chmod 755 $remote/run_main_on_hexagon; cd $remote && LD_LIBRARY_PATH=/vendor/lib64 ADSP_LIBRARY_PATH=$remote timeout 600 ./run_main_on_hexagon 3 libav16test.so $remote/report.txt; echo DECODER_BLOCK_RC=\$?" > "$out/runner.txt" 2>&1
grep -q '^DECODER_BLOCK_RC=0' "$out/runner.txt"
adb -t "$transport" pull "$remote/report.txt" "$out/report.txt" > "$out/pull.txt" 2>&1
cat "$out/report.txt"
grep -q '^AV16_HMX cases=4 failed=0 unlock=0' "$out/report.txt"
