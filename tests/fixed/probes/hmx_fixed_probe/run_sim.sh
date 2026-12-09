#!/usr/bin/env bash
# 固定路线 HMX 探针（GQA 注意力的打分与取值）：构建并在 v73 QuRT 模拟器上运行。
# 需要 Hexagon SDK 与 HexKL，不进 run_all.sh。模拟器周期不代表真机，这里只核对数值。
# 用法：bash tests/fixed/probes/hmx_fixed_probe/run_sim.sh build/<新目录>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
EOF
out=$(realpath -m "${1:?output directory}")
mkdir "$out"

w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
include=()
for d in "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math
    -Wall -Wextra -Werror -DFXP_PROBE_REPS=1)
printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

run() {  # 名称 额外编译参数...
    local name=$1 objects=() source object
    shift
    for source in "$root/src/common/linear_hvx.c" "$root/tests/fixed/probes/hmx_fixed_probe/probe.c"; do
        object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${flags[@]}" "$@" "${include[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out")\\lib$name.so" "${objects[@]}" "$(w "$lib")" -lc
    # 模拟器不一定转发程序返回值，以汇总行为准。
    (cd "$out" && timeout "${FXP_PROBE_TIMEOUT:-1500}" "$tool/hexagon-sim.exe" -mv73na_1 ${FXP_PROBE_TIMING:+--timing} --simulated_returnval --usefs "$(w "$out")" \
        --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./lib$name.so" > "$name.txt" 2>&1) || true
    grep -E "^(VTCM|LOCKED|BEGIN|CASE|FXP_PROBE)" "$out/$name.txt" || { tail -20 "$out/$name.txt"; return 1; }
}

run probe
grep -q "^FXP_PROBE cases=12 failed=0 setup=0 unlock=0" "$out/probe.txt"
run mutant -DFXP_PROBE_MUT
grep -q "^FXP_PROBE cases=12 failed=12 " "$out/mutant.txt"
echo "FXP_PROBE_SIM PASS"
