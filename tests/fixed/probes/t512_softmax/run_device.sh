#!/usr/bin/env bash
# Run the isolated four-worker T512 softmax probe on an explicitly selected device.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
[[ $# == 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "usage: $0 FIXTURE_DIR NEW_OUTPUT_DIR TRANSPORT" >&2; exit 2; }
fixture=$(realpath "$1")
out=$(realpath -m "$2")
case "$out" in "$root"/build/*) ;; *) exit 2 ;; esac
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
runner=$sdk/libs/run_main_on_hexagon/ship
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
transport=$3
probe=$(dirname "$(realpath "$0")")
fixed=$root/src/fixed/dsp
common=$root/src/common
w() { wslpath -w "$1"; }
a() { "$adb" -t "$transport" "$@"; }

python3 - "$fixture" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
m = {n: h for h, n in (l.split() for l in Path("artifacts/manifest.sha256").read_text().splitlines())}
identity = json.loads((root / "identity.json").read_text())
if identity["archive_sha256"] != m["qnn-evidence/q3-prefill-device-smoke-20261211.tar.gz"]:
    raise SystemExit("fixture graph archive identity mismatch")
if identity["hidden_sha256"] != m["hidden_short.f32"]:
    raise SystemExit("fixture hidden input identity mismatch")
if sha256((root / "scores.bin").read_bytes()).hexdigest() != identity["fixture_sha256"]:
    raise SystemExit("fixture scores SHA-256 mismatch")
PY
mkdir "$out"
a get-serialno | tr -d '\r\n' | sha256sum | awk '{print $1}' > "$out/serial.sha256"
a shell 'getprop ro.product.device; getprop ro.build.fingerprint; uname -m' | tr -d '\r' > "$out/device.txt"
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
want = json.loads(Path("contracts/dynamic/acceptance.json").read_text())["device"]
if (p / "serial.sha256").read_text().strip() != want["serial_sha256"]:
    raise SystemExit("device serial identity mismatch")
if (p / "device.txt").read_text().splitlines() != [want[k] for k in ("product", "fingerprint", "arch")]:
    raise SystemExit("device identity mismatch")
PY
inc=()
for d in "$fixed" "$common" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
         "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    inc+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off
       -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror -DFIXED_THREADS -DFIXED_PREFILL_SOFTMAX)
sources=("$probe/probe.c" "$fixed/fixed_prefill_softmax.c" "$fixed/fixed_project.c" "$fixed/fixed_attention.c"
         "$fixed/fixed_kernels.c" "$common/linear_hvx.c")
objects=()
for src in "${sources[@]}"; do
    obj=$out/$(basename "$src" .c).o
    "$tool/hexagon-clang.exe" "${flags[@]}" "${inc[@]}" -c "$(w "$src")" -o "$(w "$obj")"
    objects+=("$(w "$obj")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -shared -fPIC -Wl,-Bsymbolic -Wl,--no-threads \
    "${objects[@]}" -lc -lm -o "$(w "$out/libg1softmax.so")"
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git rev-parse HEAD)" "${flags[*]}"
    sha256sum "${sources[@]}" "$fixed/"*.h "$common/decoder_block.h" "$common/linear_hvx.h" \
        "$probe/prepare.py" "$probe/run_device.sh" "$out/libg1softmax.so"
} > "$out/build-identity.txt"
cp "$fixture/identity.json" "$out/fixture-identity.json"

remote=/data/local/tmp/qcs_fixed_t512_g1_$(date +%s)_$$
a shell 'ps -A -o NAME' | python3 -c 'import sys; n=[l.strip() for l in sys.stdin]; bad=not n or n[0]!="NAME" or any(x.startswith(("decoder_block_host","run_main_on_hex","qcs_qnn_statefu","qnn-net-run","sysMonApp")) for x in n[1:]); sys.exit("device is not idle") if bad else None'
a shell "mkdir $remote"
files=("$runner/android_aarch64/run_main_on_hexagon"
       "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" "$out/libg1softmax.so" "$fixture/scores.bin")
names=()
for f in "${files[@]}"; do
    a push "$(w "$f")" "$remote/" >> "$out/push.log" 2>&1
    names+=("${f##*/}")
    printf '%s  %s\n' "$(sha256sum "$f" | cut -d ' ' -f1)" "${f##*/}" >> "$out/inputs.sha256"
done
a shell "cd $remote && sha256sum ${names[*]}" | tr -d '\r' > "$out/device-inputs.sha256"
cmp "$out/inputs.sha256" "$out/device-inputs.sha256"
cmd="cd $remote && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH=$remote timeout 90 ./run_main_on_hexagon 3 libg1softmax.so $remote/report.txt $remote/scores.bin $remote/probability.u16"
printf '%s\n' "$cmd" > "$out/command.txt"
rc=0
a shell "$cmd" > "$out/console.txt" 2>&1 || rc=$?
a pull "$remote/report.txt" "$(w "$out/report.txt")" >> "$out/console.txt" 2>&1
cat "$out/report.txt"
if (( rc != 0 )); then exit "$rc"; fi
grep -q '^FIXED_T512_SOFTMAX status=0' "$out/report.txt"
a pull "$remote/probability.u16" "$(w "$out/probability.u16")" >> "$out/console.txt" 2>&1
test "$(wc -c < "$out/probability.u16")" = "$((14 * 512 * 513 / 2 * 2))"
