#!/usr/bin/env bash
# Run the manifest-bound G2 production-HMX probe on the registered QCS8550 device.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
[[ $# == 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "usage: $0 FIXTURE_DIR NEW_OUTPUT_DIR TRANSPORT" >&2; exit 2; }
fixture=$(realpath "$1")
out=$(realpath -m "$2")
case "$out" in "$root"/build/*) ;; *) echo "output must be under build/" >&2; exit 2 ;; esac
test ! -e "$out" || { echo "output must be new" >&2; exit 2; }
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
runner=$sdk/libs/run_main_on_hexagon/ship
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
transport=$3
probe=$root/tests/fixed/probes/t512_g2
fixed=$root/src/fixed/dsp
w() { wslpath -w "$1"; }
a() { "$adb" -t "$transport" "$@"; }

python3 - "$fixture" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
fixture = Path(sys.argv[1])
root = Path.cwd()
def require(value, reason):
    if not value:
        raise SystemExit(reason)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
manifest = {name: value for value, name in (line.split(maxsplit=1) for line in
    (root / "artifacts/manifest.sha256").read_text().splitlines())}
identity = json.loads((fixture / "identity.json").read_text())
require(identity.get("trial_identity") == manifest.get("source/q3-t512-reset-range-trial-identity.txt"),
        "fixture trial identity mismatch")
require(identity.get("hidden_short.f32") == manifest.get("hidden_short.f32"),
        "fixture hidden identity mismatch")
require(identity.get("fixed_weights.bin") == manifest.get("fixed/fixed_weights.bin"),
        "fixture weight identity mismatch")
products = identity.get("products")
require(isinstance(products, dict) and len(products) == 27, "fixture product set mismatch")
require(set(products) == {p.name for p in fixture.iterdir() if p.is_file()} - {"identity.json"},
        "fixture contains an unbound product")
for name, expected in products.items():
    require(digest(fixture / name) == expected, "fixture product SHA-256 mismatch: " + name)
PY

sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
EOF
mkdir "$out"
a get-state >/dev/null
a get-serialno | tr -d '\r\n' | sha256sum | awk '{print $1}' > "$out/serial.sha256"
a shell 'getprop ro.product.device; getprop ro.build.fingerprint; uname -m' | tr -d '\r' > "$out/device.txt"
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
want = json.loads(Path("contracts/dynamic/acceptance.json").read_text())["device"]
if (out / "serial.sha256").read_text().strip() != want["serial_sha256"]:
    raise SystemExit("device serial identity mismatch")
if (out / "device.txt").read_text().splitlines() != [want[k] for k in ("product", "fingerprint", "arch")]:
    raise SystemExit("device identity mismatch")
PY

inc=()
for dir in "$fixed" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do inc+=("-I$(w "$dir")"); done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off \
       -fno-fast-math -Wall -Wextra -Werror -DFIXED_G2_REPS=5 -DFIXED_PREFILL_HMX_PROBE_CROP)
sources=("$fixed/fixed_prefill_hmx.c" "$fixed/fixed_prefill_kernels.c" "$probe/probe.c")
objects=()
for source in "${sources[@]}"; do
    object=$out/$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${flags[@]}" "${inc[@]}" -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libfixed_t512_g2.so")" "${objects[@]}" "$(w "$lib")" -lc -lm
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git rev-parse HEAD)" "${flags[*]}"
    sha256sum "${sources[@]}" "$fixed/fixed_prefill_hmx.h" "$fixed/fixed_prefill_kernels.h" \
        "$probe/run_device.sh" "$fixture/identity.json" "$lib" "$out/libfixed_t512_g2.so"
} > "$out/build-identity.txt"
cp "$fixture/identity.json" "$out/fixture-identity.json"

remote=/data/local/tmp/qcs_fixed_t512_g2_$(date +%s)_$$
cleanup() { a shell "rm -rf '$remote'" >/dev/null 2>&1 || true; }
trap cleanup EXIT
a shell 'ps -A -o NAME' | python3 -c 'import sys; names=[x.strip() for x in sys.stdin]; bad=not names or names[0]!="NAME" or any(x.startswith(("decoder_block_host","run_main_on_hex","qcs_qnn_statefu","qnn-net-run","sysMonApp")) for x in names[1:]); sys.exit("device is not idle") if bad else None'
a shell "mkdir '$remote'"
files=("$runner/android_aarch64/run_main_on_hexagon" \
       "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
       "$out/libfixed_t512_g2.so")
while IFS= read -r file; do files+=("$file"); done < <(find "$fixture" -maxdepth 1 -type f ! -name identity.json -print | sort)
names=()
for file in "${files[@]}"; do
    a push "$(w "$file")" "$remote/" >> "$out/push.log" 2>&1
    names+=("${file##*/}")
    printf '%s  %s\n' "$(sha256sum "$file" | cut -d ' ' -f1)" "${file##*/}" >> "$out/inputs.sha256"
done
a shell "cd '$remote' && sha256sum ${names[*]}" | tr -d '\r' > "$out/device-inputs.sha256"
cmp "$out/inputs.sha256" "$out/device-inputs.sha256"
command="cd '$remote' && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH='$remote' timeout 900 ./run_main_on_hexagon 3 libfixed_t512_g2.so '$remote/report.txt' '$remote'"
printf '%s\n' "$command" > "$out/command.txt"
rc=0
a shell "$command" > "$out/console.txt" 2>&1 || rc=$?
a pull "$remote/report.txt" "$(w "$out/report.txt")" >> "$out/console.txt" 2>&1 || { cat "$out/console.txt"; exit 1; }
cat "$out/report.txt"
(( rc == 0 )) || exit "$rc"
grep -q '^FIXED_T512_G2 arm=A workers=1 status=0 sums_checked=14336 sum_bad=0 codes_checked=14336 code_bad=0 swiglu_checked=4096 swiglu_bad=0 reps=5$' "$out/report.txt"
grep -q '^FIXED_T512_G2 arm=B workers=4 status=0 sums_checked=14336 sum_bad=0 codes_checked=14336 code_bad=0 swiglu_checked=4096 swiglu_bad=0 reps=5$' "$out/report.txt"
grep -q '^FIXED_T512_G2 status=0$' "$out/report.txt"
python3 - "$out/report.txt" > "$out/summary.tsv" <<'PY'
import statistics, sys
from pathlib import Path
values = {"A": [], "B": []}
for line in Path(sys.argv[1]).read_text().splitlines():
    fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
    if "measured" in fields and fields.get("arm") in values:
        values[fields["arm"]].append(int(fields["ticks"]))
if any(len(values[arm]) != 5 for arm in values):
    raise SystemExit("device sample count mismatch")
print("arm\tworkers\tp50_ticks\tp50_ms")
for arm, workers in (("A", 1), ("B", 4)):
    ticks = int(statistics.median(values[arm]))
    print(f"{arm}\t{workers}\t{ticks}\t{ticks / 19200:.6f}")
PY
/usr/bin/tar -C "$out" --exclude=evidence.tar.gz -czf "$out/evidence.tar.gz" .
sha256sum "$out/evidence.tar.gz" > "$out/evidence.sha256"
cat "$out/summary.tsv"
echo "FIXED_T512_G2_DEVICE PASS"
