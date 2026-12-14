#!/usr/bin/env bash
# Run the cropped 128x32, one 64-row tile G2 microprobe on the registered QCS8550 device.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
scope='cropped 128x32, one 64-row tile G2 microprobe'
[[ $# == 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "usage: $0 FIXTURE_DIR NEW_OUTPUT_DIR TRANSPORT" >&2; exit 2; }
fixture=$(realpath "$1")
out=$(realpath -m "$2")
case "$out" in "$root"/build/*) ;; *) echo "output must be under build/" >&2; exit 2 ;; esac
test ! -e "$out" || { echo "output must be new" >&2; exit 2; }

sdk=${FIXED_G2_SDK:-/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0}
hexkl=${FIXED_G2_HEXKL:-/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon}
run_main=${FIXED_G2_RUN_MAIN:-$sdk/libs/run_main_on_hexagon/ship}
manifest=${FIXED_G2_MANIFEST:-$root/artifacts/manifest.sha256}
contract=${FIXED_G2_CONTRACT:-$root/contracts/dynamic/acceptance.json}
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
clang=$tool/hexagon-clang.exe
header=$hexkl/include/hexkl_micro.h
library=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
transport=$3
probe=$root/tests/fixed/probes/t512_g2
fixed=$root/src/fixed/dsp
replay=$root/tools/fixed/replay_t512_g2.py
wslpath_command=${WSLPATH:-wslpath}
w() { "$wslpath_command" -w "$1"; }
a() { "$adb" -t "$transport" "$@"; }

source_commit=$(git rev-parse HEAD)
dirty=$(git status --porcelain --untracked-files=no)
test -z "$dirty" || { echo "tracked source tree is dirty" >&2; exit 1; }

expected_clang=${FIXED_G2_CLANG_SHA256:-039c2fc1840b06a3601fa63972d86d1b575d7a1afeae2f3504a1843df147c047}
expected_header=${FIXED_G2_HEXKL_HEADER_SHA256:-ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c}
expected_library=${FIXED_G2_HEXKL_LIBRARY_SHA256:-e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262}
python3 - "$fixture" "$manifest" "$clang" "$header" "$library" \
    "$expected_clang" "$expected_header" "$expected_library" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
fixture, manifest_path, clang, header, library = map(Path, sys.argv[1:6])
expected = sys.argv[6:9]
scope = "cropped 128x32, one 64-row tile G2 microprobe"
def require(value, reason):
    if not value:
        raise SystemExit(reason)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
entries = {}
for line in manifest_path.read_text().splitlines():
    value, name = line.split(maxsplit=1)
    require(name not in entries, "duplicate manifest entry: " + name)
    entries[name] = value
identity_path = fixture / "identity.json"
identity_bytes = identity_path.read_bytes()
require(digest(identity_path) == entries.get("source/fixed-t512-g2-cropped-fixture-identity.json"),
        "cropped G2 fixture external identity mismatch")
identity = json.loads(identity_bytes)
require(identity.get("scope") == scope, "cropped G2 fixture scope mismatch")
products = identity.get("products")
require(isinstance(products, dict) and products, "cropped G2 fixture products missing")
require(set(products) == {p.name for p in fixture.iterdir() if p.is_file()} - {"identity.json"},
        "cropped G2 fixture contains an unbound product")
for name, value in products.items():
    require(digest(fixture / name) == value, "cropped G2 fixture product mismatch: " + name)
for path, wanted, manifest_name, label in (
        (clang, expected[0], "source/hexagon-clang-19.0.07.exe", "hexagon-clang"),
        (header, expected[1], "source/hexkl-micro.h", "HexKL header"),
        (library, expected[2], "source/hexkl-micro-v73.a", "HexKL library")):
    actual = digest(path)
    require(actual == wanted and actual == entries.get(manifest_name), label + " SHA-256 mismatch")
PY

mkdir "$out"
"$clang" --version > "$out/toolchain.txt"
grep -qi 'Hexagon.*19\.0\.07' "$out/toolchain.txt"
{
    printf '%s  hexagon-clang.exe\n' "$(sha256sum "$clang" | cut -d ' ' -f1)"
    printf '%s  hexkl_micro.h\n' "$(sha256sum "$header" | cut -d ' ' -f1)"
    printf '%s  libhexkl_micro.a\n' "$(sha256sum "$library" | cut -d ' ' -f1)"
} > "$out/toolchain.sha256"

a get-state >/dev/null
a get-serialno | tr -d '\r\n' | sha256sum | awk '{print $1}' > "$out/serial.sha256"
{
    a shell 'getprop ro.product.device'
    a shell 'getprop ro.build.fingerprint'
    a shell 'uname -m'
} | tr -d '\r' > "$out/device.txt"
{
    for property in ro.soc.model ro.soc.manufacturer ro.board.platform ro.hardware; do
        value=$(a shell "getprop $property" | tr -d '\r')
        printf '%s=%s\n' "$property" "$value"
    done
} > "$out/soc.txt"
grep -Eq '^ro\.soc\.model=(QCS8550|SM8550)$' "$out/soc.txt"
grep -qx 'ro.board.platform=kalama' "$out/soc.txt"
{
    echo 'domain=cdsp:3'
    echo 'target=hexagonv73'
    for property in ro.vendor.build.fingerprint ro.bootimage.build.fingerprint gsm.version.baseband \
                    ro.build.version.incremental ro.build.version.security_patch; do
        value=$(a shell "getprop $property" 2>&1 | tr -d '\r') || {
            echo "CDSP/firmware identity unreadable: $property" >&2
            exit 1
        }
        test -n "$value" || { echo "CDSP/firmware identity unreadable: $property is empty" >&2; exit 1; }
        printf '%s=%s\n' "$property" "$value"
    done
    value=$(a shell 'uname -a' 2>&1 | tr -d '\r') || {
        echo 'CDSP/firmware identity unreadable: uname' >&2
        exit 1
    }
    test -n "$value" || { echo 'CDSP/firmware identity unreadable: uname is empty' >&2; exit 1; }
    printf 'uname=%s\n' "$value"
    for path in /sys/devices/soc0/soc_id /sys/devices/soc0/machine /sys/devices/soc0/family; do
        value=$(a shell "cat $path" 2>&1 | tr -d '\r') || {
            echo "CDSP/firmware identity unreadable: $path" >&2
            exit 1
        }
        test -n "$value" || { echo "CDSP/firmware identity unreadable: $path is empty" >&2; exit 1; }
        printf '%s=%s\n' "$path" "$value"
    done
    value=$(a shell 'found=0; for directory in /vendor/firmware_mnt/image /vendor/firmware/image; do if [ -d "$directory" ]; then listing=$(ls -ld "$directory"/cdsp* 2>/dev/null) && { printf "%s\n" "$listing"; found=1; }; fi; done; [ "$found" -eq 1 ]' 2>&1 | tr -d '\r' | tr '\n' '|') || {
        echo 'CDSP/firmware identity unreadable: firmware listing' >&2
        exit 1
    }
    test -n "$value" || { echo 'CDSP/firmware identity unreadable: firmware listing is empty' >&2; exit 1; }
    printf 'firmware_listing=%s\n' "$value"
    echo 'collection_status=complete'
} > "$out/cdsp-firmware.txt"
python3 - "$out" "$contract" <<'PY'
import json, sys
from pathlib import Path
out, contract = map(Path, sys.argv[1:])
want = json.loads(contract.read_text())["device"]
if (out / "serial.sha256").read_text().strip() != want["serial_sha256"]:
    raise SystemExit("device serial identity mismatch")
if (out / "device.txt").read_text().splitlines() != [want[k] for k in ("product", "fingerprint", "arch")]:
    raise SystemExit("device identity mismatch")
PY

inc=()
for directory in "$fixed" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do inc+=("-I$(w "$directory")"); done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off \
       -fno-fast-math -Wall -Wextra -Werror -DFIXED_G2_REPS=5 -DFIXED_PREFILL_HMX_PROBE_CROP)
sources=("$fixed/fixed_prefill_hmx.c" "$fixed/fixed_prefill_kernels.c" "$probe/probe.c")
identity_sources=("${sources[@]}" "$fixed/fixed_prefill_hmx.h" "$fixed/fixed_prefill_kernels.h" \
                  "$probe/run_device.sh" "$probe/run_sim.sh" "$replay")
objects=()
for source in "${sources[@]}"; do
    object=$out/$(basename "$source" .c).o
    "$clang" "${flags[@]}" "${inc[@]}" -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$clang" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libfixed_t512_g2.so")" "${objects[@]}" "$(w "$library")" -lc -lm
{
    printf 'source_commit %s\nsource_dirty clean\nscope %s\ndsp_flags %s\n' "$source_commit" "$scope" "${flags[*]}"
    for source in "${identity_sources[@]}"; do
        printf '%s  %s\n' "$(sha256sum "$source" | cut -d ' ' -f1)" "${source#$root/}"
    done
    printf '%s  build/libfixed_t512_g2.so\n' "$(sha256sum "$out/libfixed_t512_g2.so" | cut -d ' ' -f1)"
} > "$out/build-identity.txt"

remote=/data/local/tmp/qcs_fixed_t512_g2_micro_$(date +%s)_$$
cleanup() { a shell "rm -rf '$remote'" >/dev/null 2>&1 || true; }
trap cleanup EXIT
a shell 'ps -A -o NAME' | python3 -c 'import sys; names=[x.strip() for x in sys.stdin]; bad=not names or names[0]!="NAME" or any(x.startswith(("decoder_block_host","run_main_on_hex","qcs_qnn_statefu","qnn-net-run","sysMonApp")) for x in names[1:]); sys.exit("device is not idle") if bad else None'
a shell "mkdir '$remote'"
files=("$run_main/android_aarch64/run_main_on_hexagon" \
       "$run_main/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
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
PYTHONPATH="$root/tools/fixed" python3 - "$out/report.txt" > "$out/summary.tmp" <<'PY'
import sys
from pathlib import Path
from replay_t512_g2 import measurements
result = measurements(Path(sys.argv[1]).read_bytes())
print("arm\tworkers\tp50_ticks\tp50_ms")
for arm in ("A", "B"):
    row = result[arm]
    print("{}\t{}\t{}\t{:.6f}".format(arm, row["workers"], row["p50_ticks"], row["p50_ms"]))
PY
mv "$out/summary.tmp" "$out/summary.tsv"

stage=$out/evidence-stage
mkdir -p "$stage/identity" "$stage/build" "$stage/fixture" "$stage/execution" "$stage/source"
cp "$out/device.txt" "$stage/identity/device.txt"
cp "$out/serial.sha256" "$stage/identity/serial.sha256"
cp "$out/soc.txt" "$stage/identity/soc.txt"
cp "$out/cdsp-firmware.txt" "$stage/identity/cdsp-firmware.txt"
cp "$out/toolchain.txt" "$stage/identity/toolchain.txt"
cp "$out/toolchain.sha256" "$stage/identity/toolchain.sha256"
cp "$out/inputs.sha256" "$stage/identity/inputs.sha256"
cp "$out/device-inputs.sha256" "$stage/identity/device-inputs.sha256"
cp "$out/build-identity.txt" "$stage/build/build-identity.txt"
cp "$out/libfixed_t512_g2.so" "$stage/build/libfixed_t512_g2.so"
cp "$fixture"/* "$stage/fixture/"
cp "$out/report.txt" "$stage/execution/report.txt"
cp "$out/summary.tsv" "$stage/execution/summary.tsv"
cp "$out/console.txt" "$stage/execution/console.txt"
cp "$out/command.txt" "$stage/execution/command.txt"
for source in "${identity_sources[@]}"; do
    relative=${source#$root/}
    mkdir -p "$stage/source/$(dirname "$relative")"
    cp "$source" "$stage/source/$relative"
done
python3 - "$stage/metadata.json" "$source_commit" "$fixture/identity.json" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
output, commit, fixture = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
metadata = {"scope": "cropped 128x32, one 64-row tile G2 microprobe",
            "source_commit": commit, "source_dirty": "clean", "target": "hexagonv73",
            "fixture_identity_sha256": sha256(fixture.read_bytes()).hexdigest()}
output.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
PY
(cd "$stage" && find . -type f ! -name archive-manifest.sha256 -printf '%P\0' | sort -z | \
    xargs -0 sha256sum > archive-manifest.sha256)
(cd "$stage" && find . -type f -printf '%P\0' | sort -z > "$out/evidence-files.list")
/usr/bin/tar -C "$stage" --null -T "$out/evidence-files.list" -czf "$out/evidence.tar.gz"
sha256sum "$out/evidence.tar.gz" > "$out/evidence.sha256"
PYTHONPATH="$root/tools/fixed" python3 "$replay" --manifest "$manifest" --contract "$contract" \
    "$out/evidence.tar.gz" > "$out/replay.json"
cat "$out/summary.tsv"
echo "scope=$scope"
echo "four-worker scope: projection-code tail and SwiGLU shards only; production HMX projections remain serial"
echo "FIXED_T512_G2_MICROPROBE_DEVICE PASS"
