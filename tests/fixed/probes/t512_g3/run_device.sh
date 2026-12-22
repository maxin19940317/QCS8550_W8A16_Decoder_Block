#!/usr/bin/env bash
# Run the full-shape fixed T512 G3 attention chain on the registered QCS8550 device.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$root"
scope='full-shape fixed T512 G3 attention chain (8x64-row tiles)'
timing_scope='production HMX QK -> scale/mask/reorder -> Softmax -> HMX AV, full 8 tiles; exact comparison and digest excluded'
[[ $# == 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "usage: $0 FIXTURE_DIR NEW_OUTPUT_DIR TRANSPORT" >&2; exit 2; }
fixture=$(realpath "$1")
out=$(realpath -m "$2")
case "$out" in "$root"/build/*) ;; *) echo "output must be under build/" >&2; exit 2 ;; esac
test ! -e "$out" || { echo "output must be new" >&2; exit 2; }

sdk=${FIXED_G3_SDK:-/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0}
hexkl=${FIXED_G3_HEXKL:-/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon}
run_main=${FIXED_G3_RUN_MAIN:-$sdk/libs/run_main_on_hexagon/ship}
manifest=${FIXED_G3_MANIFEST:-$root/artifacts/manifest.sha256}
contract=${FIXED_G3_CONTRACT:-$root/contracts/dynamic/acceptance.json}
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
clang=$tool/hexagon-clang.exe
header=$hexkl/include/hexkl_micro.h
library=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
transport=$3
fixed=$root/src/fixed/dsp
common=$root/src/common
replay=$root/tools/fixed/replay_t512_g3.py
wslpath_command=${WSLPATH:-wslpath}
w() { "$wslpath_command" -w "$1"; }
a_path() {
    case "$adb" in
        *.exe) w "$1" ;;
        *) printf '%s\n' "$1" ;;
    esac
}
a() { "$adb" -t "$transport" "$@"; }

source_commit=$(git rev-parse HEAD)
source_dirty=clean
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    [[ ${FIXED_G3_ALLOW_DIRTY:-0} == 1 ]] || { echo "tracked source tree is dirty" >&2; exit 1; }
    source_dirty=dirty
fi
av_block_lut=${FIXED_G3_AV_BLOCK_LUT:-0}
[[ $av_block_lut == 0 || $av_block_lut == 1 ]] || { echo "FIXED_G3_AV_BLOCK_LUT must be 0 or 1" >&2; exit 2; }
av_lut_wide=${FIXED_G3_AV_LUT_WIDE:-0}
[[ $av_lut_wide == 0 || $av_lut_wide == 1 ]] || { echo "FIXED_G3_AV_LUT_WIDE must be 0 or 1" >&2; exit 2; }
[[ $av_lut_wide == 0 || $av_block_lut == 1 ]] || { echo "FIXED_G3_AV_LUT_WIDE requires FIXED_G3_AV_BLOCK_LUT=1" >&2; exit 2; }
av_zp0=${FIXED_G3_AV_ZP0:-0}
[[ $av_zp0 == 0 || $av_zp0 == 1 ]] || { echo "FIXED_G3_AV_ZP0 must be 0 or 1" >&2; exit 2; }
[[ $av_zp0 == 0 || $av_block_lut == 1 ]] || { echo "FIXED_G3_AV_ZP0 requires FIXED_G3_AV_BLOCK_LUT=1" >&2; exit 2; }
av_sync_profile=${FIXED_G3_AV_SYNC_PROFILE:-0}
[[ $av_sync_profile == 0 || $av_sync_profile == 1 ]] || { echo "FIXED_G3_AV_SYNC_PROFILE must be 0 or 1" >&2; exit 2; }
expected_clang=${FIXED_G3_CLANG_SHA256:-039c2fc1840b06a3601fa63972d86d1b575d7a1afeae2f3504a1843df147c047}
expected_header=${FIXED_G3_HEXKL_HEADER_SHA256:-ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c}
expected_library=${FIXED_G3_HEXKL_LIBRARY_SHA256:-e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262}
python3 - "$fixture" "$manifest" "$clang" "$header" "$library" \
    "$expected_clang" "$expected_header" "$expected_library" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
fixture, manifest_path, clang, header, library = map(Path, sys.argv[1:6])
expected = sys.argv[6:9]
def require(value, reason):
    if not value: raise SystemExit(reason)
def digest(path): return sha256(path.read_bytes()).hexdigest()
entries = {}
for line in manifest_path.read_text().splitlines():
    value, name = line.split(maxsplit=1)
    require(name not in entries, "duplicate manifest entry: " + name)
    entries[name] = value
identity_path = fixture / "identity.json"
require(digest(identity_path) == entries.get("source/fixed-t512-g3-deterministic-identity.json"),
        "G3 fixture external identity mismatch")
identity = json.loads(identity_path.read_bytes())
require(identity.get("scope") == "manifest-bound deterministic fixed T512 G3 exact-code fixture",
        "G3 fixture scope mismatch")
products = identity.get("products")
require(isinstance(products, dict) and products, "G3 fixture products missing")
require(set(products) == {p.name for p in fixture.iterdir() if p.is_file()} - {"identity.json"},
        "G3 fixture contains an unbound product")
for name, value in products.items():
    require(digest(fixture / name) == value, "G3 fixture product mismatch: " + name)
for path, wanted, manifest_name, label in (
        (clang, expected[0], "source/hexagon-clang-19.0.07.exe", "hexagon-clang"),
        (header, expected[1], "source/hexkl-micro.h", "HexKL header"),
        (library, expected[2], "source/hexkl-micro-v73.a", "HexKL library")):
    actual = digest(path)
    require(actual == wanted and actual == entries.get(manifest_name), label + " SHA-256 mismatch")
PY

mkdir "$out"
python3 - "$out/probe.c" <<'PY'
from pathlib import Path
import sys
Path(sys.argv[1]).write_text(r'''#include "fixed_prefill_hmx.h"
#include "fixed_prefill_softmax.h"
#include "fixed_project.h"
#ifdef FIXED_G3_AV_SYNC_PROFILE
#include "fixed_profile.h"
#endif
#include <HAP_perf.h>
#include <HAP_power.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef G3_WORKERS
#error G3_WORKERS must be defined
#endif
#ifndef G3_ARM
#error G3_ARM must be defined
#endif
#ifndef G3_REPS
#define G3_REPS 5
#endif
#ifdef FIXED_G3_AV_SYNC_PROFILE
uint64_t fixed_ticks_now(void) { return HAP_perf_get_qtimer_count(); }
#endif
enum { ALIGN=128, ROWS=64, ALL_ROWS=512, HEADS=14, GROUPS=2, DIM=64, HIDDEN=896 };
enum { SCORE_CODES=HEADS*ROWS*ALL_ROWS, ATTENTION_CODES=ROWS*HIDDEN, OPS=7 };
enum fixture_encoding { E_QUERY, E_KEY, E_QK, E_ATTENTION_SCALE, E_SCALED_QK,
 E_SCALED_QK_NFC, E_MASK, E_MASK_NFC, E_MASKED_QK, E_SCORE, E_PROBABILITY,
 E_VALUE, E_AV, FIXTURE_ENCODINGS };
struct meta_encoding { double scale; int32_t offset; uint32_t reserved; };
struct meta { char magic[4]; uint32_t version,count,reserved; struct meta_encoding e[FIXTURE_ENCODINGS];
 uint16_t attention_scale_code,tail_reserved; uint32_t tail_reserved2; };

static void *buffer(size_t bytes) { void *p=memalign(ALIGN,bytes); if(p) memset(p,0,bytes); return p; }
static int read_exact(const char *dir,const char *name,void *p,size_t n) { char path[1024];
 if(snprintf(path,sizeof path,"%s/%s",dir,name)<=0) return -1; FILE *f=fopen(path,"rb");
 if(!f) return -1; int bad=fread(p,1,n,f)!=n||fgetc(f)!=EOF; if(fclose(f)) return -1; return bad?-1:0; }
static struct fixed_encoding enc(const struct meta *m,int i) { struct fixed_encoding e={m->e[i].scale,m->e[i].offset}; return e; }
static uint64_t mix(uint64_t h,const uint16_t *p,size_t n) { for(size_t i=0;i<n;++i){ h^=p[i]; h*=1099511628211ull; } return h; }
static unsigned compare(const uint16_t *a,const uint16_t *b,size_t n,uint64_t *hash) {
 unsigned bad=0; for(size_t i=0;i<n;++i) bad+=(a[i]!=b[i]); *hash=mix(*hash,a,n); return bad; }
static int vote_turbo(void *client) { HAP_power_request_t r={0}; r.type=HAP_power_set_apptype;
 r.apptype=HAP_POWER_COMPUTE_CLIENT_CLASS; if(HAP_power_set(client,&r)) return -1; memset(&r,0,sizeof r);
 r.type=HAP_power_set_DCVS_v3; r.dcvs_v3.set_dcvs_enable=1;
 r.dcvs_v3.set_core_params=r.dcvs_v3.set_bus_params=1;
 r.dcvs_v3.core_params.min_corner=r.dcvs_v3.core_params.max_corner=r.dcvs_v3.core_params.target_corner=HAP_DCVS_VCORNER_TURBO;
 r.dcvs_v3.bus_params.min_corner=r.dcvs_v3.bus_params.max_corner=r.dcvs_v3.bus_params.target_corner=HAP_DCVS_VCORNER_TURBO;
 return HAP_power_set(client,&r); }

int main(int argc,char **argv) {
 if(argc!=3) return 2; FILE *report=fopen(argv[1],"a"); if(!report) return 2; const char *dir=argv[2];
 struct meta m; uint16_t *query=0,*qk=0,*score=0,*prob_expected=0,*av_expected=0,*actual_qk=0,*actual_score=0,*prob=0,*attention=0,*table=0;
 uint8_t *key=0,*value=0; int32_t *key_sum=0; struct fixed_prefill_hmx *hmx=0; struct fixed_projector *projector=0;
 int locked=0,rc=1; unsigned power_client=0; int8_t *owned[OPS]={0}; const int8_t *weights[OPS];
 static const int widths[OPS]={128,128,128,128,128,128,128}, outputs[OPS]={32,32,32,32,32,32,32};
 if(read_exact(dir,"meta.bin",&m,sizeof m)||memcmp(m.magic,"G3FX",4)||m.version!=2||m.count!=FIXTURE_ENCODINGS) goto done;
 query=buffer((size_t)ALL_ROWS*HIDDEN*2); key=buffer((size_t)ALL_ROWS*GROUPS*DIM); key_sum=buffer((size_t)ALL_ROWS*GROUPS*4);
 qk=buffer((size_t)HEADS*ALL_ROWS*ALL_ROWS*2); score=buffer((size_t)HEADS*ALL_ROWS*ALL_ROWS*2);
 prob_expected=buffer((size_t)HEADS*ALL_ROWS*ALL_ROWS*2); value=buffer((size_t)ALL_ROWS*GROUPS*DIM); av_expected=buffer((size_t)ALL_ROWS*HIDDEN*2);
 actual_qk=buffer((size_t)SCORE_CODES*2); actual_score=buffer((size_t)SCORE_CODES*2); prob=buffer((size_t)SCORE_CODES*2);
 attention=buffer((size_t)ATTENTION_CODES*2); table=buffer((size_t)65536*2);
 if(!query||!key||!key_sum||!qk||!score||!prob_expected||!value||!av_expected||!actual_qk||!actual_score||!prob||!attention||!table) goto done;
 if(read_exact(dir,"query.u16",query,(size_t)ALL_ROWS*HIDDEN*2)||read_exact(dir,"key.u8",key,(size_t)ALL_ROWS*GROUPS*DIM)||
 read_exact(dir,"key_sum.i32",key_sum,(size_t)ALL_ROWS*GROUPS*4)||read_exact(dir,"qk.u16",qk,(size_t)HEADS*ALL_ROWS*ALL_ROWS*2)||
 read_exact(dir,"score.u16",score,(size_t)HEADS*ALL_ROWS*ALL_ROWS*2)||read_exact(dir,"probability.u16",prob_expected,(size_t)HEADS*ALL_ROWS*ALL_ROWS*2)||
 read_exact(dir,"value.u8",value,(size_t)ALL_ROWS*GROUPS*DIM)||read_exact(dir,"av.u16",av_expected,(size_t)ALL_ROWS*HIDDEN*2)) goto done;
 for(int i=0;i<OPS;++i){ owned[i]=buffer((size_t)widths[i]*outputs[i]); if(!owned[i]) goto done; weights[i]=owned[i]; }
 if(vote_turbo(&power_client)||fixed_prefill_hmx_create(weights,widths,outputs,OPS,&hmx)||fixed_prefill_hmx_lock(hmx)) goto done;
 locked=1; if(fixed_projector_create(&projector)) goto done;
 const size_t entries=fixed_prefill_exp_table(enc(&m,E_SCORE).scale,table,65536); if(!entries) goto done;
 const struct fixed_prefill_qk_postprocess_contract post={enc(&m,E_QK),enc(&m,E_ATTENTION_SCALE),enc(&m,E_SCALED_QK),enc(&m,E_SCALED_QK_NFC),enc(&m,E_MASK),enc(&m,E_MASK_NFC),enc(&m,E_MASKED_QK),enc(&m,E_SCORE),m.attention_scale_code};
 int arm_status=0;
 for(int pass=0;pass<=G3_REPS;++pass){ unsigned qb=0,sb=0,pb=0,ab=0; size_t qc=0,sc=0,pc=0,ac=0; uint64_t elapsed=0;
  uint64_t h0=1469598103934665603ull,h1=1099511628211ull,h2=7809847782465536322ull,h3=9650029242287828579ull;
#ifdef FIXED_G3_AV_SYNC_PROFILE
  for(int i=0;i<FIXED_SEGMENT_COUNT;++i) fixed_ticks[i]=0;
  fixed_mark=0;
#endif
#ifdef FIXED_PREFILL_AV_LUT_STATS
  uint64_t av_batch_rows=0,av_scalar_rows=0,av_lut_hits=0,av_lut_misses=0;
  fixed_prefill_av_lut_stats_reset(hmx);
#endif
  for(size_t first=0;first<ALL_ROWS;first+=ROWS){ memset(actual_qk,0x5a,(size_t)SCORE_CODES*2); memset(actual_score,0x5a,(size_t)SCORE_CODES*2); memset(prob,0,(size_t)SCORE_CODES*2); memset(attention,0x5a,(size_t)ATTENTION_CODES*2);
   uint64_t at=HAP_perf_get_qtimer_count();
   int status=fixed_prefill_hmx_qk(hmx,query+first*HIDDEN,ROWS,first,key,key_sum,enc(&m,E_QUERY),enc(&m,E_KEY),enc(&m,E_QK),actual_qk);
   if(!status) status=fixed_prefill_qk_postprocess(actual_qk,ROWS,first,&post,actual_score);
   if(!status) status=fixed_pool_prefill_softmax_tile(projector,actual_score,ROWS,first,table,entries,1,prob);
   if(!status) status=fixed_prefill_hmx_av(hmx,prob,ROWS,first,value,enc(&m,E_PROBABILITY),enc(&m,E_VALUE),enc(&m,E_AV),attention);
   elapsed+=HAP_perf_get_qtimer_count()-at; if(status){ arm_status=1; goto pass_done; }
   for(size_t head=0;head<HEADS;++head) for(size_t row=0;row<ROWS;++row){ size_t visible=first+row+1;
    size_t tile=(head*ROWS+row)*ALL_ROWS, full=(head*ALL_ROWS+first+row)*ALL_ROWS;
    qb+=compare(actual_qk+tile,qk+full,visible,&h0); sb+=compare(actual_score+tile,score+full,visible,&h1); pb+=compare(prob+tile,prob_expected+full,visible,&h2);
    qc+=visible; sc+=visible; pc+=visible; }
   ab+=compare(attention,av_expected+first*HIDDEN,ATTENTION_CODES,&h3); ac+=ATTENTION_CODES;
  }
pass_done:
#ifdef FIXED_PREFILL_AV_LUT_STATS
  fixed_prefill_av_lut_stats(hmx,&av_batch_rows,&av_scalar_rows,&av_lut_hits,&av_lut_misses);
  arm_status|=av_batch_rows+av_scalar_rows!=14336||av_lut_hits+av_lut_misses!=av_batch_rows*32;
#endif
  arm_status|=qb||sb||pb||ab||qc!=1838592||sc!=1838592||pc!=1838592||ac!=458752;
  fprintf(report,"arm=%c workers=%d phase=%s rep=%d ticks=%llu qk_codes=%zu score_codes=%zu p16_codes=%zu av_codes=%zu qk_bad=%u score_bad=%u p16_bad=%u av_bad=%u digest=%016llx%016llx%016llx%016llx",
   G3_ARM,G3_WORKERS,pass?"measured":"warmup",pass?pass-1:0,(unsigned long long)elapsed,qc,sc,pc,ac,qb,sb,pb,ab,
   (unsigned long long)h0,(unsigned long long)h1,(unsigned long long)h2,(unsigned long long)h3);
#ifdef FIXED_G3_AV_SYNC_PROFILE
  fprintf(report," av_pack_ticks=%llu av_hmx_api_ticks=%llu av_readback_api_ticks=%llu av_hmx_readback_ticks=%llu av_requant_ticks=%llu",
   (unsigned long long)fixed_ticks[FIXED_SEG_AV_PACK_WORK],
   (unsigned long long)fixed_ticks[FIXED_SEG_AV_HMX_WORK],
   (unsigned long long)fixed_ticks[FIXED_SEG_AV_READBACK_WORK],
   (unsigned long long)(fixed_ticks[FIXED_SEG_AV_HMX_WORK]+fixed_ticks[FIXED_SEG_AV_READBACK_WORK]),
   (unsigned long long)fixed_ticks[FIXED_SEG_AV_REQUANT_WORK]);
#endif
#ifdef FIXED_PREFILL_AV_LUT_STATS
  fprintf(report," av_batch_rows=%llu av_scalar_rows=%llu av_lut_hits=%llu av_lut_misses=%llu",
   (unsigned long long)av_batch_rows,(unsigned long long)av_scalar_rows,
   (unsigned long long)av_lut_hits,(unsigned long long)av_lut_misses);
#ifdef DECODER_BLOCK_FIXED_T512_AV_LUT_WIDE
  fprintf(report," av_lut_half=%d",FIXED_PREFILL_AV_LUT_HALF);
#endif
#endif
  fputc('\n',report); fflush(report);
  if(arm_status) break;
 }
 fprintf(report,"FIXED_T512_G3_ATTENTION arm=%c workers=%d status=%d verified_passes=%d measured_passes=%d\n",G3_ARM,G3_WORKERS,arm_status,arm_status?0:G3_REPS+1,arm_status?0:G3_REPS);
 rc=arm_status;
done:
 if(locked) fixed_prefill_hmx_unlock(hmx);
 fixed_projector_destroy(projector); fixed_prefill_hmx_destroy(hmx);
 for(int i=OPS-1;i>=0;--i) free(owned[i]); free(table); free(attention); free(prob); free(actual_score); free(actual_qk);
 free(av_expected); free(value); free(prob_expected); free(score); free(qk); free(key_sum); free(key); free(query);
 if(report) fclose(report); return rc;
}
''')
PY

"$clang" --version > "$out/toolchain.txt"
grep -qi 'Hexagon.*19\.0\.07' "$out/toolchain.txt"
{
    printf '%s  hexagon-clang.exe\n' "$(sha256sum "$clang" | cut -d ' ' -f1)"
    printf '%s  hexkl_micro.h\n' "$(sha256sum "$header" | cut -d ' ' -f1)"
    printf '%s  libhexkl_micro.a\n' "$(sha256sum "$library" | cut -d ' ' -f1)"
} > "$out/toolchain.sha256"

a get-state >/dev/null
a get-serialno | tr -d '\r\n' | sha256sum | awk '{print $1}' > "$out/serial.sha256"
{ a shell 'getprop ro.product.device'; a shell 'getprop ro.build.fingerprint'; a shell 'uname -m'; } | tr -d '\r' > "$out/device.txt"
{
    for property in ro.soc.model ro.soc.manufacturer ro.board.platform ro.hardware; do
        printf '%s=%s\n' "$property" "$(a shell "getprop $property" | tr -d '\r')"
    done
} > "$out/soc.txt"
grep -Eq '^ro\.soc\.model=(QCS8550|SM8550)$' "$out/soc.txt"
grep -qx 'ro.board.platform=kalama' "$out/soc.txt"
{
    echo 'domain=cdsp:3'; echo 'target=hexagonv73'
    for property in ro.vendor.build.fingerprint ro.bootimage.build.fingerprint gsm.version.baseband ro.build.version.incremental ro.build.version.security_patch; do
        value=$(a shell "getprop $property" 2>&1 | tr -d '\r') || { echo "CDSP/firmware identity unreadable: $property" >&2; exit 1; }
        test -n "$value" || { echo "CDSP/firmware identity unreadable: $property is empty" >&2; exit 1; }
        printf '%s=%s\n' "$property" "$value"
    done
    value=$(a shell 'uname -a' 2>&1 | tr -d '\r') || { echo 'CDSP/firmware identity unreadable: uname' >&2; exit 1; }
    test -n "$value" || exit 1; printf 'uname=%s\n' "$value"
    for path in /sys/devices/soc0/soc_id /sys/devices/soc0/machine /sys/devices/soc0/family; do
        value=$(a shell "cat $path" 2>&1 | tr -d '\r') || { echo "CDSP/firmware identity unreadable: $path" >&2; exit 1; }
        test -n "$value" || exit 1; printf '%s=%s\n' "$path" "$value"
    done
    value=$(a shell 'found=0; for directory in /vendor/firmware_mnt/image /vendor/firmware/image; do if [ -d "$directory" ]; then listing=$(ls -ld "$directory"/cdsp* 2>/dev/null) && { printf "%s\n" "$listing"; found=1; }; fi; done; [ "$found" -eq 1 ]' 2>&1 | tr -d '\r' | tr '\n' '|') || { echo 'CDSP/firmware identity unreadable: firmware listing' >&2; exit 1; }
    test -n "$value" || exit 1; printf 'firmware_listing=%s\ncollection_status=complete\n' "$value"
} > "$out/cdsp-firmware.txt"
python3 - "$out" "$contract" <<'PY'
import json, sys
from pathlib import Path
out, contract = map(Path, sys.argv[1:])
want = json.loads(contract.read_text())["device"]
if (out / "serial.sha256").read_text().strip() != want["serial_sha256"]: raise SystemExit("device serial identity mismatch")
if (out / "device.txt").read_text().splitlines() != [want[k] for k in ("product","fingerprint","arch")]: raise SystemExit("device identity mismatch")
PY

inc=()
for directory in "$fixed" "$common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do inc+=("-I$(w "$directory")"); done
base_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX -DG3_REPS=5)
if [[ $av_block_lut == 1 ]]; then
    base_flags+=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_PREFIX \
        -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT -DFIXED_PREFILL_AV_LUT_STATS)
fi
if [[ $av_lut_wide == 1 ]]; then
    base_flags+=(-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE)
fi
if [[ $av_zp0 == 1 ]]; then
    base_flags+=(-DDECODER_BLOCK_FIXED_T512_AV_ZP0)
fi
if [[ $av_sync_profile == 1 ]]; then
    base_flags+=(-DDECODER_BLOCK_PROFILE -DDECODER_BLOCK_FIXED_T512 -DFIXED_G3_AV_SYNC_PROFILE)
fi
sources=("$fixed/fixed_prefill_hmx.c" "$fixed/fixed_prefill_softmax.c" "$fixed/fixed_project.c" "$fixed/fixed_attention.c" "$fixed/fixed_kernels.c" "$common/linear_hvx.c" "$out/probe.c")
identity_sources=("$fixed/fixed_prefill_hmx.c" "$fixed/fixed_prefill_hmx.h" "$fixed/fixed_prefill_softmax.c" "$fixed/fixed_prefill_softmax.h" "$fixed/fixed_project.c" "$fixed/fixed_project.h" "$fixed/fixed_attention.c" "$fixed/fixed_attention.h" "$fixed/fixed_kernels.c" "$fixed/fixed_kernels.h" "$common/linear_hvx.c" "$common/linear_hvx.h" "$root/tests/fixed/probes/t512_g3/run_device.sh" "$replay")
build_arm() {
    local arm=$1 workers=$2 thread_flag=$3 objects=()
    for source in "${sources[@]}"; do
        local object="$out/${arm}-$(basename "$source" .c).o"
        "$clang" "${base_flags[@]}" -DG3_ARM="'$arm'" -DG3_WORKERS="$workers" $thread_flag "${inc[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$clang" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/libfixed_t512_g3_${arm,,}.so")" "${objects[@]}" "$(w "$library")" -lc -lm
}
build_arm A 1 ''
build_arm B 4 -DFIXED_THREADS
{
    printf 'source_commit %s\nsource_dirty %s\nscope %s\ntiming_scope %s\nav_lut_wide %s\nav_sync_profile %s\narm_A_workers 1\narm_B_workers 4\n' "$source_commit" "$source_dirty" "$scope" "$timing_scope" "$av_lut_wide" "$av_sync_profile"
    printf 'dsp_flags %s\n' "${base_flags[*]}"
    printf 'arm_A_flags %s\n' "${base_flags[*]}"
    printf 'arm_B_flags %s -DFIXED_THREADS\n' "${base_flags[*]}"
    for source in "${identity_sources[@]}"; do printf '%s  %s\n' "$(sha256sum "$source" | cut -d ' ' -f1)" "${source#$root/}"; done
    printf '%s  build/probe.c\n' "$(sha256sum "$out/probe.c" | cut -d ' ' -f1)"
    printf '%s  build/libfixed_t512_g3_a.so\n' "$(sha256sum "$out/libfixed_t512_g3_a.so" | cut -d ' ' -f1)"
    printf '%s  build/libfixed_t512_g3_b.so\n' "$(sha256sum "$out/libfixed_t512_g3_b.so" | cut -d ' ' -f1)"
} > "$out/build-identity.txt"

remote=/data/local/tmp/qcs_fixed_t512_g3_$(date +%s)_$$
cleanup() { a shell "rm -rf '$remote'" >/dev/null 2>&1 || true; }
trap cleanup EXIT
a shell 'ps -A -o NAME' | python3 -c 'import sys; n=[x.strip() for x in sys.stdin]; bad=not n or n[0]!="NAME" or any(x.startswith(("decoder_block_host","run_main_on_hex","qcs_qnn_statefu","qnn-net-run","sysMonApp")) for x in n[1:]); sys.exit("device is not idle") if bad else None'
a shell "mkdir '$remote'"
files=("$run_main/android_aarch64/run_main_on_hexagon" "$run_main/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" "$out/libfixed_t512_g3_a.so" "$out/libfixed_t512_g3_b.so")
while IFS= read -r file; do files+=("$file"); done < <(find "$fixture" -maxdepth 1 -type f ! -name identity.json -print | sort)
names=()
for file in "${files[@]}"; do a push "$(a_path "$file")" "$remote/" >> "$out/push.log" 2>&1; names+=("${file##*/}"); printf '%s  %s\n' "$(sha256sum "$file" | cut -d ' ' -f1)" "${file##*/}" >> "$out/inputs.sha256"; done
a shell "cd '$remote' && sha256sum ${names[*]}" | tr -d '\r' > "$out/device-inputs.sha256"
cmp "$out/inputs.sha256" "$out/device-inputs.sha256"
printf 'scope=%s\ntiming_scope=%s\n' "$scope" "$timing_scope" > "$out/report.txt"
commands=()
for arm in a b; do
    command="cd '$remote' && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH='$remote' timeout 900 ./run_main_on_hexagon 3 libfixed_t512_g3_${arm}.so '$remote/report-${arm}.txt' '$remote'"
    commands+=("$command")
    printf '%s\n' "$command" >> "$out/command.txt"
    a shell "$command" >> "$out/console.txt" 2>&1
    a pull "$remote/report-${arm}.txt" "$(a_path "$out/report-${arm}.txt")" >> "$out/console.txt" 2>&1
    cat "$out/report-${arm}.txt" >> "$out/report.txt"
done
overall_status=0
if grep -q '^FIXED_T512_G3_ATTENTION arm=.* status=[1-9]' "$out/report.txt"; then
    overall_status=1
fi
printf 'FIXED_T512_G3_ATTENTION status=%s\n' "$overall_status" >> "$out/report.txt"
cat "$out/report.txt"
if [[ $overall_status != 0 ]]; then
    echo 'FIXED_T512_G3_ATTENTION_DEVICE FAIL' >&2
    exit 1
fi
PYTHONPATH="$root/tools/fixed" python3 - "$out/report.txt" > "$out/summary.tmp" <<'PY'
import os, sys
from pathlib import Path
from replay_t512_g3 import measurements
result = measurements(Path(sys.argv[1]).read_bytes(),
                      os.environ.get("FIXED_G3_AV_BLOCK_LUT", "0") == "1",
                      os.environ.get("FIXED_G3_AV_LUT_WIDE", "0") == "1")
print("arm\tworkers\tp50_ticks\tp50_ms")
for arm in ("A", "B"):
    row=result[arm]; print("{}\t{}\t{}\t{:.6f}".format(arm,row["workers"],row["p50_ticks"],row["p50_ms"]))
PY
mv "$out/summary.tmp" "$out/summary.tsv"

stage=$out/evidence-stage
mkdir -p "$stage/identity" "$stage/build" "$stage/fixture" "$stage/execution" "$stage/source"
cp "$out/device.txt" "$out/serial.sha256" "$out/soc.txt" "$out/cdsp-firmware.txt" "$out/toolchain.txt" "$out/toolchain.sha256" "$out/inputs.sha256" "$out/device-inputs.sha256" "$stage/identity/"
cp "$out/build-identity.txt" "$out/probe.c" "$out/libfixed_t512_g3_a.so" "$out/libfixed_t512_g3_b.so" "$stage/build/"
cp "$fixture"/* "$stage/fixture/"
cp "$out/report.txt" "$out/summary.tsv" "$out/console.txt" "$out/command.txt" "$stage/execution/"
for source in "${identity_sources[@]}"; do relative=${source#$root/}; mkdir -p "$stage/source/$(dirname "$relative")"; cp "$source" "$stage/source/$relative"; done
python3 - "$stage/metadata.json" "$source_commit" "$fixture/identity.json" "$scope" "$timing_scope" "$source_dirty" "$av_lut_wide" "$av_sync_profile" "$av_zp0" <<'PY'
from hashlib import sha256
import json,sys
from pathlib import Path
out,commit,fixture=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
data={"scope":sys.argv[4],"timing_scope":sys.argv[5],"source_commit":commit,"source_dirty":sys.argv[6],"av_lut_wide":sys.argv[7]=="1","av_sync_profile":sys.argv[8]=="1","av_zp0":sys.argv[9]=="1","target":"hexagonv73","fixture_identity_sha256":sha256(fixture.read_bytes()).hexdigest()}
out.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
PY
(cd "$stage" && find . -type f ! -name archive-manifest.sha256 -printf '%P\0' | sort -z | xargs -0 sha256sum > archive-manifest.sha256)
(cd "$stage" && find . -type f -printf '%P\0' | sort -z > "$out/evidence-files.list")
/usr/bin/tar -C "$stage" --null -T "$out/evidence-files.list" -czf "$out/evidence.tar.gz"
sha256sum "$out/evidence.tar.gz" > "$out/evidence.sha256"
PYTHONPATH="$root/tools/fixed" python3 "$replay" --manifest "$manifest" --contract "$contract" "$out/evidence.tar.gz" > "$out/replay.json"
PYTHONPATH="$root/tools/fixed" python3 -O "$replay" --manifest "$manifest" --contract "$contract" "$out/evidence.tar.gz" > "$out/replay-optimized.json"
cat "$out/summary.tsv"
echo "scope=$scope"
echo "worker scope: A uses one DSP caller; B uses four Softmax workers; production HMX QK/AV are identical"
echo "FIXED_T512_G3_ATTENTION_DEVICE PASS"
