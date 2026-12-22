#!/usr/bin/env python3
"""R9 evidence recomputation. Usage: python3 r9_review_recompute.py EXTRACTED_BUNDLE_ROOT
Read-only, standard library. Stack audit is separately replayed from the supplied script.
"""
import csv, hashlib, math, re, statistics, sys
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1]).resolve()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(a):
    return dict(n=len(a), min=min(a), p50=statistics.median(a), p95=sorted(a)[math.ceil(.95*len(a))-1], max=max(a))
def readsteps(f):
    rr=list(csv.DictReader(f.open(), delimiter="\t"))
    assert len(rr)==12, f
    assert {(int(r["rep"]),int(r["L"]),int(r["T"])) for r in rr} == {(i,l,t) for i in range(6) for l,t in [(0,512),(512,1)]}, f
    for r in rr:
        assert r["phase"]=="measured" and r["ok"]=="1" and r["transport"]==r["status"]=="0", f
        assert r["magic"]=="1463239217" and r["backend"]=="2" and r["workers"]=="4", f
        assert int(r["length"])==int(r["L"])+int(r["T"]), f
        assert int(r["end_ns"])>int(r["start_ns"]), f
    return rr
def dur(r): return (int(r["end_ns"])-int(r["start_ns"]))/1e6
def metrics(files):
    out={512:[],1:[],"paired":[]}
    for f in files:
        byrep=defaultdict(dict)
        for r in readsteps(f):
            if int(r["rep"])>0:
                out[int(r["T"])].append(dur(r))
                byrep[int(r["rep"])][int(r["T"])]=dur(r)
        out["paired"].extend(x[512]+x[1] for x in byrep.values())
    return out
def checkhash(f, resolve):
    counts=defaultdict(int)
    for line in f.read_text().splitlines():
        m=re.fullmatch(r"([0-9a-f]{64}) [ *](.+)",line)
        if not m: continue
        h,n=m.groups(); p=resolve(n)
        status="missing" if p is None or not p.is_file() else "match" if digest(p)==h else "mismatch"
        counts[status]+=1
        if status=="mismatch": print("MISMATCH",n)
    return dict(counts)
ident=sorted(root.glob("build/**/build-identity.txt"))
for f in ident:
    def resolve(n):
        marker="/QCS8550_W8A16_Decoder_Block/"
        if marker in n: return root/n.split(marker,1)[1]
        if "/" not in n: return f.parent/n
        return None
    print("IDENTITY",f.parent.name,checkhash(f,resolve))
    print("DSP_FLAGS",f.parent.name,next(l for l in f.read_text().splitlines() if l.startswith("dsp_flags ")))
fs=sorted(root.glob("build/**/steps.tsv"))
print("STEPS",len(fs),sum(len(readsteps(f)) for f in fs))
for exp in ("r8-max-mask-20261220","r8-rms-root-once-20261220"):
    print("\nABBA",exp)
    f=sorted((root/"build"/exp).glob("s*-*/prefill/raw/steps.tsv"))
    for x in f: print(x.parent.parent.parent.name,{k:summarize(v) for k,v in metrics([x]).items()})
    a=metrics([x for x in f if "-a" in x.parent.parent.parent.name])
    b=metrics([x for x in f if "-b" in x.parent.parent.parent.name])
    for k in a:
        print(k,"A",summarize(a[k]),"B",summarize(b[k]),"B<A",sum(y<x for x in a[k] for y in b[k]),"delta_p50",statistics.median(b[k])-statistics.median(a[k]))
s=sorted((root/"build/r8-sustained-20261220").glob("blk*/prefill/raw/steps.tsv"))
print("\nSUSTAINED",{k:summarize(v) for k,v in metrics(s).items()})
rr=[readsteps(f) for f in s]
print("active_timed_rpc_ms",sum(dur(r) for rows in rr for r in rows),"span_ms",(int(rr[-1][-1]["end_ns"])-int(rr[0][0]["start_ns"]))/1e6)
for f in s:
    rows=readsteps(f)
    print(f.parent.parent.parent.name,"span_ms",(int(rows[-1]["end_ns"])-int(rows[0]["start_ns"]))/1e6)
for f in sorted(root.glob("build/**/profile.tsv")):
    rows=[r for r in csv.DictReader(f.open(),delimiter="\t") if r["L"]=="0" and int(r["rep"])>0]
    print("\nPROFILE",f.relative_to(root),"host",summarize(metrics([f.with_name("steps.tsv")])[512]))
    print({k:round(statistics.median(int(r[k]) for r in rows)/19200,6) for k in rows[0] if k not in ("rep","L")})
for d in sorted(root.glob("build/fixed-tsan.*")):
    for name,base in [("evidence.sha256",d),("source-before.sha256",root),("source-after.sha256",root),("binaries-generated.sha256",d)]:
        print("TSAN",name,checkhash(d/name,lambda n:base/n))
    print("TSAN_SNAPSHOT_EQUAL",(d/"source-before.sha256").read_bytes()==(d/"source-after.sha256").read_bytes())
