#!/usr/bin/env python3
"""Read-only SHA256 verifier. Explicit archive path mapping, never executes artifacts."""
import argparse, hashlib, json, re, sys
from pathlib import Path

HASH=re.compile(r'^([a-fA-F0-9]{64}) [ *](.+)$')
META={'source_commit','route','performance_profile','sdk','dsp_flags','host_flags'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()
def verify(manifest,root,mode='sha256',prefixes=()):
    root=Path(root).resolve(); manifest=Path(manifest).resolve(); manifest.relative_to(root)
    if mode not in ('sha256','build-identity'):raise ValueError('unknown format')
    # Explicit prefix mappings only, non-overlapping; unmatched absolute paths remain unmapped.
    if any(not p.startswith('/') or not p.endswith('/') for p in prefixes):raise ValueError('prefixes must be absolute and end in /')
    if len(set(prefixes))!=len(prefixes) or any(a.startswith(b) for a in prefixes for b in prefixes if a!=b):raise ValueError('overlapping prefixes')
    rows=[]; seen=set(); meta={}
    for i,line in enumerate(manifest.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():continue
        m=HASH.fullmatch(line)
        if not m:
            k,_,v=line.partition(' ')
            if mode=='build-identity' and k in META and v and k not in meta:meta[k]=v;continue
            raise ValueError(f'line {i}: unsupported record')
        expected,name=m.groups()
        if name in seen:raise ValueError(f'line {i}: duplicate entry')
        seen.add(name)
        if '\\' in name or '..' in Path(name).parts or '\x00' in name:raise ValueError(f'unsafe path: {name}')
        p=None
        if name.startswith('/'):
            for pre in prefixes:
                if name.startswith(pre):p=root/name[len(pre):];break
        else:
            if ':' in name:raise ValueError(f'unsupported path {name}')
            p=(manifest.parent if mode=='build-identity' and '/' not in name else root)/name
        rec={'entry':name,'expected_sha256':expected.lower()}
        if p is None:rec['status']='unmapped'
        else:
            p=p.resolve();rec['path']=str(p.relative_to(root))
            if not p.is_file():rec['status']='missing'
            else:
                rec['actual_sha256']=sha(p);rec['status']='match' if rec['actual_sha256']==rec['expected_sha256'] else 'mismatch'
        rows.append(rec)
    if not rows:raise ValueError('empty manifest')
    counts={k:sum(r['status']==k for r in rows) for k in ('match','mismatch','missing','unmapped')}
    return {'status':'FAIL' if counts['mismatch'] else 'BLOCKED' if counts['missing'] or counts['unmapped'] else 'PASS','scope':'listed accessible bytes only, not build reproducibility, loaded ELF, coverage or authenticity','counts':counts,'metadata':meta,'entries':rows}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--root',type=Path,required=True);p.add_argument('--format',choices=['sha256','build-identity'],default='sha256');p.add_argument('--strip-prefix',action='append',default=[]);a=p.parse_args()
    try:
        r=verify(a.manifest,a.root,a.format,a.strip_prefix); print(json.dumps(r,indent=2));return {'PASS':0,'FAIL':1,'BLOCKED':2}[r['status']]
    except (ValueError,OSError) as e:print(f'INVALID: {e}',file=sys.stderr);return 2
if __name__=='__main__':sys.exit(main())
