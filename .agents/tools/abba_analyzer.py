#!/usr/bin/env python3
"""Read-only analyzer for paired fixed-route steps.tsv (one T512 + one T1 per rep)."""
import argparse, csv, hashlib, json, math, statistics, sys
from pathlib import Path

FIELDS = 'phase rep L T start_ns end_ns transport status magic backend workers length ok'.split()

def stats(ns):
    if not ns: raise ValueError('no samples')
    s=sorted(ns); return {'n':len(s),'min_ms':s[0]/1e6,'p50_ms':statistics.median(s)/1e6,'p95_ms':s[math.ceil(.95*len(s))-1]/1e6,'max_ms':s[-1]/1e6}

def path_under(root, name):
    if not isinstance(name,str) or not name or Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError(f'unsafe path: {name}')
    p=(root/name).resolve(); p.relative_to(root); return p

def parse_steps(path, config):
    reps=config['reps_per_arm']; warm=config['warmup_reps']; by={}
    with path.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        if reader.fieldnames != FIELDS: raise ValueError(f'{path}: unsupported schema')
        for r in reader:
            if None in r or any(v is None for v in r.values()): raise ValueError(f'{path}: malformed row')
            if r['phase']!=config['phase']: raise ValueError(f'{path}: phase')
            v={k:int(r[k]) for k in FIELDS[1:]}; rep,L,T=v['rep'],v['L'],v['T']; key=(rep,L,T)
            if not 0<=rep<reps or (L,T) not in ((0,512),(512,1)) or key in by: raise ValueError(f'{path}: unexpected/duplicate rep,L,T {key}')
            if v['transport'] or v['status'] or v['ok']!=1 or v['length']!=L+T: raise ValueError(f'{path}: failed RPC {key}')
            if any(v[k]!=config[k] for k in ('magic','backend','workers')): raise ValueError(f'{path}: envelope mismatch {key}')
            if v['start_ns']<0 or v['end_ns']<=v['start_ns']: raise ValueError(f'{path}: invalid time {key}')
            by[key]=(v['start_ns'],v['end_ns'])
    if len(by)!=2*reps: raise ValueError(f'{path}: incomplete pairs')
    out={'T512':[],'T1':[],'paired':[]}; prev=None
    for rep in range(reps):
        a,b=by[(rep,0,512)],by[(rep,512,1)]
        if b[0]<a[1] or (prev is not None and a[0]<prev): raise ValueError(f'{path}: overlapping/out-of-order calls')
        prev=b[1]
        if rep>=warm:
            d,e=a[1]-a[0],b[1]-b[0]; out['T512'].append(d);out['T1'].append(e);out['paired'].append(d+e)
    return out

def analyze(config, root):
    root=Path(root).resolve(); reps=config['reps_per_arm']; warm=config['warmup_reps']
    if type(reps) is not int or type(warm) is not int or not 0<=warm<reps: raise ValueError('bad reps/warmup')
    for k in ('magic','backend','workers'):
        if type(config[k]) is not int: raise ValueError('bad envelope config')
    if config['workers']<=0 or not isinstance(config['phase'],str) or not config['phase']: raise ValueError('bad worker/phase config')
    arms=config['arms']; order=[a['variant'] for a in arms]
    if not arms or len(arms)%4 or order!=['A','B','B','A']*(len(arms)//4): raise ValueError('expected complete ordered ABBA cycles')
    seen=set(); names=set(); pooled={k:{m:[] for m in ('T512','T1','paired')} for k in ('A','B')}; records=[]
    for a in arms:
        p=path_under(root,a['path']); label=a['label']
        if p in seen or label in names: raise ValueError('duplicate arm path or label')
        seen.add(p);names.add(label); v=parse_steps(p,config)
        for m,seq in v.items(): pooled[a['variant']][m].extend(seq)
        records.append({'label':label,'variant':a['variant'],'path':a['path'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'samples_ns':v,'stats':{m:stats(x) for m,x in v.items()}})
    comp={}
    for m in ('T512','T1','paired'):
        a,b=pooled['A'][m],pooled['B'][m]; sa,sb=stats(a),stats(b); delta=sb['p50_ms']-sa['p50_ms']
        comp[m]={'A':sa,'B':sb,'delta_p50_ms':delta,'delta_percent':100*delta/sa['p50_ms'],'B_strictly_faster_pairs':sum(y<x for x in a for y in b),'pair_count':len(a)*len(b)}
    return {'scope':'paired fixed-route RPC only; order as declared, not independently verified; not a continuous decode or release verdict','limitations':'Does not verify loaded binaries, input/weight identity, clocks, actual timing order across arms, tensor equality or statistical significance. Pairwise counts are descriptive.','warmup_reps':warm,'reps_per_arm':reps,'arms':records,'comparisons':comp}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('manifest',type=Path);p.add_argument('--root',type=Path,help='steps root (default manifest parent)'); args=p.parse_args()
    try: print(json.dumps(analyze(json.loads(args.manifest.read_text()),args.root or args.manifest.parent),indent=2));return 0
    except (ValueError,KeyError,TypeError,OSError) as e: print(f'INVALID: {e}',file=sys.stderr);return 2
if __name__=='__main__':sys.exit(main())
