#!/usr/bin/env python3
"""Deterministic lifetime-aware first-fit; closed time intervals, half-open address intervals."""
import argparse
import json
from pathlib import Path
from collections import defaultdict


def live(a,b): return a['start']<=b['end'] and b['start']<=a['end']
def collide(a,b): return a['offset']<b['offset']+b['size'] and b['offset']<a['offset']+a['size']
def align(x,a): return (x+a-1)//a*a


def parse(data):
    if not isinstance(data,dict) or not isinstance(data.get('buffers'),list) or not data['buffers']: raise ValueError('nonempty buffers list required')
    cap=data.get('capacity')
    if cap is not None and (type(cap)!=int or cap<=0): raise ValueError('capacity must be positive integer')
    out=[]; names=set()
    for b in data['buffers']:
        if not isinstance(b,dict) or not isinstance(b.get('name'),str) or not b['name'] or b['name'] in names: raise ValueError('unique nonempty names required')
        names.add(b['name']); b=dict(b); b.setdefault('alignment',128)
        if any(type(b.get(k))!=int for k in ('size','alignment','start','end')): raise ValueError('integer size/alignment/start/end required')
        if b['size']<=0 or b['alignment']<=0 or b['start']<0 or b['end']<b['start']: raise ValueError('invalid size/alignment/lifetime')
        if 'offset' in b and (type(b['offset'])!=int or b['offset']<0 or b['offset']%b['alignment']): raise ValueError('invalid fixed offset for '+b['name'])
        out.append(b)
    return cap,out


def validate(bs,cap):
    if any('offset' not in b for b in bs): raise ValueError('--check requires every offset')
    for i,a in enumerate(bs):
        if cap is not None and a['offset']+a['size']>cap: raise ValueError('capacity exceeded: '+a['name'])
        for b in bs[:i]:
            if live(a,b) and collide(a,b): raise ValueError('live/address overlap: '+a['name']+' / '+b['name'])


def lower(bs):
    ev=defaultdict(int)
    for b in bs: ev[b['start']]+=b['size']; ev[b['end']+1]-=b['size']
    cur=peak=0
    for t in sorted(ev): cur+=ev[t]; peak=max(peak,cur)
    return peak


def place(bs,order):
    placed=[dict(b) for b in bs if 'offset' in b]
    validate(placed,None)
    for b in sorted((b for b in bs if 'offset' not in b),key=order):
        b=dict(b); at=0
        for other in sorted((x for x in placed if live(b,x)),key=lambda x:x['offset']):
            at=align(at,b['alignment'])
            if at+b['size']<=other['offset']: break
            at=max(at,other['offset']+other['size'])
        b['offset']=align(at,b['alignment']); placed.append(b)
    validate(placed,None); return placed


def run(data,check=False):
    cap,bs=parse(data); lb=lower(bs)
    if check: validate(bs,cap); best=bs; strategy='check'
    else:
        orders={'size-first':lambda b:(-b['size'],-b['alignment'],b['start'],b['name']), 'start-first':lambda b:(b['start'],-b['size'],b['name'])}
        candidates=[(name,place(bs,key)) for name,key in orders.items()]
        strategy,best=min(candidates,key=lambda x:max(b['offset']+b['size'] for b in x[1])); validate(best,cap)
    footprint=max(b['offset']+b['size'] for b in best)
    return {'capacity':cap,'strategy':strategy,'peak_live_lower_bound':lb,'footprint':footprint,'gap_bytes':footprint-lb,'optimality_proven':footprint==lb,'buffers':sorted(best,key=lambda b:b['name'])}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input',type=Path); p.add_argument('--output',type=Path); p.add_argument('--check',action='store_true'); a=p.parse_args()
    try:
        r=run(json.loads(a.input.read_text()),a.check); output=json.dumps(r,indent=2)+'\n'
        if a.output:
            with a.output.open('x',encoding='utf-8') as f: f.write(output)
        print(output,end='')
    except (OSError,ValueError) as e: p.error(str(e)+'; heuristic failure is not proof of infeasibility')

if __name__=='__main__': main()
