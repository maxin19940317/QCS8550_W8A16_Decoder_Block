#!/usr/bin/env python3
"""Summarize observed complete trace events; never infer units or hardware utilization."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def union(intervals):
    merged=[]
    for s,e in sorted(intervals):
        if merged and s<=merged[-1][1]: merged[-1]=(merged[-1][0],max(e,merged[-1][1]))
        else: merged.append((s,e))
    return merged


def length(intervals): return sum(e-s for s,e in intervals)


def overlap(a,b):
    i=j=total=0
    while i<len(a) and j<len(b):
        s,e=a[i]; t,u=b[j]; total+=max(0,min(e,u)-max(s,t))
        if e<=u: i+=1
        else: j+=1
    return total


def analyze(data,view='auto'):
    ev=data.get('traceEvents') if isinstance(data,dict) else None
    if not isinstance(ev,list) or not all(isinstance(e,dict) for e in ev): raise ValueError('expected traceEvents list of objects')
    phase=Counter(str(e.get('ph','?')) for e in ev)
    xs=[e for e in ev if e.get('ph')=='X']
    for e in xs:
        if any(type(e.get(k)) not in (int,float) or not math.isfinite(e[k]) for k in ('ts','dur')) or e['dur']<0: raise ValueError('invalid X timestamp/duration')
        if not isinstance(e.get('args',{}),dict) and e.get('args') not in ('',None): raise ValueError('invalid X args')
    def args(e): return e.get('args') or {}
    ops=[e for e in xs if 'opid' in args(e)]
    outer=[e for e in xs if 'opid' not in args(e)]
    overview=[e for e in ops if e.get('pid')==0]; nodes=[e for e in ops if e.get('pid')!=0]
    def key(e): return json.dumps({k:v for k,v in e.items() if k!='pid'},sort_keys=True,separators=(',',':'))
    mirror=bool(overview and nodes and Counter(map(key,overview))==Counter(map(key,nodes)))
    if view=='auto':
        if overview and nodes and not mirror: raise ValueError('mixed non-mirror views; choose --view all/nodes/overview explicitly')
        view='nodes' if mirror or nodes else ('overview' if overview else 'all')
    selected={'nodes':nodes,'overview':overview,'all':ops}[view]
    # Generic complete events without opid only when no operator events exist and all selected.
    if not ops and view=='all': selected=xs; outer=[]
    by=defaultdict(list); resources=defaultdict(list); lane=defaultdict(list); node=defaultdict(list)
    for e in selected:
        s,t=e['ts'],e['ts']+e['dur']; interval=(s,t)
        by[str(e.get('name','?'))].append(interval)
        lane[str(e.get('tid','?'))].append(interval); node[str(e.get('pid','?'))].append(interval)
        flags=args(e).get('flags',{})
        flags=flags.get('flags',[]) if isinstance(flags,dict) else flags
        if not isinstance(flags,list): flags=[]
        for f in set(str(f) for f in flags): resources[f].append(interval)
    def stats(d): return {k:{'count':len(v),'sum_raw':length(v),'union_raw':length(union(v))} for k,v in sorted(d.items())}
    unions={k:union(v) for k,v in resources.items()}; labels=sorted(unions)
    r=dict(unit='raw (not inferred)',phase_counts=dict(phase),operator_x_count=len(ops),overview_count=len(overview),node_view_count=len(nodes),exact_mirror_excluding_pid=mirror,selected_view=view,selected_count=len(selected),
           selected_span_raw=(max(e['ts']+e['dur'] for e in selected)-min(e['ts'] for e in selected)) if selected else 0,
           selected_union_raw=length(union([(e['ts'],e['ts']+e['dur']) for e in selected])),
           outer_complete_events=[{k:e.get(k) for k in ('name','pid','tid','ts','dur')} for e in outer],
           by_operation=stats(by),by_pid=stats(node),by_tid=stats(lane),by_trace_flag=stats(resources),
           flag_overlap_raw={a+' & '+b:overlap(unions[a],unions[b]) for i,a in enumerate(labels) for b in labels[i+1:]})
    return r,sorted(selected,key=lambda e:(e['ts'],str(e.get('pid')),str(e.get('tid'))))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('trace',type=Path)
    p.add_argument('--view',choices=['auto','nodes','overview','all'],default='auto'); p.add_argument('--events-csv',type=Path)
    a=p.parse_args()
    try:
        r,events=analyze(json.loads(a.trace.read_text(encoding='utf-8-sig')),a.view)
        if a.events_csv:
            with a.events_csv.open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f); w.writerow(['pid','tid','name','ts_raw','dur_raw','opid','args_json'])
                for e in events: w.writerow([e.get('pid'),e.get('tid'),e.get('name'),e['ts'],e['dur'],(e.get('args') or {}).get('opid'),json.dumps(e.get('args',{}),ensure_ascii=False)])
    except (OSError,ValueError,OverflowError) as e: p.error(str(e))
    print(json.dumps(r,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
