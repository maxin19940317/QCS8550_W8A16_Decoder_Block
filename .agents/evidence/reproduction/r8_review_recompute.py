import pathlib as P,csv,statistics as S,math,hashlib,re,sys
p=P.Path(sys.argv[1]); s=P.Path(sys.argv[2]); b=p/'build/r7-followup-20261219'
for name in ['base','split','mask','maximum','clock-turbo-attr','clock-max-attr']:
 d=b/name; root=p if 'attr' in name else s; counts=[0,0,0]; missing=[]
 for line in (d/'build-identity.txt').read_text().splitlines():
  m=re.match(r'^([a-f0-9]{64})\s+(.+)$',line)
  if not m: continue
  h,f=m.groups(); rel=f.split('/QCS8550_W8A16_Decoder_Block/')[-1]; path=root/rel if rel!=f else d/f
  if path.is_file(): counts[0 if hashlib.sha256(path.read_bytes()).hexdigest()==h else 1]+=1
  else: counts[2]+=1; missing.append(f.split('/')[-1])
 print(name,counts,missing)
for name,prefix in [('split','split'),('mask','mask'),('combined','final'),('max','max')]:
 for t in [512,1]:
  arms={}
  for a in ['a','b']:
   vals=[]
   for run in [prefix,prefix+'2']:
    for r in [1,2]:
     f=b/f'{run}-{a}{r}'/'prefill/raw/steps.tsv'
     rr=list(csv.DictReader(f.open(),delimiter='\t')); assert len(rr)==12
     for x in rr:
      assert x['transport']=='0' and x['status']=='0' and x['ok']=='1' and int(x['length'])==(512 if int(x['T'])==512 else 513)
      if int(x['T'])==t and int(x['rep'])>0:vals.append((int(x['end_ns'])-int(x['start_ns']))/1e6)
   arms[a]=vals
  def stats(v):return [len(v),min(v),S.median(v),sorted(v)[math.ceil(.95*len(v))-1],max(v)]
  a,c=arms.values(); print(name,t,stats(a),stats(c),'win',sum(y<x for x in a for y in c),'pct',(1-S.median(c)/S.median(a))*100)
for n in ['clock-turbo-run','clock-max-run']:
 rr=[x for x in csv.DictReader((b/n/'prefill/raw/profile.tsv').open(),delimiter='\t') if int(x['rep'])>0]; print(n, {k:round(S.median(int(x[k]) for x in rr)/19200,3) for k in rr[0] if k not in ['rep','L']})
