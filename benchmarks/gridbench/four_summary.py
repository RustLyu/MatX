import csv,os,statistics as st,math,collections as co,json,hashlib
from pathlib import Path
from array import array
os.chdir(Path(__file__).resolve().parent)
meta={}
for item in json.loads(Path('matrices.json').read_text(encoding='utf-8-sig')):
 p=Path(item['file'])
 assert hashlib.sha256(p.read_bytes()).hexdigest()==item['matrix_sha256']
 with p.open('rb') as f:
  a=array('i');a.fromfile(f,2);n,nz=a
  ptr=array('i');ptr.fromfile(f,n+1);j=array('i');j.fromfile(f,nz)
  meta[p.name]=(n,nz,sum(ptr[k+1]-ptr[k] for k in j))
samples=[];validation=[];summary=[];stats=[]
def save(path,records):
 with open(path,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
import itertools
cases=sorted(meta)
M=2**20
backends={'N':'Native','G':'GraphBLAS','A':'AOCL-Sparse','P':'Plan'}
memory=[]
for w,t,i in itertools.product(('i4','i8'),(1,8),range(6)):
 m=cases[i];n,nz,paths=meta[m]
 key=dict(width=w,threads=t,grid=m[4:-6].strip('_'),matrix=m[-5],n=n,nnz=nz)
 for b,backend in backends.items():
  row=dict(**key,backend=backend)
  for ver in ['before','after']:
   base=Path(ver+'4')
   if b=='P' and Path('prior4').is_dir():base=Path('prior4' if ver=='before' else 'plans4')
   vals=co.defaultdict(list);errors=co.defaultdict(list);first=co.defaultdict(list)
   ops=['analyze','numeric']+(['direct'] if ver=='after' else []) if b=='P' else ['product','rebuild']
   checks=['numeric','numeric_alt','full','full_alt']+(['direct','direct_alt'] if ver=='after' else []) if b=='P' else ['product','rebuild']
   for r in range(3):
    prefix=base/(w+b+str(t)+str(r)+str(i))
    lines=prefix.with_suffix('.csv').read_text().splitlines()
    tags=[l.split(',') for l in lines if l.startswith('#')]
    assert tags[0][0]=='#initial' and tags[1][0]==('#plan' if b=='P' else '#peak')
    peak=int(tags[1][1]);init=int(tags[0][1])
    mem=dict(rss=peak/M,initial=init/M,delta=(peak-init)/M)
    if b=='P':mem['capacity']=int(tags[1][2])/M
    for k,v in mem.items():vals[k].append(v)
    runkey=dict(**key,backend=backend,version=ver,run=r)
    memory.append(dict(**runkey,**mem))
    seen=set()
    for d in csv.DictReader(l for l in lines if not l.startswith('#')):
     op=d['op'];idx=int(d['sample'])
     assert d['matrix']==m and d['bytes']==w[1] and int(d['threads'])==t and op in ops and (op,idx) not in seen and 0<=idx<5 and 0<float(d['ms'])<60000
     seen.add((op,idx))
     vals[op].append(float(d['ms']))
     if not idx:first[op].append(float(d['first_ms']))
     samples.append(dict(**runkey,op=op,first_ms=d['first_ms'],sample=idx,ms=d['ms']))
    assert len(seen)==5*len(ops)
    seen=set()
    for name,op,e,aux in csv.reader(prefix.with_suffix('.log').open()):
     assert name==m and op in checks and op not in seen and 0<=float(e)<1e-12
     seen.add(op);errors[op].append(float(e))
     validation.append(dict(**runkey,op=op,error=e,peak_or_count=aux))
    assert len(seen)==len(checks)
   for k,arr in vals.items():
    row[ver+'_'+k]=st.median(arr)
    if k in ops:
     lo,med,hi=st.quantiles(arr,n=4,method='inclusive')
     stats.append(dict(**key,backend=backend,version=ver,op=k,first_ms=st.median(first[k]),p25=lo,p50=med,p75=hi,iqr_ratio=(hi-lo)/med))
   for k,v in errors.items():row[ver+'_'+k+'_err']=max(v)
  for k in (['analyze','numeric'] if b=='P' else ['product','rebuild']):
   row[k+'_speedup']=row['before_'+k]/row['after_'+k]
  for k in (['rss','capacity'] if b=='P' else ['rss']):row[k+'_saved_pct']=100*(1-row['after_'+k]/row['before_'+k])
  if b=='P':
   old=next(d for d in reversed(summary) if d['backend']=='Native')
   row['direct_gain']=old['before_rebuild']/row['after_direct']
   row['direct_ten_gain']=10*old['before_rebuild']/(row['after_analyze']+10*row['after_direct'])
  summary.append(row)
def write(name,items):
 keys=list(dict.fromkeys(k for d in items for k in d))
 save('four_'+name+'.csv',[{k:d.get(k,'') for k in keys} for d in items])
assert len(memory)==576 and len(samples)==6120 and len(validation)==1584
for name,items in [('summary',summary),('samples',samples),('accuracy',validation),('memory',memory),('quartiles',stats)]:write(name,items)
for w,t in itertools.product(['i4','i8'],[1,8]):
 for b in backends.values():
  sel=[r for r in summary if r['width']==w and r['threads']==t and r['backend']==b]
  ks=['analyze_speedup','numeric_speedup','capacity_saved_pct','rss_saved_pct','direct_gain','direct_ten_gain'] if b=='Plan' else ['product_speedup','rebuild_speedup','rss_saved_pct']
  print(w,t,b,*[round(st.median(d[k] for d in sel),3) for k in ks])
  if t==8:
   r=next(d for d in sel if '70k' in d['grid'] and d['matrix']=='J')
   print('70k J',*[round(r[k],3) for k in (['before_analyze','after_analyze','before_numeric','after_numeric','after_direct','before_capacity','after_capacity'] if b=='Plan' else ['before_product','after_product','before_rebuild','after_rebuild'])+['before_rss','after_rss']])
print('errors',[(k,max(d[k] for d in summary if k in d)) for k in sorted(set(k for d in summary for k in d if k.endswith('_err')))])
print('noisy',sum(r['iqr_ratio']>.2 for r in stats))
