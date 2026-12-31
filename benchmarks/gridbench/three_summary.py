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
import itertools,zipfile
names={'N':'Native','A':'AOCL-Sparse','G':'GraphBLAS'}
for w,t,b in itertools.product(['i4','i8'],[1,8],names):
 key=dict(width=w,threads=t,backend=names[b])
 rows={m:dict(**key,case=m[4:-6].strip('_'),matrix=m[-5],n=n,nnz=nz) for m,(n,nz,paths) in meta.items()}
 for tag,program,ops,errs in [('tri','tri',['product','rebuild','analyze','numeric'],['product','rebuild','numeric','numeric_alt','full','full_alt']),('fix','fixed',['setup','step'],['numeric','numeric_alt','full','full_alt'])]:
  times=co.defaultdict(list);first=co.defaultdict(list);errors=co.defaultdict(list)
  for r in range(3):
   base=f'{tag}R{r}{program}{w}{b}{t}'
   seen=set()
   for d in csv.DictReader(open(base+'.csv')):
    m=d['matrix'];op=d['op'];i=int(d['sample'])
    assert d['bytes']==w[1] and int(d['threads'])==t and (m,op,i) not in seen and 0<=i<7 and m in meta and op in ops
    seen.add((m,op,i))
    samples.append(dict(program=program,run=r,backend=names[b],**d))
    assert 0<float(d['ms'])<60000
    times[m,op].append(float(d['ms']))
    if not i:first[m,op].append(float(d['first_ms']))
   assert len(seen)==6*7*len(ops)
   seen=set()
   for m,o,e,v in csv.reader(open(base+'.log')):
    assert m in meta and o in errs and (m,o) not in seen and 0<=float(e)<1e-12
    seen.add((m,o));errors[m,o].append(float(e))
    validation.append(dict(**key,program=program,run=r,input=m,check=o,relative=e,peak_or_full_nnz=v))
   assert len(seen)==6*len(errs)
  for m,row in rows.items():
   for o in ops:
    a=times[m,o];q=st.quantiles(a,n=4,method='inclusive')
    row[o]=q[1]
    stats.append(dict(**key,input=m,op=o,first_median=st.median(first[m,o]),p25=q[0],median=q[1],p75=q[2],iqr_ratio=(q[2]-q[0])/q[1]))
   for o in errs:row[tag+'_'+o+'_err']=max(errors[m,o])
   if tag=='fix':
    row['step_full_err']=max(row['fix_full_err'],row['fix_full_alt_err'])
    row['plan_full_err']=max(row['tri_full_err'],row['tri_full_alt_err'])
    row['ten']=row['setup']+10*row['step']
    row['plan_ten']=row['analyze']+10*row['numeric']
 summary.extend(rows.values())
assert len(samples)==9072 and len(validation)==2160
for n,d in [('summary',summary),('samples',samples),('accuracy',validation),('quartiles',stats)]:save('three_'+n+'.csv',d)
for w in ['i4','i8']:
 for t in [1,8]:
  groups=[[d for d in summary if d['width']==w and d['threads']==t and d['backend']==v] for v in names.values()]
  for group in groups:
   print(w,t,group[0]['backend'],*[round(st.median(a[k]/n[k] for a,n in zip(group,groups[0])),3) for k in ['product','rebuild','step','ten']],*[sum(a[k]<n[k] for a,n in zip(group,groups[0])) for k in ['product','step','ten']])
   if t==8:
    for d in group:
     if '70k' in d['case']:print(d['matrix'],*[round(d[k],3) for k in ['product','rebuild','analyze','numeric','setup','step','ten']])
for b in names.values():
 print(b,[max(d[k] for d in summary if d['backend']==b) for k in ['tri_product_err','tri_rebuild_err','step_full_err','plan_full_err']])
print('noisy',sum(d['iqr_ratio']>.2 for d in stats))
