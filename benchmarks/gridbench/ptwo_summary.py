from pathlib import Path
import os, csv, json, hashlib, collections as co, statistics as st, math
os.chdir(Path(__file__).resolve().parent)
meta=json.loads(Path('matrices.json').read_text(encoding='utf-8-sig'))
cases=sorted(m['file'] for m in meta)
assert len(cases)==6
for d in meta:
 assert hashlib.sha256(Path(d['file']).read_bytes()).hexdigest()==d['matrix_sha256']
def save(name,rows):
 with open('ptwo_'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def stats(a):
 q=st.quantiles(a,n=100,method='inclusive')
 med=st.median(a)
 return dict(n=len(a),p50=med,p95=q[94],p99=q[98],peak=max(a),over1ms=sum(x>1000 for x in a),mad=st.median(abs(x-med) for x in a),p99_to_p50=q[98]/med if med else 0,cv_pct=100*st.pstdev(a)/st.mean(a) if st.mean(a) else 0)
timings=[];memory=[];validation=[];summary=[];tail=[];M=2**20
hashes={}
def collect(key,v,mode):
 b=key['width'];t=key['cap'];i=key['id']
 samples=co.defaultdict(list);mem=co.defaultdict(list);errors=co.defaultdict(list)
 special=mode in ['tail','pin','resident','bound','park']
 for r in range(6 if special else 3):
  path=Path(v)/f'{b}_{t}_{mode}_{r}_{i}'
  row=dict(**key,version=v,mode=mode,run=r);measure=dict(row)
  nums=co.defaultdict(list)
  for op,pos,value in csv.reader(path.with_suffix('.csv').read_text().splitlines()[1:]):
   val=float(value);assert math.isfinite(val) and val>=0
   if op=='startup':
    measure['startup_us']=val;mem['startup'].append(val)
   elif op in ('digest','digest_alt'):
    assert hashes.setdefault((b,i,op),int(value))==int(value),path
    measure[op]=value
   elif op in ['peak','batch_peak','initial','plan','cache']:
    measure[op+'_bytes']=int(value);mem[op].append(int(value))
   else:
    assert len(nums[op])==int(pos)
    nums[op].append(val);samples[op].append(val)
  expected={'hot':301,'gap':11,'analyze':1} if special else {'product':11} if mode.endswith('product') else {'analyze':5,'hot':31,'batch4':11}
  assert {k:len(a) for k,a in nums.items()}==expected,path
  if mode.endswith('plan'):assert 'digest' in measure and 'digest_alt' in measure
  memory.append(measure)
  for k,a in nums.items():timings.append(dict(**row,op=k,**stats(a)))
  valid=[]
  for m,k,e,a in csv.reader(path.with_suffix('.log').open()):
   assert m==cases[i] and 0<=float(e)<1e-12
   errors[k].append(float(e));valid.append(k)
   validation.append(dict(**row,op=k,relative=e,peak_or_count=a))
  assert valid==([] if special else ['product'] if mode.endswith('product') else ['numeric','full','numeric_alt','full_alt'])
 assert len(mem['peak'])==(6 if special else 3)
 return samples,{k:st.median(a) for k,a in mem.items()},{k:max(a) for k,a in errors.items()}
for w in ['i4','i8']:
 for t in [1,8]:
  for i,f in enumerate(cases):
   k=dict(width=w,cap=t,id=i,case=f[4:-6].strip('_'),kind=f[-5])
   row=dict(k)
   for ver in (['old','new','team'] if t==8 else ['old','new']):
    prefix='team' if ver=='team' else ''
    version='p2new' if prefix else 'p2'+ver
    pp,pm,pe=collect(k,version,prefix+'product')
    sp,sm,se=collect(k,version,prefix+'plan')
    if prefix:row['startup_us']=sm['startup']
    for name,values in {**pp,**sp}.items():
     for label,val in stats(values).items():row[ver+'_'+name+'_'+label]=val
    for name,val in [('product_MiB',pm['peak']/M),('plan_MiB',sm['plan']/M),('numeric_MiB',sm['peak']/M),('batch_MiB',sm['batch_peak']/M),('cache_MiB',pm.get('cache',0)/M)]:
     row[ver+'_'+name]=val
    for name,val in {**pe,**se}.items():row[ver+'_'+name+'_err']=val
   for op in ['product','analyze','hot','batch4']:
    row[op+'_gain']=row['old_'+op+'_p50']/row['new_'+op+'_p50']
    if t==8:row['team_'+op+'_gain']=row['old_'+op+'_p50']/row['team_'+op+'_p50']
   row['product_peak_saved']=100*(1-row['new_product_MiB']/row['old_product_MiB'])
   row['plan_saved']=100*(1-row['new_plan_MiB']/row['old_plan_MiB'])
   summary.append(row)
   if t==8 and f[-5]=='Y':
    for v,mode,policy in [('p2old','tail','old'),('p2new','tail','auto'),('p2old','pin','oldpin'),('p2new','pin','scoped'),('p2new','resident','resident'),('p2new','bound','bound'),('p2new','park','park')]:
     data,_,_=collect(k,v,mode)
     for op in ['hot','gap']:
      rounds=[r for r in timings if r['width']==w and r['id']==i and r['version']==v and r['mode']==mode and r['op']==op]
      assert len(rounds)==6
      tail.append(dict(**k,policy=policy,op=op,**stats(data[op]),round_p50_min=min(r['p50'] for r in rounds),round_p50_max=max(r['p50'] for r in rounds),round_p99_median=st.median(r['p99'] for r in rounds),round_p99_max=max(r['p99'] for r in rounds)))
assert len(memory)==612 and len(validation)==900 and len(tail)==84
for label,rows in [('summary',summary),('runs',timings),('memory',memory),('accuracy',validation),('tail',tail)]:save(label,rows)
for w in ['i4','i8']:
 for t in [1,8]:
  sel=[r for r in summary if r['width']==w and r['cap']==t]
  print(w,t,'prod/anal/hot/batch/RSS%',*[round(st.median(r[k] for r in sel),3) for k in ['product_gain','analyze_gain','hot_gain','batch4_gain','product_peak_saved','plan_saved']])
  if t==8:
   for r in sel:
    if '70k' in r['case']:print('70k',r['kind'],*[round(r[k],2) for k in ['old_product_p50','new_product_p50','old_product_MiB','new_product_MiB','new_cache_MiB','old_hot_p50','new_hot_p50','old_batch4_p50','new_batch4_p50','old_numeric_MiB','new_numeric_MiB','old_batch_MiB','new_batch_MiB']])
for row in tail:
 if row['op']=='hot':print(row['width'],row['case'],row['policy'],*[round(row[k],1) for k in ['p50','p95','p99','over1ms']])
print('errors',[(k,max(r[k] for r in summary if k in r)) for k in summary[-1] if k.endswith('_err')])
print('samples',sum(d['n'] for d in timings))
