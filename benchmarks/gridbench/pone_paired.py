from pathlib import Path
import os,sys,csv,statistics as st,random,ctypes as ct,subprocess as sp
exec(Path('pone.py').read_text(encoding='utf-8-sig').split('def build')[0])
assert ct.WinDLL('kernel32').SetProcessAffinityMask(ct.c_void_p(-1),0x5555)
d,env=setup('i8','N')
env.update(OMP_NUM_THREADS='8',OMP_THREAD_LIMIT='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MODE='tail')
out=Path('paired')
out.mkdir(exist_ok=True)
rows=[]
for r in range(20):
 for v in (['p1new','p1old'] if r%2 else ['p1old','p1new']):
  f=out/f'{r}_{v}.csv'
  sp.run([str(here/v/'i8N.exe'),str(f),'1','case_ACTIVSg70k_Y.bin'],env=env,check=True)
  a=[float(x[2]) for x in list(csv.reader(f.open()))[1:] if x[0]=='hot']
  assert len(a)==301
  rows.append([r,v,st.median(a),sorted(a)[285],sorted(a)[297],max(a),sum(t>1000 for t in a)])
with open('pone_paired.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['round','version','p50_us','p95_us','p99_us','max_us','over1ms']);w.writerows(rows)
for v in ['p1old','p1new']:
 a=[x for x in rows if x[1]==v]
 b=sorted(float(x[2]) for f in out.glob('*_'+v+'.csv') for x in list(csv.reader(f.open()))[1:] if x[0]=='hot')
 print(v,len(b),st.median(b),st.quantiles(b,n=100,method='inclusive')[98],sum(x[-1] for x in a),st.median(x[4] for x in a),[x[-1] for x in a])
