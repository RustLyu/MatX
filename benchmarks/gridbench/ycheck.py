from pathlib import Path
import shutil,os
os.chdir(Path(__file__).resolve().parent)
if not Path('plans4/i4N.exe').exists():
 Path('plans4').mkdir(exist_ok=True)
 shutil.copy2('after4/i4N.exe','plans4/i4N.exe')
import os,ctypes as ct,subprocess as sp,csv,statistics as st
from pathlib import Path
os.environ.update(PATH=r'C:\msys64\ucrt64\bin;'+os.environ['PATH'],ONLY_PLAN='1',OMP_NUM_THREADS='8',OMP_THREAD_LIMIT='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1')
assert ct.windll.kernel32.SetProcessAffinityMask(ct.c_void_p(-1),0x5555)
with open('four_ycheck.csv','w',newline='') as out:
 wr=csv.writer(out);wr.writerow(['case','version','round','sample','ms'])
 for m in ['case9241pegase_Y.bin','case13659pegase_Y.bin','case_ACTIVSg70k_Y.bin']:
  res={'before4':[],'plans4':[]}
  for r in range(4):
   for d in list(res)[::1 if r%2==0 else -1]:
    f='ytest_'+d+'.csv'
    sp.run([str(Path(d)/'i4N.exe'),f,'31',m],check=True,stderr=sp.PIPE)
    for row in csv.DictReader(l for l in open(f) if not l.startswith('#')):
     if row['op']=='numeric':res[d].append(float(row['ms']));wr.writerow([m,d,r,row['sample'],row['ms']])
  print(m,[(len(a),st.quantiles(a,n=4)) for a in res.values()])
