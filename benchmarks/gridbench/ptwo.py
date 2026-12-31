from pathlib import Path
import subprocess as sp,sys,os,re,itertools,time
here=Path(__file__).resolve().parent;os.chdir(here)
root=here.parents[1]
cases=sorted(p.name for p in here.glob('case*_?.bin'))
assert len(cases)==6
tool=r'C:\msys64\ucrt64\bin'
os.environ['PATH']=tool+os.pathsep+os.environ['PATH']
def setup(w,b):
 d=root/('build_'+w)/dict(G='static',N='native-static',A='aocl-static' if w=='i4' else 'aocl-shared')[b]
 env=os.environ.copy();deps=d.parent/'deps'
 env['PATH']=os.pathsep.join(map(str,[d/'bin',deps/'suitesparse/bin',deps/'openblas/bin',tool,env['PATH']]))
 return d,env
def build(w,b,probe=False):
 d,env=setup(w,b)
 cmd=sp.check_output(['ninja','-t','commands','matx_benchmarks'],cwd=d,text=True).splitlines()
 inc=[x for x in next(x for x in cmd if ' -c ' in x and x.endswith('/matx_benchmarks.cpp')).split() if x.startswith(('-I','-D')) and not x.startswith('-DMATX_COMPILER')]
 libs=[x for x in cmd[-1].split() if x.endswith('.a') and any(s in x for s in ('libmatx_sparse_blas','libmatx_core','libmatx_types','libmatx_tools','libgraphblas','libmatx_aocl','libspdlog','libopenblas'))]
 if probe:
  inc+=['-DCHECK_AOCL','-I'+str(d/'sparse_blas/aocl-headers')]
  if w=='i8':libs.append('sparse_blas/libmatx_aocl_sparse_i8.a')
 exe=here/ver/(w+b+'.exe')
 args=['g++',*inc,'-std=gnu++20','-O3','-DMATX_CSR_OPENMP=1','-DNEW_CODE','-DPONE','-DPTWO' if ver=='p2new' else '-DBASE','-I'+str(root/'sparse_blas/src'),'-lpsapi','-DNDEBUG','-fopenmp',str(here/'ptwo.cpp'),'-o',str(exe),'-Wl,--start-group',*libs,'-Wl,--end-group','-lpsapi']
 p=sp.run(args,env=env,cwd=d,capture_output=True,text=True)
 if p.returncode:
  (here/'error.log').write_text(str(args)+'\n'+p.stderr)
  print(w,b,p.stderr[:950]);sys.exit(1)
 print('built',exe.name,flush=True)

import shutil,ctypes as ct


if sys.argv[1]!='run':
 ver=sys.argv[1]
 Path(ver).mkdir(exist_ok=True)
 for w in ['i4','i8']:build(w,'N')
 sys.exit()
ker=ct.WinDLL('kernel32',use_last_error=True)
for r in range(3):
 for t in ([8,1] if r==1 else [1,8]):
  assert ker.SetProcessAffinityMask(ct.c_void_p(-1),0x4 if t==1 else 0x5555)
  for w in (['i4','i8'] if r!=1 else ['i8','i4']):
   _,env=setup(w,'N')
   env.update(OMP_NUM_THREADS=str(t),OMP_THREAD_LIMIT=str(t),OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1')
   for i,m in enumerate(cases):
    for mode in ['product','plan']:
     env['MODE']=mode
     order=[('p2old',mode),('p2new',mode),('p2new','team'+mode)] if t==8 else [('p2old',mode),('p2new',mode)]
     shift=(r+i)%len(order)
     for ver,mode in order[shift:]+order[:shift]:
      env['MODE']=mode
      name=f'{ver}/{w}_{t}_{mode}_{r}_{i}'
      with open(name+'.log','w') as f:
       p=sp.run([str(here/ver/(w+'N.exe')),name+'.csv','1',m],env=env,stdout=f,stderr=sp.STDOUT,timeout=90)
      if p.returncode:raise RuntimeError((name,p.returncode,Path(name+'.log').read_text()[-500:]))
   print(r,t,w,flush=True)
import random
for r in range(6):
 cfg=[(w,i,v,m) for w in ['i4','i8'] for i in range(6) if '_Y' in cases[i] for v,m in [('p2old','tail'),('p2new','tail'),('p2old','pin'),('p2new','pin'),('p2new','resident'),('p2new','bound'),('p2new','park')]]
 random.Random(526+r).shuffle(cfg)
 for w,i,ver,mode in cfg:
  _,env=setup(w,'N')
  env.update(OMP_NUM_THREADS='8',OMP_THREAD_LIMIT='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MODE=mode)
  name=f'{ver}/{w}_8_{mode}_{r}_{i}'
  with open(name+'.log','w') as f:
   p=sp.run([str(here/ver/(w+'N.exe')),name+'.csv','1',cases[i]],env=env,stdout=f,stderr=sp.STDOUT,timeout=90)
  if p.returncode:raise RuntimeError((name,p.returncode,Path(name+'.log').read_text()[-500:]))
 print('tail',r,flush=True)
