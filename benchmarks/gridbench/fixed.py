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
 if b=='G':inc+=['-I'+str(d.parent/'deps/suitesparse/include/suitesparse')]
 if b=='A':
  inc+=['-DCHECK_AOCL','-I'+str(d/'sparse_blas/aocl-headers')]
  if w=='i8':inc.append('-Daoclsparse_ILP64');libs.append('sparse_blas/libmatx_aocl_sparse_i8.a')
 exe=here/('fixed'+w+b+('check' if probe else '')+'.exe')
 args=['g++',*inc,'-std=gnu++20','-O3','-DB'+b,'-DNDEBUG','-fopenmp',str(here/'fixed.cpp'),'-o',str(exe),'-Wl,--start-group',*libs,'-Wl,--end-group']
 p=sp.run(args,env=env,cwd=d,capture_output=True,text=True,errors='replace')
 if p.returncode:
  (here/'error.log').write_text(str(args)+'\n'+p.stderr)
  print(w,b,p.stderr[:950]);sys.exit(1)
 print('built',exe.name,flush=True)
def run(w,b,threads,samples,matrices,probe=False,prefix=''):
 d,env=setup(w,b)
 env.update(OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',AOCLSPARSE_NUM_THREADS=str(threads),OMP_THREAD_LIMIT=str(threads))
 name='fixed'+w+b+('check' if probe else '')
 log=prefix+name+str(threads)
 # Restrict only this launcher and its children, never system-wide settings.
 import ctypes as ct
 ker=ct.WinDLL('kernel32',use_last_error=True)
 ker.SetProcessAffinityMask.argtypes=[ct.c_void_p,ct.c_size_t]
 if not ker.SetProcessAffinityMask(ct.c_void_p(-1),0x4 if threads==1 else 0x5555):raise ct.WinError(ct.get_last_error())
 start=time.monotonic()
 with open(log+'.log','w') as f:
  p=sp.run([str(here/(name+'.exe')),log+'.csv',str(samples),*matrices],env=env,stdout=f,stderr=sp.STDOUT,timeout=360)
 print(log,round(time.monotonic()-start,2),p.returncode,flush=True)
 if p.returncode:print(Path(log+'.log').read_text()[-450:]);sys.exit(1)
pairs=list(itertools.product(['i4','i8'],'NGA'))
if sys.argv[1]=='build':
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(4) as pool:list(pool.map(lambda args:build(*args),pairs))

if sys.argv[1]=='quick':
 for w,b in pairs:run(w,b,1,2,['case9241pegase_Y.bin','case9241pegase_J.bin'],prefix='pilot')
if sys.argv[1]=='run':

 for r in range(3):
  for t in ([1,8] if r!=1 else [8,1]):
   for i in range(3):
    for w in (['i4','i8'] if (r+i)%2==0 else ['i8','i4']):
     b='NGA'[(r+i)%3]
     run(w,b,t,7,cases[r:]+cases[:r],prefix='fixR'+str(r))
