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
 args=['g++',*inc,'-std=gnu++20','-O3','-DNEW_CODE' if ver=='after4' else '-DBASE','-I'+str(root/'sparse_blas/src'),'-lpsapi','-DNDEBUG','-fopenmp',str(here/'opt.cpp'),'-o',str(exe),'-Wl,--start-group',*libs,'-Wl,--end-group','-lpsapi']
 p=sp.run(args,env=env,cwd=d,capture_output=True,text=True)
 if p.returncode:
  (here/'error.log').write_text(str(args)+'\n'+p.stderr)
  print(w,b,p.stderr[:950]);sys.exit(1)
 print('built',exe.name,flush=True)

import shutil,ctypes as ct
pairs=list(itertools.product(['i4','i8'],'NGA'))
if sys.argv[1]!='run':
 ver=sys.argv[1];Path(ver).mkdir(exist_ok=True)
 d,_=setup('i8','A')
 shutil.copy2(d/'bin/libmatx_sparse_blas.dll',Path(ver)/'libmatx_sparse_blas.dll')
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(3) as pool:list(pool.map(lambda args:build(*args),pairs))
 sys.exit()
ker=ct.WinDLL('kernel32',use_last_error=True)
ker.SetProcessAffinityMask.argtypes=[ct.c_void_p,ct.c_size_t]
for r in range(3):
 for t in ([8,1] if r==1 else [1,8]):
  if not ker.SetProcessAffinityMask(ct.c_void_p(-1),0x4 if t==1 else 0x5555):raise ct.WinError(ct.get_last_error())
  for w,b in itertools.product(['i4','i8'],'NGAP'):
   exe=w+('N' if b=='P' else b)
   _,env=setup(w,exe[-1])
   env.update(OMP_NUM_THREADS=str(t),OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',AOCLSPARSE_NUM_THREADS=str(t),OMP_THREAD_LIMIT=str(t))
   if b=='P':env['ONLY_PLAN']='1'
   for i,m in enumerate(cases):
    for ver in (['before4','after4'] if (r+i)%2==0 else ['after4','before4']):
     name=ver+'/'+w+b+str(t)+str(r)+str(i)
     with open(name+'.log','w') as f:
      p=sp.run([str(here/ver/(exe+'.exe')),name+'.csv','5',m],env=env,stdout=f,stderr=sp.STDOUT,timeout=90)
     if p.returncode:print(name,p.returncode,Path(name+'.log').read_text()[-500:]);sys.exit(1)
   print(r,t,w,b,flush=True)
