"""Create sorted CSR triplets from MATPOWER 8.1 m-files. Never execute MATLAB code."""
import re, numpy as np, scipy.sparse as sp, hashlib, json, os
from pathlib import Path
os.chdir(Path(__file__).parent)
stats=[]
for name in ['case9241pegase','case13659pegase','case_ACTIVSg70k']:
 raw=Path(name+'.m').read_bytes()
 text=re.sub(r'%[^\n]*','',raw.decode('latin1'))
 def table(field):
  t=re.search(r'mpc\.'+field+r'\s*=\s*\[(.*?)\];',text,re.S)[1]
  return np.array([list(map(float,row.split())) for row in t.split(';') if row.strip()])
 bus=table('bus'); branches=table('branch')
 base=float(re.search(r'mpc.baseMVA\s*=\s*([\d.]+)',text)[1])
 n=len(bus); ids={int(v):i for i,v in enumerate(bus[:,0])}
 br=branches[branches[:,10]>0]
 f,t=[np.array([ids[int(v)] for v in br[:,k]]) for k in (0,1)]
 y=1/(br[:,2]+1j*br[:,3]); ytt=y+.5j*br[:,4]
 tap=np.where(br[:,8]!=0,br[:,8],1)*np.exp(1j*np.deg2rad(br[:,9]))
 sh=(bus[:,4]+1j*bus[:,5])/base
 Y=sp.csr_matrix((np.r_[ytt/abs(tap)**2,-y/tap.conj(),-y/tap,ytt,sh],(np.r_[f,f,t,t,np.arange(n)],np.r_[f,t,f,t,np.arange(n)])),shape=(n,n))
 V=bus[:,7]*np.exp(1j*np.deg2rad(bus[:,8]))
 pq=np.where(bus[:,1]==1)[0];p=np.r_[np.where(bus[:,1]==2)[0],pq]
 D=sp.diags(V);U=sp.diags(V/abs(V));I=sp.diags(Y@V)
 da=1j*D@(I-Y@D).conj()
 dm=D@(Y@U).conj()+I.conj()@U
 J=sp.bmat([[da[p][:,p].real,dm[p][:,pq].real],[da[pq][:,p].imag,dm[pq][:,pq].imag]],format='csr')
 # Check reduced AC injection derivative independently.
 dx=np.random.default_rng(44).uniform(-1,1,J.shape[0])
 def injection(h):
  v=abs(V);a=np.angle(V);v[pq]+=h*dx[len(p):];a[p]+=h*dx[:len(p)]
  w=v*np.exp(1j*a);s=w*(Y@w).conj()
  return np.r_[s[p].real,s[pq].imag]
 d=J@dx
 err=np.linalg.norm((injection(1e-5)-injection(-1e-5))/2e-5-d)/np.linalg.norm(d)
 assert err<1e-7,err
 for kind,A in [('Y',Y),('J',J)]:
  A.sum_duplicates();A.eliminate_zeros();A.sort_indices()
  assert np.all(np.isfinite(A.data))
  file=name+'_'+kind+'.bin'
  with open(file,'wb') as g:
   np.array([A.shape[0],A.nnz],'<i4').tofile(g);A.indptr.astype('<i4').tofile(g);A.indices.astype('<i4').tofile(g)
   A.data.astype('<c16' if kind=='Y' else '<f8').tofile(g)
  stats.append(dict(file=file,dim=A.shape[0],nnz=A.nnz,fd_error=err,sha256=hashlib.sha256(raw).hexdigest(),matrix_sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest()))
  print(file,A.shape,A.nnz,err)
Path('matrices.json').write_text(json.dumps(stats,indent=2))
