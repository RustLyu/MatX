"""Interleave the three policies on the 70k Ybus under one affinity mask."""
from pathlib import Path
import csv, os, itertools, ctypes, subprocess, statistics
os.chdir(Path(__file__).resolve().parent)
os.environ["PATH"] = r'C:\msys64\ucrt64\bin;' + os.environ["PATH"]
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1), 0x5555):
    raise ctypes.WinError()
folder = Path("ptwo_pairs")
folder.mkdir(exist_ok=True)
variants = {"old": ("p2old","tail"), "auto": ("p2new","tail"), "bound": ("p2new","bound")}
samples = {}
def stats(a):
    q=statistics.quantiles(a,n=100,method="inclusive")
    return [len(a),statistics.median(a),q[94],q[98],max(a),sum(t>1000 for t in a)]
with open("ptwo_paired.csv","w",newline="") as fout:
    writer=csv.writer(fout)
    writer.writerow(["width","policy","op","round","calls","p50_us","p95_us","p99_us","max_us","over1ms"])
    for r,order in enumerate(list(itertools.permutations(variants))*2):
        for w in (["i4","i8"] if r%2==0 else ["i8","i4"]):
            for policy in order:
                v,mode=variants[policy]
                env=dict(os.environ,OMP_NUM_THREADS="8",OMP_THREAD_LIMIT="8",OMP_DYNAMIC="FALSE",OPENBLAS_NUM_THREADS="1",MODE=mode)
                path=folder/f"{w}_{r}_{policy}.csv"
                subprocess.run([str(Path(v)/(w+"N.exe")),str(path),"1","case_ACTIVSg70k_Y.bin"],env=env,check=True,timeout=90)
                with path.open() as f: rows=list(csv.reader(f))[1:]
                for op,count in [("hot",301),("gap",11)]:
                    a=[float(x[2]) for x in rows if x[0]==op]
                    assert len(a)==count
                    samples.setdefault((w,policy,op),[]).extend(a)
                    writer.writerow([w,policy,op,r,*stats(a)])
    for key,a in samples.items():
        writer.writerow([*key,"all",*stats(a)])
        print(*key,*[round(x,2) for x in stats(a)])
