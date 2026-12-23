"""Fresh development-independent forcing conditions in a known Dedalus system."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json
from pathlib import Path
from ..h16 import dedalus
from ..h15.ranges import write

SHARDS=tuple(range(160,200))
def collect(root,curator,workers):
    out=root/"forced"
    names=dedalus.inventory(curator)
    write(out/"index/dedalus.json",names)
    seen=set()
    for split,n in (("train",200),("test",40)):
        for j in range(n):
            p=f"index/{split}/dedalus{j}.json"
            a=json.loads((curator/p).read_bytes())
            for q in a:
                key=tuple(q["p"])
                if key in seen:raise ValueError("driver overlap")
                seen.add(key)
            if split=="train"and j in SHARDS:
                if (curator/"proof/train"/f"therm{j:02}.json").exists():raise ValueError("prior response")
                write(out/p,a)
    if len(seen)!=1200:raise ValueError("driver count")
    bad=[]
    with ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(dedalus.extract,out,names,"train",i):i for i in SHARDS}
        for n,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as e:
                bad.append(jobs[f])
                print(jobs[f],str(e)[:115],flush=True)
            print("forcing",n+1,len(bad),flush=True)
    if bad:raise ValueError(bad)

if __name__=="__main__":collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
