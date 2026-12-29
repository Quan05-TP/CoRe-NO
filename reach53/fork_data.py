"""Public histories, separate purchased records, independent reference changes."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
from pathlib import Path
import sys,itertools
from .cut_data import assemble,thermal,metadata,fetch,previous,inventory,A
from .fork_plan import PANELS,UNITS
from .archive import pack,get

COUNTS=(100,100,48,70)
WINDOWS=(900,900,3456,420)
CASES=tuple(itertools.product((32000,58000,90000,124000,172000,208000),(1.05,1.85,2.75,3.25),range(2)))


def sources():
    for f,ids in inventory():
        if f.panel=="Jump":
            for name,kind,j in [("Wave","discontinuous",17),("Scatter","inclusions",32)]:
                yield name,replace(f,index=j,url=A.url(kind,j,"valid")),range(100)
        if f.panel=="Thermal":yield "Thermal",f,range(36,38)


def collect(root,mode,workers=7):
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        if mode=="header":
            jobs={pool.submit(metadata,root,n,f,ids):(n,f.index) for n,f,ids in sources()}
        else:
            assert mode=="public"
            jobs={pool.submit(fetch,root,n,f,j,first_thermal=36):(n,f.index,j)
                  for n,f,ids in sources()for j in ids}
        for i,t in enumerate(as_completed(jobs)):
            try:t.result()
            except Exception as e:
                failed.append(jobs[t])
                print("failed",jobs[t],type(e).__name__,str(e)[:120],flush=True)
            if (i+1)%25==0:print("complete",i+1,len(jobs),flush=True)
    print(mode,"finished",len(jobs)-len(failed),len(failed),flush=True)
    if failed:raise RuntimeError(failed[:5])


def split(folder,name,d):
    x=d.pop("x")
    a=pack(folder/(name+"Public.npz"),x=x[:,[2,4]],**d)
    b=pack(folder/(name+"Options.npz"),options=x[:,[3,0]])
    return a,dict(options=b)


def join(root):
    old=previous(root.parent.parent)
    for study,n in (("cut","Wave"),("witness","Wave"),("cut","Thermal")):
        z=get(root.parent/study/"panels"/(n+"Sources.json"))
        old[n].update(q["proof"]["initial"]for q in z)
    old["Scatter"]=old["Wave"]
    assemble(root,PANELS,COUNTS,UNITS,WINDOWS,old,split)
    h=[]
    for n in ("Wave","Scatter"):
        z=get(root/"panels"/(n+"Sources.json"))
        h.extend(q["proof"]["initial"] for q in z)
    print("all pressure starts",len(set(h)),len(h),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="thermal":thermal(root,table=CASES,start_seed=9631139,stride=1913)
    elif mode=="assemble":join(root)
    else:collect(root,mode)
