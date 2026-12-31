"""Assessment of exterior derivatives on earlier developments only."""
import time,sys,csv,numpy as np,torch
from pathlib import Path
from . import dev141 as d,lens142 as m
from .registry import ar,save,table
from .report69 import archive


@torch.no_grad()
def run(root,home,i):
    start=d.b.timecheck()
    rows=[]
    tested=[]
    for p,g,(h,q,a,tr,k),y in d.rows(home,i):
        inp=h,q,g,a,tr,k
        keys,value=m.estimate(*inp)
        torch.testing.assert_close(value[:,:,0],a[:,20:],atol=2.e-12,rtol=1.e-10)
        raw=m.evidence(*inp)
        for v in raw:assert v.isfinite().all()
        # No coupling across histories or queries.
        test=m.evidence(h[:3],q[:3,:1],g,a[:3,:21],tr[:3,:21],k[:3,:21])
        for v,tiny in zip(raw,test):
            torch.testing.assert_close(v[:3,:1],tiny,atol=1.e-8,rtol=2.e-8)
        f=root/f"{p}_{g}_{i}.npz"
        sha=save(f,**{n:v.cpu().numpy()for n,v in zip(("now","info","ctx","scale","drift","y"),(*raw,y))})
        ar.put(f.with_suffix(".json"),dict(identity=[p,g,i],sha=sha))
        cases=d.score(p,g,y,value,keys,i)
        rows.extend(cases)
        print(p,g,round(cases[0]["error"],5),round(min(v["error"]for v in cases),5),round(time.monotonic()-start,2),flush=True)
    table(root/f"slot{i}.csv",rows)
    print("done",i,len(rows),flush=True)


def data(home,p,g,i,device):
    assert p in d.b.TRAIN+d.b.VALID
    f=home/"pivot142a"/f"{p}_{g}_{i}.npz"
    meta=ar.get(f.with_suffix(".json"))
    assert meta["identity"]==[p,g,i]
    z=ar.load(f,meta["sha"])
    return tuple(torch.as_tensor(z[k],device=device)for k in ("now","info","ctx","scale","drift","y"))


def reduce(home,root):
    rows=[]
    for i in range(8):
        with (root/f"slot{i}.csv").open()as h:rows+=list(csv.DictReader(h))
    results=[]
    for name in sorted(set(v["method"]for v in rows)):
        line=[]
        for subset,names in (("sim",d.b.dev.SIM),("public",d.b.dev.REAL),("challenge",d.b.VALID)):
            for g in (14,4):
                v=[float(u["error"])for u in rows if u["panel"]in names and u["gap"]==str(g)and u["method"]==name]
                assert len(v)==len(names)*8
                results.append(dict(method=name,group=subset,gap=g,error=np.mean(v)))
                line.append(round(np.mean(v),5))
        print(name,*line)
    table(root/"details.csv",rows)
    table(root/"averages.csv",results)
    archive(home,root,["details.csv","averages.csv"],"pack142_")


if __name__=="__main__":
    job,home,i=sys.argv[1:]
    if i=="summary":reduce(Path(home),Path(job))
    else:run(Path(job),Path(home),int(i))
