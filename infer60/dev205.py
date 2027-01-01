"""H205. Learn about spectral mismatch on separate generated development data."""
from pathlib import Path
import torch,numpy as np,sys
from . import predict201 as p,predict203 as g,simulate204 as d,base194 as base
from . import report150 as report
from .registry import ar,table,save
from .report69 import archive
SOURCE="sim204a"


def get(home,i):
    path=home/SOURCE/(d.CASES[i]+".npz")
    tag=ar.get(path.with_suffix(".json"))
    assert tag["panel"]==d.CASES[i] and tag["seed"]==d.DEV and tag["count"]==48
    a=ar.load(path,tag["sha"])
    return tuple(torch.as_tensor(a[k],device="cuda") for k in ("h","q","y","age"))


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    tick=lambda:p.b.clock("cuda")
    h,q,y,ages=get(home,i)
    rows=[]
    for name,method,names in (("nonlinear",lambda f:p.safe(p.engine.solve,h,q,128,f),p.engine.VIEW),
                           ("analytic",lambda f:g.safe(h,q,128,f),g.NAMES),
                           ("frozen",lambda f:p.prev.safe(h,q,f,0),p.OLD.NAMES)):
        err=[]
        start=tick()
        z,*parts,flag=method(err)
        sec=tick()-start
        save(root/f"{name}{i}.npz",pred=z.cpu().numpy(),valid=flag.cpu().numpy(),
             **{("info"if len(parts)==1 else ("narrow","wide","weight")[j]):v.cpu().numpy()for j,v in enumerate(parts)})
        stats=base.metrics(z,y,names,d.CASES[i])
        for v in stats:v.update(method_group=name,fail=len(err),seconds=sec)
        rows.extend(stats)
        print(name,d.CASES[i],round(stats[0]["shape"],6),min((t["shape"],t["method"])for t in stats),flush=True)
    table(root/f"rows{i}.csv",rows)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for j in range(8)for v in report.read(root/f"rows{j}.csv")]
    for k in d.CASES:
        a=[v for v in rows if v["panel"]==k]
        print(k,*(round(float(v["shape"]),5)for v in a if v["method"]in ("Moving","Coupled185","Symbol1_Full")),
              min((float(t["shape"]),t["method"])for t in a))
    table(root/"stats.csv",rows)
    archive(home,root,["stats.csv"],"pack205_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
