from pathlib import Path
import torch,numpy as np,time,sys
from . import history88 as data, proxy84 as p, bridge89 as s, opened80 as dev
from .registry import ar,save,table


def tensors(file,*names):
    z=ar.load(file,ar.get(file.with_suffix(".json"))["sha"])
    return [torch.as_tensor(z[k]) for k in names]


def setup(home):
    for f in sorted((home/"proxy84a").glob("*.json")):
        meta=ar.get(f)
        n,g=meta["panel"],meta["gap"]
        *x,y=p.read(home/"proxy84a",n,g,"cpu")
        a,b=tensors(home/"front87a"/f.with_suffix(".npz").name,"all","features")
        t,=tensors(home/"spectrum86a"/f.with_suffix(".npz").name,"all")
        c,d=tensors(home/"trace88a"/f.with_suffix(".npz").name,"legacy","dc")
        yield n,g,(x,g,c,a,b,t),d[...,18],y


@torch.no_grad()
def run(root,home,slot,total):
    torch.set_num_threads(3)
    start=time.time()
    rows=[]
    assert total==8
    for n,g,args,dc,y in setup(home):
        for clock in ("early","fixed","time"):
            z=data.read(home/"history88a",n,g,slot,clock)
            pred,stats=s.evaluate(*args,z)
            assert pred.isfinite().all() and stats.isfinite().all()
            err,full=dev.ratios(pred+dc[...,None,None],y)
            for i,k in enumerate(s.NAMES):
                rows.append(dict(panel=n,gap=g,clock=clock,slot=slot,arm=k,error=err[i],full=full[i]))
            f=data.path(root,n,g,slot,clock)
            sha=save(f,pred=pred.numpy(),stats=stats.numpy())
            ar.put(f.with_suffix(".json"),dict(sha=sha,labels=s.NAMES,details=s.REPORT))
            if clock=="early":
                print(n,g," ".join("%.5f"%e for e in err[:7]),s.NAMES[err.index(min(err))],round(min(err),5),
                        round(time.time()-start,2),flush=True)
    table(root/f"summary{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,base,slot,num=sys.argv[1:]
    run(Path(job),Path(base),int(slot),int(num))
