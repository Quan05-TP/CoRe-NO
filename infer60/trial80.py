"""Exploratory head-to-head on the opened records and signed propagation probes."""
from pathlib import Path
import torch,sys,time,numpy as np
from . import flow80 as f,opened80 as old,cov79 as cv,layout74 as l
from .registry import ar,table
from .opened80 import norm,ctr

D=torch.double
KEYS=("Signed","Even","Reverse","NoCross")
NAMES=tuple(k+a+str(j)for k in KEYS for a in ("H","L")for j in range(3))
CONTROL=("Pure79","IsoH79","Now79","Hist79")


def compare(h,q,g,it):
    past=old.ctr(l.gather(h,g)[1])
    field,hold,score,v=f.crossfit(h,q,g,it)
    assert all(t.isfinite().all()for t in (field,hold,score,v))
    errors=norm(hold.flatten(2,-2)-past[:,:,None,:]).sum(1)
    gate=(-16.*(errors+.03*norm(past).sum(1,True)+1.e-60).log()).softmax(-1)
    out=field.flatten(2,-2)
    mixed=(out*gate[:,None,:,None]).sum(-2)
    return torch.cat((out,mixed[:,:,None]),-2),score


@torch.no_grad()
def run(dest,home,limit,device="cpu",steps=(10,32)):
    start=time.time()
    out=[]
    for p,d,g,h,q,y in old.studies(home,(14,),device,limit):
        for it in steps:
            votes=[compare(u,v,g,it)for u,v in zip(h.split(12),q.split(12))]
            z=torch.cat([v[0]for v in votes])
            b=cv.bank(g,h.device)
            pure=torch.cat([b.predict(0,v,b.support(u).mean(1,True))
                            for u,v in zip(h.split(12),q.split(12))])
            z=torch.cat((z,pure),-2)
            e=old.ratios(z,y,True)
            labels=NAMES+("Mix",)+CONTROL
            assert len(e)==len(labels)
            for name,value in zip(labels,e):
                out.append(dict(panel=p,gap=g,iterations=it,method=name,error=value))
            vals=lambda a:round(a,5)
            print(p,len(y),it,labels[np.argmin(e)],*[vals(a)for a in (min(e),*e[::6][:4],e[-5],e[-4])],
                  round(time.time()-start,2),flush=True)
    table(dest/"dev.csv",out)
    print("end",flush=True)


if __name__=="__main__":
    dest,path,n,device=sys.argv[1:]
    torch.set_num_threads(4 if device=="cpu"else 1)
    run(Path(dest),Path(path),int(n)or None,device)
