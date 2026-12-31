"""Read-only development and challenge data. Reject the prospective split."""
from pathlib import Path
import time,torch,numpy as np,sys
from . import batch141 as b,resolve_dev88 as d,inputs83 as x
from .registry import ar,table,save
from .design80 import ctr,rms


def rows(home,i,device="cuda",choose=None):
    for p,_,g,h,q,y in b.orig.studies(home,device=device,choose=choose):
        assert p in b.TRAIN+b.VALID and p not in b.PARTS
        prior=b.frozen.read(home/"prior119a",p,g,i)
        old,=d.tensors(home/"trace88a"/f"{p}{g}.npz","legacy")
        recent,=d.tensors(home/"spectral102a"/f"{p}{g}.npz","pred")
        traces,bank=map(lambda z:ctr(z.to(device).double()),(old,recent))
        assert bank.shape[2]==len(b.kr.NAMES)
        assert traces.shape[2]==len(b.CLASSES)
        assert bank.shape[1]==traces.shape[1]==q.size(1)+20
        yield p,g,(h,q,prior.to(device),traces,bank),ctr(y.double())


def library(h,q,g,prior,traces,bank):
    return ctr(torch.cat((prior[:,:,None],traces,bank),2))


def score(p,g,y,pred,names,key):
    y=ctr(y)
    diff=rms(ctr(pred)-y[:,:,None]).sum((0,1))
    assert diff.shape==(len(names),)
    errs=(diff/rms(y).sum()).tolist()
    return [dict(panel=p,gap=g,slot=key,method=n,error=r)for n,r in zip(names,errs)]


def check(root,home,i):
    t=b.timecheck()
    rec=[]
    for p,g,(h,q,prior,traces,bank),y in rows(home,i):
        values=library(h,q,g,prior,traces,bank)
        names=("H53",)+b.CLASSES+tuple("K"+k for k in b.kr.NAMES)
        data=score(p,g,y,values[:,20:],names,i)
        rec.extend(data)
        if p in ("Scatter","Elastic","Thermal","Arena","Vortex","Drop"):
            print(p,g,len(h),y.size(1),data[0]["error"],min(d["error"]for d in data),flush=True)
    table(root/f"slot{i}.csv",rec)
    print("done",i,len(rec),time.monotonic()-t,flush=True)


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    check(Path(root),Path(home),int(i))
