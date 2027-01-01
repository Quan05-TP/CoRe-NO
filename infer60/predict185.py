"""H185. Freeze all outputs before opening the first-shard response files."""
import sys,torch,numpy as np
from pathlib import Path
from . import predict178 as p,engine183 as n,engine184 as w
from .registry import ar,table,save
from .report69 import archive
from .design80 import ctr,rms
LOCK="57b4299e9cc30f30cc3ed5d831c19d987b621e889c70276addea08e0dea54768"
D=p.data
STAGE="pred185a"
PRIMARY="Coupled185"
OLD=tuple("Narrow_"+k for k in n.VIEW)
WIDE=tuple("Wide_"+k for k in w.VIEW)
EXTRA=(PRIMARY,"Mean185","Reverse185","NoAdapt185","Prior185","Skip185","Sign185","Cross185","Simple185","Constant185")
NAMES=EXTRA+OLD+WIDE
assert n.VIEW==w.VIEW and n.INFO==w.INFO
assert len(set(NAMES))==len(NAMES)


def frozen(home):
    path=home/p.STAGE/"sealed.json"
    assert ar.stamp(path)==LOCK
    doc=ar.get(path)
    assert doc["control"]==p.LOCK and doc["history"]==D.KEY and doc["method"]==p.PRIMARY
    assert doc["prior"]==p.frozen(home)["names"] and tuple(doc["extra"])==p.NEW
    return doc


def combine(a,t,b,u):
    read=lambda x,k:x[:,:,n.VIEW.index(k)]
    dt=lambda x,k:x[:,:,n.INFO.index(k)]
    # Minimum discrepancy is evaluated on paid measurements, independently
    # of the other simultaneous request and of any response scores.
    def cost(z):
        return (dt(z,"hold")+dt(z,"query")+.25*(dt(z,"pair")+dt(z,"pilot"))).clamp_min(1.e-7)
    r=cost(t)
    s=cost(u)
    choose=lambda x,y,q:ctr(x+(y-x)*q[...,None])
    # Priors were fixed on the opened H173 development suite. The inferred
    # winner at each width comes from the early exterior data alone.
    def branch(x,h):
        family=dt(h,"family")
        prob=torch.full_like(family,.5)
        prob[family==1]=.7
        prob[family==3]=.2
        response=choose(read(x,"Response"),read(x,"EqualRaw"),.60*(family==2).double())
        return response,prob
    left,v=branch(a,t)
    right,w0=branch(b,u)
    prior=.5*(v+w0)
    confidence=(1.+(s/r).pow(2.)*(1.-prior)/prior).reciprocal()
    primary=choose(left,right,confidence)
    simple=choose(read(a,"Response"),read(b,"Response"),(1.+(s/r).pow(2.)).reciprocal())
    const=choose(left,right,prior)
    rev=choose(left,right,1.-confidence)
    mean=.5*(left+right)
    fixed=choose(read(a,"Joint"),read(b,"Joint"),confidence)
    base=choose(read(a,"Base"),read(b,"Base"),confidence)
    raw=choose(read(a,"Naive"),read(b,"Naive"),confidence)
    cross=choose(read(a,"CvRisk"),read(b,"CvRisk"),confidence)
    y=torch.stack((primary,mean,rev,fixed,raw,base,-primary,cross,simple,const),2)
    return ctr(torch.cat([y,a,b],2)),confidence


def file(root,i,k):return root/f"fit_{i}_{k}.npz"


@torch.no_grad()
def run(root,home,i):
    frozen(home)
    tick=lambda:p.f.b.clock("cuda")
    start=p.f.b.timecheck()
    for k in ("Heat","Reaction","Navier","Burgers"):
        path=file(root,i,k)
        if path.with_suffix(".json").exists():continue
        h,q=D.get(home,k,14)
        h=h[i::8].contiguous()
        q=q[i::8].contiguous()
        a0=tick()
        a,t=n.solve(h,q)
        a1=tick()
        b,u=w.solve(h,q)
        a2=tick()
        pred,weight=combine(a,t,b,u)
        end=tick()
        assert pred.shape==(75,2,len(NAMES),16) and pred.isfinite().all()
        sha=save(path,pred=pred.cpu().numpy(),t=t.cpu().numpy(),u=u.cpu().numpy(),weight=weight.cpu().numpy())
        ar.put(path.with_suffix(".json"),dict(sha=sha,slot=i,panel=k,lock=LOCK,methods=NAMES,
               diagnostic=n.INFO,times=dict(narrow=a1-a0,wide=a2-a1,output=end-a2)))
        print(k,i,round(a1-a0,3),round(a2-a1,3),round(end-start,3),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    frozen(home)
    records={}
    costs=[]
    for k in D.PARTS:
        for i in range(8):
            path=file(root,i,k)
            meta=path.with_suffix(".json")
            z=ar.get(meta)
            assert z["sha"]==ar.stamp(path)and z["slot"]==i and z["panel"]==k and z["lock"]==LOCK
            assert tuple(z["methods"])==NAMES and tuple(z["diagnostic"])==n.INFO
            costs.append(dict(panel=k,worker=i,**z["times"]))
            records[path.name]=dict(sha=z["sha"],metadata=ar.stamp(meta))
    assert len(records)==32
    table(root/"times.csv",costs)
    ar.put(root/"sealed.json",dict(old=LOCK,new=NAMES,history=D.KEY,method=PRIMARY,
         files=records,times=ar.stamp(root/"times.csv")))
    print(len(NAMES)+398,"sealed",ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["sealed.json","times.csv"],"pack185_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(path))
    else:run(Path(folder),Path(path),int(i))
