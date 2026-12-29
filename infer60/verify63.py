"""Second implementation of the complete, independently indexed loss grid."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from .ledger63 import (ar,sealed,split,PANELS,MODEL,STRATEGY,EXPANDED,TICKS,SLOTS,table,
                       thefile,CHOICE,REPORT,COUNTS)
from .verify60 import both
from .forecast63 import frames

JOB="check63a"


def scales(home,p,reg):
    a=ar.load(thefile(home/"pilot63a",p),reg[p]["pilot"])["v"].astype("d")
    b=ar.load(thefile(home/"extra63a",p),reg[p]["extra"])["v"].astype("d")
    l=np.maximum(np.max(abs(a),1,keepdims=True),np.max(abs(b),2))
    pow2=np.floor(np.log2(np.where(l>0.,l,1.)))+1.
    out=np.where(l>0.,2.**pow2,1.)[:,:,None]
    assert ((l==0.)|((l<out[:,:,0])&(l>=.5*out[:,:,0]))).all()
    return np.ascontiguousarray(out)


@torch.no_grad()
def run(home,dest,slot,key):
    configure()
    assert torch.cuda.device_count()==1
    doc,orders=sealed(home,key)
    reg=split(home)
    scores=[]
    def tensor(a):return torch.tensor(a,dtype=torch.double,device="cuda")
    for p in PANELS:
        scale=scales(home,p,reg)
        assert ar.sha(scale.tobytes())==doc["units"][p]
        y=tensor(ar.load(thefile(home/"answer63a",p),reg[p]["answer"])["y"])
        den=both(y).sum(0)
        f=orders["tickets"][str(slot)]["files"][p]
        picks=ar.load(thefile(home/CHOICE/str(slot),p),f)["picks"]
        for j,tick in enumerate(TICKS):
            q=torch.tensor(picks[j],device="cuda",dtype=torch.long)
            assignment=torch.nn.functional.one_hot(q,6).double()
            pred,_=frames(home,p,slot,tick,doc)
            grid=[]
            for name in MODEL:
                value=tensor(pred[name]*scale)
                errs=both(y[:,None]-value)
                grid.append(torch.einsum("bra,bac->rc",assignment,errs)/den)
                if name==MODEL[0]:
                    same=assignment[:,0].sum(0)@errs.mean(0)/den
                    uniform=errs.mean(1).sum(0)/den
                    best=errs.amin(1).sum(0)/den
                    auxiliaries=torch.stack((uniform,same,best))
            terms=torch.cat([torch.stack(grid).flatten(0,1),auxiliaries])
            scores.append(terms.cpu().numpy())
            print("complete",slot,p,tick,flush=True)
    data=np.stack(scores).reshape(len(PANELS),2,-1,2)
    f=dest/f"direct{slot}.npz"
    h=ar.pack(f,values=data)
    ar.put(f.with_suffix(".json"),dict(seal=key,sha=h,rows=len(data)))
    print("end",slot,flush=True)


def compare(home,key):
    folder=home/JOB
    xs=[]
    for slot in SLOTS:
        f=folder/f"direct{slot}.npz"
        d=ar.get(f.with_suffix(".json"))
        assert d["seal"]==key
        xs.append(ar.load(f,d["sha"])["values"])
    values=np.mean(xs,0)
    panels=list(PANELS)+["Boiling","Focal","Related","Four"]
    heat=(values[1]+values[2]+values[3])/3.
    both_focal=(values[0]+heat)*.5
    extra=(values[4]+values[5])*.5
    data=np.concatenate([values,np.stack([heat,both_focal,extra,(both_focal+extra)*.5])])
    labels=[a+"+"+b for a in MODEL for b in STRATEGY]+list(EXPANDED[-3:])
    idx={k:i for i,k in enumerate(labels)}
    rows={}
    with (home/REPORT/"ranks.csv").open(newline="")as f:
        for row in csv.DictReader(f):
            v=row["view"]
            k=row["method"]
            if v=="decision":
                if k in STRATEGY:k=MODEL[0]+"+"+k
            elif v!="joint":
                k=k+"+"+(STRATEGY[0] if v=="paid"else v)
            score=data[panels.index(row["panel"]),TICKS.index(row["clock"]),idx[k]]
            official=np.array([float(row[k])for k in ("center","full")])
            diff=float(abs(score-official).max())
            assert np.allclose(score,official,rtol=2.e-10,atol=1.e-11),(v,k,score,official)
            rows.setdefault(v,[]).append(diff)
    assert sum(map(len,rows.values()))==len(panels)*2*(len(MODEL)*7+len(EXPANDED)+len(MODEL)*len(STRATEGY))
    info=[dict(view=k,rows=len(v),maximum=max(v),seal=key)for k,v in sorted(rows.items())]
    table(folder/"confirmation.csv",info)
    print("verified",sum(map(len,rows.values())),max(max(x)for x in rows.values()),
          ar.stamp(folder/"confirmation.csv"),flush=True)


if __name__=="__main__":
    job,i,home,seal=sys.argv[1:]
    if job=="compare":compare(Path(home),seal)
    else:
        assert job==JOB
        run(Path(home),Path(job),int(i),seal)
