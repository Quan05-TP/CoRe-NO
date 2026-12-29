"""Independent double-precision reconstruction of all companion point scores."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from .verify60 import both
from .registry import ar,TICKS,SLOTS,thefile,table
from .prospect import CHOICE,MODEL,STRATEGY,manifest,EQUATIONS
from .companion import sealed,predictions

SEAL="e4bacd2dd586478d946ac58118171aeb96b6d636644eeb4bfb6a07738ebc5ac9"
SOURCE="report61a"
JOB="check61a"


@torch.no_grad()
def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1
    store=home/JOB
    meta,lock=sealed(home,SEAL)
    panels=manifest(home)
    scores=[]
    for p in EQUATIONS:
        truth=ar.load(thefile(home/"answer61a",p),panels[p]["answer"])
        assignments=ar.load(thefile(home/CHOICE/str(slot),p),lock["tickets"][str(slot)]["files"][p])
        y=torch.as_tensor(truth["y"],device="cuda",dtype=torch.double)
        den=both(y).sum(0)
        for j,tick in enumerate(TICKS):
            rules=torch.as_tensor(assignments["picks"][j],device="cuda",dtype=torch.long)
            mask=torch.nn.functional.one_hot(rules,6).double()
            pred,tag=predictions(home,slot,tick,p,meta)
            all_err=[]
            for name in MODEL:
                f=torch.as_tensor(pred[name],device="cuda",dtype=torch.double)
                all_err.append(both(y[:,None]-f))
            e=torch.stack(all_err,1)
            costs=torch.einsum("bmae,bsa->mse",e,mask)/den
            uni=e[:,0].sum((0,1))/6./den
            same=mask[:,0].sum(0)@e[:,0].mean(0)/den
            best=e[:,0].amin(1).sum(0)/den
            ext=torch.stack([uni,same,best])
            scores.append(torch.cat((costs.flatten(0,1),ext)).cpu().numpy())
            print("complete",slot,p,tick,flush=True)
    f=store/f"direct{slot}.npz"
    h=ar.pack(f,values=np.stack(scores).reshape(4,2,-1,2))
    ar.put(f.with_suffix(".json"),dict(seal=SEAL,sha=h))
    print("end",slot,flush=True)


def compare(home):
    out=home/JOB
    data=[]
    for k in SLOTS:
        file=out/f"direct{k}.npz"
        meta=ar.get(file.with_suffix(".json"))
        assert meta["seal"]==SEAL
        data.append(ar.load(file,meta["sha"])["values"])
    score=np.stack(data).mean(0)
    scores=np.concatenate([score,score.mean(0,keepdims=True),score[1:].mean(0,keepdims=True)])
    labels=tuple(a+"+"+b for a in MODEL for b in STRATEGY)+("Uniform","Matched","Hindsight")
    panels=EQUATIONS+("Four","New")
    index={k:i for i,k in enumerate(labels)}
    by={}
    with (home/SOURCE/"ranks.csv").open(newline="")as f:
        for row in csv.DictReader(f):
            v=row["view"]
            k=row["method"]
            if v in ("back","replication"):k+="+Back"
            if v=="paid":k+="+MinUpper"
            if v=="decision" and k in STRATEGY:k="Boundary+"+k
            target=np.array([float(row[m])for m in ("center","full")])
            val=scores[panels.index(row["panel"]),TICKS.index(row["clock"]),index[k]]
            diff=float(abs(val-target).max())
            assert diff<1.e-10,(v,k,target,val)
            by.setdefault(v,[]).append(diff)
    assert sum(map(len,by.values()))==len(panels)*len(TICKS)*(3*len(MODEL)+44+2*len(MODEL)*len(STRATEGY))
    summary=[dict(view=k,rows=len(x),maximum=max(x),seal=SEAL)for k,x in sorted(by.items())]
    table(out/"confirmation.csv",summary)
    print("verified",sum(map(len,by.values())),max(max(x)for x in by.values()),
          ar.stamp(out/"confirmation.csv"),flush=True)


if __name__=="__main__":
    name,slot,home=sys.argv[1:]
    if name=="compare":compare(Path(home))
    else:
        assert name==JOB
        run(Path(home),int(slot))
