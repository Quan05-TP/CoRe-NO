"""Independent direct reconstruction of paired point scores.

No imports from the reduction or bootstrap implementation. Include the
joint competitor grid with all six potential purchases replayed from files.
Run on each GPU once after the registered forecasts are released.
"""
from pathlib import Path
import sys,csv
import numpy as np
import torch
from reach53.budget import configure
from .registry import (sealed,ar,table,TICKS,READERS,CHOICES,LINEAR,PRIMARY,MAIN,STEMS,
    PRED,ORD,OBS,SUMMARY,PANELS,COSTS,valid,NAMES,SEEDS)

KEY="aff2dd446052723bcb94848d84a316a9a5eb02b92b2b0301243483d74ef8e663"


def magnitude(x):
    return torch.linalg.vector_norm(x,dim=-1)*.25


def both(x):
    # Direct projection by matrix multiplication, independently of reduce.center.
    eye=torch.eye(16,device=x.device,dtype=x.dtype)
    return torch.stack((magnitude(x@(eye-1./16.)),magnitude(x)),-1)


@torch.no_grad()
def run(home,folder,slot):
    configure()
    assert torch.cuda.device_count()==1
    forecast,locked=sealed(home,KEY)
    docs=valid(home,forecast["split"])
    selected=[
        ("Resolve","Tangent"),("NoAnchor","Back"),("NoAnchor","Tangent"),
        ("Resolve","Back"),("Gradient","Back"),("Gradient","Tangent"),
        ("NoRay","Back"),("NoGenerator","Back"),("AKR","Back"),("Trace","Back"),
        ("NoReject","Back"),("NoAnchor","Even")]
    def tensor(q):
        return torch.as_tensor(q,device="cuda",dtype=torch.float64)
    stats=[]
    for panel in PANELS:
        q=docs[panel]
        g=q["gaps"].index(8 if panel=="Maxwell"else 14)
        target=ar.load(home/"answer60a"/(panel+".npz"),q["answer"])
        y=tensor(target["y"])
        truth=both(y)
        den=truth.sum(0)
        mask=torch.arange(len(y),device="cuda")
        n=16 if panel=="Maxwell"else 128
        def grouped(u):return u.view(n,len(y)//n,*u.shape[1:]).sum(dim=1)
        for tick in TICKS:
            z=locked["schedule"][tick+str(slot)]
            c=ar.load(home/ORD/tick/str(slot)/(panel+".npz"),z["files"][panel])
            picks=torch.tensor(c["choice"][g],dtype=torch.long,device="cuda")
            assert picks.shape==(len(y),len(CHOICES))
            choices=torch.nn.functional.one_hot(picks,6).double()
            def score(name):
                idx=f"ref/{name}"if name in LINEAR else f"{slot}/{tick}/{name}"
                loc=home/PRED/"analytic" if name in LINEAR else home/PRED/tick/str(slot)
                pred=ar.load(loc/name/(panel+".npz"),forecast["inventory"][idx+"/"+panel])
                errs=both(tensor(pred["pred"][g])-y[:,None])
                # Reconstruct the entire joint score as a contraction.
                result=torch.einsum("bja,bak->jk",choices,errs)
                return result,errs
            all_scores=[]
            retained={}
            for reader in READERS:
                result,e=score(reader)
                all_scores.append(result)
                if reader in {a for a,b in selected}:retained[reader]=e
            costs=torch.stack(all_scores)/den
            paid=retained[PRIMARY]
            # Draws at observed frequencies are expectations over independent
            # purchases. Hindsight separately minimizes the two losses.
            same=(choices[:,0].sum(0)@paid.mean(0))/den
            uniform=paid.sum((0,1))/6./den
            perfect=paid.min(1).values.sum(0)/den
            result=torch.cat((costs[0],torch.stack([uniform,same,perfect])))
            cluster=torch.stack([grouped(retained[a][mask,picks[:,CHOICES.index(b)]])
                                 for a,b in selected],1)
            outfile=folder/f"v_{tick}_{panel}_{slot}.npz"
            h=ar.pack(outfile,grid=costs.cpu().numpy(),choice=result.cpu().numpy(),
                      terms=cluster.cpu().numpy(),den=grouped(truth).cpu().numpy())
            stats.append(dict(slot=slot,tick=tick,panel=panel,sha=h))
            print("complete",slot,panel,tick,flush=True)
    ar.put(folder/f"v{slot}.json",dict(selected=selected,stats=stats,seal=KEY))
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
