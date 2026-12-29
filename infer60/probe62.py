"""Known old panels and constructed pairs, separate from the transfer tests."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure,purge
from .ledger62 import TICKS,table,ar,PRIMARY,POLICY,SLOTS
from .diagnostic import (N,CASES,HISTORY,TAGS,WORLDS,GAPS,LINEAR,load_worlds,
                        pair_record,centered,norm)
from .forecast62 import reader
from .acquire62 import get
from .orders62 import purchase

PROBES="probe62a"
SUB=(PRIMARY,"WithoutCheck","OnlyBase","OnlyLaw","ExactH53","Independent",
     "Gradient","OneSweep","NoAtom","SelfScale","Resolve","NoAnchor")
ACTS=("Regret","Neutral","NoPair","NoTime","Tangent","Win","Back","Even","Old")


def history(p,g,tick,slot,method,y,f,plans):
    at=np.arange(len(y))
    u=norm(centered(y)).sum()
    v=norm(y).sum()
    err=f-y[:,None]
    loss=norm(centered(err))
    full=norm(err)
    for name,choice in plans.items():
        freq=np.bincount(choice,minlength=N)/len(choice)
        yield dict(panel=p,gap=g,clock=tick,seed=slot,method=method,policy=name,
                   risk=loss[at,choice].sum()/u,full=full[at,choice].sum()/v,
                   matched=loss.sum(0)@freq/u,best_fixed=loss.sum(0).min()/u,
                   oracle=loss.min(1).sum()/u)


@torch.no_grad()
def run(home,folder,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    worlds=load_worlds(home)
    directory=home/"analyticProof60a"
    from .ambiguity_policy import CANDIDATES
    from reach53.aperture import NAMES
    pair=[]
    old=[]
    for tick in TICKS:
        models,rule=get(home,slot,tick)
        choices={}
        for k,(q,v,y,stats)in worlds.items():
            if stats is not None:
                rows=q.reshape(CASES,4,2,29)
                assert (rows[:,1:,0]==rows[:,1:,1]).all()
            a=purchase(torch.tensor(q,device="cuda").float(),models,rule)[0].cpu().numpy()
            choices[k]={m:(a[:,CANDIDATES.index(m)] if m in CANDIDATES
                   else np.full(len(q),NAMES.index(m),int))for m in ACTS}
        del models
        for name in (*SUB,*LINEAR):
            purge()
            if name in SUB:net,_=reader(home,slot,tick,name)
            for (p,g),(_,x,y,stats)in worlds.items():
                n=len(x)
                plan=choices[p,g]
                if name in SUB:
                    packet=torch.as_tensor(x.reshape(-1,77),device="cuda",dtype=torch.float32)
                    pred=torch.cat([net(z)for z in packet.split(384)])
                    f=pred.cpu().numpy().reshape(n,N,16).astype("d")
                else:
                    path=directory/f"{p}_{g}.npz"
                    m=ar.get(path.with_suffix(".json"))
                    assert (m["tag"],m["gap"])==(p,g)
                    f=ar.load(path,m["sha"])["pred"][:,:,LINEAR.index(name)].astype("d")
                assert np.isfinite(f).all()
                if stats is not None:
                    for policy in (ACTS if name==PRIMARY else (POLICY,)):
                        rows=pair_record(p,g,tick,slot,name,y,f.reshape(CASES,4,2,N,16),
                                         plan[policy],stats,None)
                        # Original ceiling is computed with privileged knowledge.
                        for r in rows:
                            if r["view"]!="pilot"and policy!=POLICY:continue
                            del r["reported_useful"]
                            pair.append(dict(**r,policy=policy))
                else:
                    old.extend(history(p,g,tick,slot,name,y,f,plan))
            if name in SUB:del net
            print("complete",slot,tick,name,flush=True)
    for name,arr in (("challenge",pair),("history",old)):
        dest=folder/f"{name}{slot}.csv"
        table(dest,arr)
        ar.put(dest.with_suffix(".json"),dict(sha=ar.stamp(dest),count=len(arr),slot=slot))
    print("end",slot,flush=True)


if __name__=="__main__":
    assert sys.argv[1]==PROBES
    run(Path(sys.argv[3]),Path(PROBES),int(sys.argv[2]))
