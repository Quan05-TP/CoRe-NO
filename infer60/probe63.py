"""Secondary tests on previously studied histories and constructed worlds.

No held-out H60 to H63 transfer fields are used here. Only nominal gap 14.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import NAMES
from .ledger63 import TICKS,table,ar,PRIMARY,POLICY,SLOTS,BASE_LOCK,previous,GAP
from .diagnostic import N,CASES,HISTORY,TAGS,load_worlds,pair_record
from .forecast62 import reader
from .probe62 import history
from .subspace63 import Continue,RULES,READERS

PROBE="probe63a"
SELECT=(PRIMARY,"Continuation","SparseOnly","NoCarrier","PlaneWave","Bare","NoPhase")
PEERS=("Gradient","NoAnchor","Witness","OneSweep","NoAtom","SelfScale")
POLICIES=RULES+NAMES


@torch.no_grad()
def run(home,folder,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    lock=previous(home,BASE_LOCK)
    op=Continue(GAP,"cuda")
    pairs=[]
    earlier=[]
    worlds=load_worlds(home)
    group={k:v for (k,g),v in worlds.items() if g==GAP}
    assert len(group)==len(HISTORY)+len(TAGS)
    del worlds
    choices={}
    for p,(q,x,y,meta) in group.items():
        measures=torch.as_tensor(q[:,:27],device="cuda",dtype=torch.float32)
        actions=torch.cat([op.decide(v)[0]for v in measures.split(128)]).cpu().numpy()
        choices[p]={name:actions[:,i] for i,name in enumerate(RULES)}
        choices[p].update({name:np.full(len(x),i) for i,name in enumerate(NAMES)})
    for tick in TICKS:
        for name in PEERS:
            net,evidence=reader(home,slot,tick,name)
            assert lock["trained"][str(slot)][name]==evidence["file"]
            for p,(_,x,y,meta) in group.items():
                z=torch.as_tensor(x,device="cuda",dtype=torch.float32)
                pred=[]
                extras=[]
                for j in range(N):
                    f=[]
                    h=[]
                    for part in z[:,j].contiguous().split(128):
                        u=net(part)
                        f.append(u)
                        if name=="Gradient":h.append(op.adjust(part[:,:75],u,j)[0])
                    pred.append(torch.cat(f))
                    if h:extras.append(torch.cat(h))
                values={name:torch.stack(pred,1).cpu().numpy().astype("d")}
                if extras:
                    allm=torch.stack(extras,1).cpu().numpy()
                    for k in SELECT:values[k]=allm[:,:,READERS.index(k)].astype("d")
                for k,result in values.items():
                    assert np.isfinite(result).all()
                    if meta is None:
                        earlier.extend(history(p,GAP,tick,slot,k,y,result,choices[p]))
                    else:
                        for plan in (POLICIES if k==PRIMARY else (POLICY,)):
                            for r in pair_record(p,GAP,tick,slot,k,y,result.reshape(CASES,4,2,N,16),
                                                choices[p][plan],meta,None):
                                if r["view"]!="pilot"and plan!=POLICY:continue
                                del r["reported_useful"]
                                pairs.append(dict(**r,policy=plan))
            print("complete",slot,tick,name,flush=True)
    for k,items in (("challenge",pairs),("history",earlier)):
        f=folder/f"{k}{slot}.csv"
        table(f,items)
        ar.put(f.with_suffix(".json"),dict(sha=ar.stamp(f),slot=slot,count=len(items)))
    print("end",slot,flush=True)


if __name__=="__main__":
    assert sys.argv[1]==PROBE
    run(Path(sys.argv[3]),Path(PROBE),int(sys.argv[2]))
