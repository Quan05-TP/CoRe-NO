"""Development-only directional diagnosis. All label-based choices are privileged."""
from pathlib import Path
import sys
import numpy as np
import torch
from .geometry import ACTIVE,CORE
from .utility import expand_packet
from .metrics import loss,parts
from .archive import put,stamp
from .source import SEEDS
from .policy_fit import restored
from .small import old_state
from .budget import configure
from .pilot import build


def blocks(path):
    data = dict(np.load(path,allow_pickle=False))
    index = {tuple(c):i for i,c in enumerate(data.pop("sites"))}
    target = [index[c] for c in CORE]
    for key,field in data.items():
        dt = 84./55. if key.startswith("Buoyant") else 2./101.
        for layout in ACTIVE:
            keep = [index[c] for c in layout.sites()]
            x = np.stack([field[:,:,t+np.array(layout.times())][...,keep] for t in (4,6)],2)
            y = np.stack([field[:,:,t,target]-field[:,:,t-1,target] for t in (4,6)],2)
            o = torch.from_numpy(x).reshape(-1,3,33)
            y = y.reshape(-1,16).astype("d")
            packet = expand_packet(o, torch.full((len(o),1),dt),layout)
            yield key,layout,packet,y


def residual(target,pred,positive):
    dot = (target*pred).sum(-1,keepdims=True)
    power = (pred*pred).sum(-1,keepdims=True)
    gain = np.divide(dot,power,out=np.zeros_like(dot),where=power>0.)
    if positive:gain = gain.clip(min=0.)
    return np.linalg.norm(target-gain*pred,axis=-1)/4.


def window(y,p):
    """Sums, not means. Column zero is the original action."""
    assert y.shape[1]==16 and p.shape==(len(y),45,16)
    t = (y-y.mean(-1,keepdims=True))[:,None]
    v = p-p.mean(-1,keepdims=True)
    e = np.linalg.norm(t-v,axis=-1)/4.
    pos,free = residual(t,v,True),residual(t,v,False)
    split = sum(residual(a,b,False)**2 for a,b in zip(parts(t)[1:],parts(v)[1:]))**.5
    q = np.linalg.norm(t,axis=-1)[:,0]/4.
    wrong = ((t*v).sum(-1)[:,0]<=0.)
    return dict(records=len(y),normalizer=q.sum(),full=loss(y)[:,1].sum(),
                original=e[:,0].sum(),uniform=e.mean(1).sum(),best_action=e.min(1).sum(),
                nonpositive=q[wrong].sum(),positive=pos[:,0].sum(),signed=free[:,0].sum(),
                two_band=split[:,0].sum(),best_positive=pos.min(1).sum(),
                best_signed=free.min(1).sum(),best_two_band=split.min(1).sum(),
                zero_prediction=q[(v[:,0]**2).sum(-1)==0].sum())


@torch.no_grad()
def run(model,archive,device):
    model.to(device).eval()
    rows=[]
    for tag,layout,packet,y in blocks(archive):
        z = packet.flatten(0,1).to(device)
        p = torch.cat([model(x)[:,0].cpu() for x in z.split(384)]).numpy().astype("d")
        stats = window(y,p.reshape(len(y),45,16))
        rows.append(dict(panel=tag[:-1],pitch=int(tag[-1]),gap=layout.gap,step=layout.step,**stats))
    return rows


def grouped(rows,by_pitch=False):
    groups={}
    for r in rows:
        tag = (r["panel"],r["gap"],r["pitch"] if by_pitch else 0)
        group=groups.setdefault(tag,{})
        for k,v in r.items():
            if k not in ("panel","gap","pitch","step"):group[k]=group.get(k,0.)+v
    for tag,g in sorted(groups.items()):
        t=g.pop("normalizer")
        yield (*tag,g.pop("records"),t/g.pop("full"),{k:v/t for k,v in g.items()})


if __name__=="__main__":
    configure()
    dest,path,base = map(Path,sys.argv[1:4])
    slots = list(map(int,sys.argv[4:]))
    for slot in slots:
        for method in ("RelayPlain","Lift"):
            for tick in ("time","fixed"):
                f=dest/f"{method}_{tick}_{slot}.json"
                if f.exists():continue
                m=restored(base,method,slot,tick,"cpu")
                weights=stamp(base/"models"/f"{method}_{slot}.pt")
                put(f,dict(method=method,seed=SEEDS[slot],clock=tick,code=weights,
                           archive=stamp(path),rows=run(m,path,"cpu")))
                print("done",slot,method,tick,flush=True)
