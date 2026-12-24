"""Exposed H24 outcomes for a last small-data development check.

Only old trajectories with published aggregate results. No H25 or
H26 evaluation case participates. Load official geometry, verify each
cache and precompute case order and historical physical targets.
"""
from pathlib import Path
import json,sys
import numpy as np
from . import material as Q
I,H=Q.I,Q.H
GROUPS=("OldLayer","OldGauss","OldDedalus")
LENGTH=(240,240,3200)
SLICES={k:slice(sum(LENGTH[:i]),sum(LENGTH[:i+1]))for i,k in enumerate(GROUPS)}


def prepare(archive,dest):
    assert archive.name=="CoReNO-H24"
    folder=archive/"sealed"
    old=json.loads((Path(__file__).parents[1]/"observatory"/"h22"/"geometry.json").read_bytes())
    loc={tuple(x):i for i,x in enumerate(old["grid"])}
    pos=np.stack([I.sites()[I.arrays()[m]]for m in H.MODES])
    indices=np.array([[loc[tuple(x)]for x in g]for g in pos])
    inputs,targets=[],[]
    for j,name in enumerate(("Wave-Layer","Wave-Gauss","Dedalus")):
        top=folder/name
        offset=0 if j==2 else 2484
        num=800 if j==2 else 240
        for k in range(offset,num+offset):
            proof=json.loads((top/"proof"/f"{k}.json").read_bytes())
            a,b=[top/q/f"{k}.npz" for q in ("cache","reference")]
            assert H.checksum(a)==proof["input"]and H.checksum(b)==proof["response"]
            with np.load(a,allow_pickle=False)as p,np.load(b,allow_pickle=False)as t:
                x,y=p["x"],t["delta"]
            if j==2:
                assert x.shape==(4,124)and proof["cuts"]==[17,42,67,92]
                assert y.shape==(4,6,10,10)
                inputs.append(x[:,indices])
                targets.append(y[:,-4:,3:7,:].reshape(4,160))
            else:
                assert 9492<=proof["global_id"]<9732
                assert x.shape==(13,20,20)and y.shape==(6,10,10)
                i,l,u=pos.transpose(2,0,1)
                inputs.append(x[u+12,i,l][None])
                targets.append(y[-4:,3:7,:].reshape(1,160))
    x=np.concatenate(inputs).astype("f4")
    y=np.concatenate(targets).astype("f4")
    assert x.shape==(sum(LENGTH),2,75)and np.array_equal(x[:,0,:16],x[:,1,:16])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    if not dest.exists():
        H.dump(dest,x=x,y=y)
    with np.load(dest,allow_pickle=False)as v:
        assert np.array_equal(x,v["x"])and np.array_equal(y,v["y"])
    print("exposed",x.shape,y.shape,I.tag(x),I.tag(y))


if __name__=="__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))


XX="e8e25e7a5e09a8230347d791fecd44b3bcb90d14c7822f5c06d79283d67b2789"
YY="783bf9dbb539111c47c41b2ba687803a269c1479b857ee29a7f3dbbe180afbfd"


def onetime(path):
    with np.load(path,allow_pickle=False)as z:
        x,y=z["x"],z["y"]
        assert I.tag(x)==XX and I.tag(y)==YY
    return x,y


def evaluate(mode,clock,path):
    import torch
    from . import stress as S
    from continuum25 import pathwise as D
    B=S.B
    source=S.evaluate(mode,clock)
    x,y=onetime(path)
    b=torch.as_tensor(x[:,H.MODES.index(mode)].copy(),device="cuda")
    t=torch.as_tensor(y.copy(),device="cuda")*40.
    @torch.no_grad()
    def previous(net,past,dev):
        results=source(net,past,dev)
        net.eval()
        p=[]
        u=[]
        chance=[]
        head=[]
        extra=hasattr(net,"recoverable")
        for r in b.split(384):
            z,w=net(r)
            p.append(z)
            head.append(w[:,0].sigmoid())
            if extra:
                chance.append(net.recoverable(r,z,w))
                u.append(w[:,9:169])
        f=torch.cat(p)
        o=t[:,net.core]
        z=f[:,net.core]
        beats=(B.P.rmse(z,o)<B.P.rmse(0.,o)).float()
        logits=torch.cat(head)
        if extra:
            raw=torch.cat(u)
            q=torch.cat(chance)
            assert torch.isfinite(q).all()
        moments=D.moments(D.rays(y),D.rays(f.cpu().numpy()/40.))
        for key,sl in SLICES.items():
            a=D.stats(moments[sl,3:].mean((0,1)))
            results[key]=float(B.P.reduce(z[sl],o[sl]))
            for k in ("phase","alignment","last_skill","q_skill"):
                results[key+"_"+k]=float(a[k])
            results[key+"_brier"]=float((logits[sl]-beats[sl]).square().mean())
            if extra:
                results[key+"_native"]=float(B.P.reduce(raw[sl][:,net.core],o[sl]))
                for j,label in enumerate(("law","real","band","diagonal")):
                    error=q[sl,j*5]-beats[sl]
                    results[key+"_"+label]=float(error.square().mean())
        assert np.isfinite(list(results.values())).all()
        net.train()
        return results
    return previous


def screen(stress,archive,history,previous,path,arms,builder,layouts=H.MODES,**opts):
    from . import stress as S
    clock=S.data(stress)
    for mode in layouts:
        S.B.inspect=evaluate(mode,clock,previous)
        try:
            S.B.screen(archive,history,path,arms,layouts=(mode,),builder=builder,**opts)
        finally:
            S.B.inspect=S.original
