"""Replay a committed development checkpoint on released H29 wave strips."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from resolve31 import propagation as P
from . import contrast as C
from .study import D,G


def history(old,older,cache):
    if not cache.exists():
        assert old.name=="CoReNO-H29"
        y=D.C.blocks(old/"records","sealed")[0]
        with np.load(older/"history.npz")as r:
            assert y.shape==(2208,160) and np.array_equal(r["y"],y[:,D.I.CORE])
            x=r["x"][:,D.FIXED]
        np.savez(cache,x=x,y=y)
    with np.load(cache)as z:
        return z["x"],z["y"]


def decomposition(y,v):
    # Partition the squared loss into mean and centered components.
    def split(x):
        a=x.mean(1)
        b=x-a[:,None]
        return np.mean(a**2),np.mean(b**2)
    a,b=split(y)
    c,d=split(y-v)
    e,f=split(v)
    den=lambda t,u:float(t)/max(float(u),1.e-30)
    return dict(meanShare=den(a,a+b),meanSkill=1.-den(c,a),centerSkill=1.-den(d,b),
                meanGain=den(a-c,a+b),centerGain=den(b-d,a+b),power=den(f,b))


def assess(y,v):
    for k,(p,q),g in D.reports((v,y)):
        score=P.measured(P.feature(q),p).mean(0)
        growth=decomposition(q[:,D.I.CORE].astype(float),p[:,D.I.CORE].astype(float))
        for level,t in enumerate(score):
            yield dict(panel=k,depth=level+1,**P.report(t),**growth)


@torch.no_grad()
def simulate(folder,x,y,dest,device="cpu",include=None):
    P.check()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    a=torch.as_tensor(x,device=device)
    rows=[]
    for path in sorted(folder.glob("*.csv")):
        style,seed=path.stem.split("_")
        if include and style not in include:continue
        net=C.reader(style).eval().to(device)
        saved=torch.load(path.with_suffix(".pt"),map_location="cpu",weights_only=True)
        for budget,s in saved["states"].items():
            net.load_state_dict(s)
            p=torch.cat([net(z)[0]for z in a.split(192)]).cpu().numpy()/40.
            assert np.isfinite(p).all() and p.shape==y.shape
            with np.load(path.with_suffix(".npz"))as h:
                for k,(v,q),g in D.reports((p,y)):
                    raw=h[budget+"Released"+k][:,:16]
                    # Saved values use CUDA tensor cores, while this
                    # replay can use a full-precision CPU or CUDA.
                    delta=G.rms(raw-v[:,D.I.CORE]).mean()/G.rms(q[:,D.I.CORE]).mean()
                    assert delta<.07,(style,k,delta)
            for r in assess(y,p):
                rows.append(dict(model=style,seed=seed,budget=budget,**r))
        del net,saved
        print("phase",style,seed,flush=True)
    G.save(dest,rows)


def run(old,older,root,folders=("trials","modes","recheck"),device="cpu"):
    with threadpool_limits(1):
        x,y=history(old,older,root/"releasedstrip.npz")
        for folder in folders:
            simulate(root/folder,x,y,root/(folder+"phase.csv"),device=device)
