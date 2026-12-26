"""Train-only bounded influence controls for delayed arrivals.

Replace the target by its projection on the ball of radius k times
the observed scale (in spatial RMS). All original examples, original
landmarks, choices of metric, regularization grids and calibration
labels remain available. Zero-history/no-level cases cannot supply
a normalized response, so their regression target is zero.
"""
import numpy as np
import torch
from design43 import forward as F,reference as V

TYPES=("Ridge","Nystrom","FullAKR","CenterAKR")


def level(a):
    z=a-a[:,:1]
    return z-z.mean(1,True)


def amplitude(a):
    return a.square().mean(1,True).sqrt()


def project(a,b,cap,rate=False):
    x=level(a)
    u=amplitude(x)
    if rate:
        u=amplitude(a[:,:8]-a[:,8:16])+.03*u
    q=amplitude(b)
    w=(cap*u/q.clamp_min(1.e-30)).clamp_max(1.)
    return b*w,w


def summary(a,b):
    target=amplitude(b)
    u=amplitude(level(a))
    step=amplitude(a[:,:8]-a[:,8:16])
    def row(name,s):
        ratio=target/s.clamp_min(1.e-8)
        stats=[len(ratio),int((s==0.).sum()),int(((s==0.)&(target>0.)).sum()),
               int((ratio>2).sum()),int((ratio>8).sum()),int((ratio>100).sum())]
        return [name]+stats+[float(v)for v in np.percentile(ratio.cpu().numpy(),[50,99,99.9,100])]
    return [row("level",u),row("rate",step+.03*u)]


def audit(bank):
    order=torch.as_tensor(V.ordering(),device=bank.device,dtype=torch.long)
    a=bank.index_select(1,order)
    b=bank[:,355:]
    out=[]
    slices=(("firstHeat",31104),("firstPulse",31104),("secondHeat",31104),("secondPulse",31104))
    sets=slices+tuple((name,18432)for name in ("Eddy","Scalar","Advect","Gradient","Arrival","Multi","Diffuse"))
    cur=0
    for k,n in sets:
        for v in summary(a[cur:cur+n],b[cur:cur+n]):out.append([k]+v)
        cur+=n
    assert cur==len(a)
    return out


def inputs(x):
    order=torch.as_tensor(V.ordering(),device=x.device,dtype=torch.long)
    return x[:,:75].index_select(1,order)


def train(source,key,cap=2.):
    assert key in TYPES
    a,b=source
    n=len(a)//2
    # Project the fit split only. Holdout calibration is unmodified.
    c,w=project(a[:n],b[:n],cap,key=="CenterAKR")
    b=torch.cat([c,b[n:]],0)
    count=int((w<1).sum())
    if key=="CenterAKR":
        def unit(v):
            h=level(v)
            scale=amplitude(v[:,:8]-v[:,8:16])+.03*amplitude(h)
            return torch.cat((1.5*h[:,:8],h[:,8:]),1),scale
        a,q=unit(a)
        b=b*(amplitude(a)/q.clamp_min(1.e-14))
        f=V.classical(a,b,"FullAKR")
        def call(v):
            x,s=unit(v)
            return f(x)*(s/amplitude(x).clamp_min(1.e-14))
    else:
        call=V.classical(a,b,key)
    return call,count


@torch.no_grad()
def check(base):
    from . import screen as S
    S.setup()
    bank=S.G.source(base,mode="base")
    for row in audit(bank):print("unit",*row,flush=True)
    d=S.datasets(base)
    x=inputs(torch.as_tensor(d[:,:355],device="cuda"))
    source=F.classical_data(bank)
    for key in TYPES:
        for cap in (2.,8.):
            t=F.sync(x.device)
            f,n=train(source,key,cap)
            elapsed=F.sync(x.device)-t
            y=torch.cat([f(u)for u in x.split(1024)])
            assert torch.isfinite(y).all()
            print(key,cap,n,round(elapsed,4),next(S.metrics(d,y.cpu().numpy()))[1][-8:].round(6).tolist(),flush=True)
            del f
