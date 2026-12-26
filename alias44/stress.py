"""Development only. A controlled shift with unchanged spatial snapshots.

Keep the time-zero sites from the original simulation. At every
past time, supply all sites from a common independent row in the
same 576-row block. Keep the offsets and dynamic range of the
original by using each donor's prefix units. The comparison target
is an equally weighted pair of opposite changes. This last step
is a mathematical test, not an empirical property of a particular
held system.
"""
import numpy as np
import torch
from design43 import screen as S,aperture as A


def surrogate(x,seed,match=True):
    _,p,c,_=A.layout()
    positions=np.concatenate([p,c])
    assert len(x)==13*576 and x.shape[1]==371
    out=x.copy()
    g=np.random.default_rng(seed)
    for j in range(13):
        src=x[j*576:(j+1)*576,:355].astype(float)
        pre=src[:,:67]
        mean=pre.mean(1,keepdims=True)
        size=np.maximum(pre.std(1,keepdims=True),1.e-15)
        normalized=(src-mean)/size
        for tm,k in zip((-1,-2,-3,-4),g.choice(np.arange(1,576),4,replace=False)):
            sites=np.flatnonzero(positions[:,2]==tm)
            a=out[j*576:(j+1)*576]
            if match:
                a[:,sites]=np.roll(normalized[:,sites],k,axis=0)*size+mean
            else:a[:,sites]=np.roll(src[:,sites],k,axis=0)
    return out


@torch.no_grad()
def score(net,x,label):
    dev=next(net.parameters()).device
    net.eval()
    p,q=[],[]
    for batch in torch.as_tensor(x[:,:355],device=dev).split(384):
        z,_,r=S.predict(net,batch)
        p.append(z.cpu().numpy())
        if r is not None:q.append(r[:,0].sigmoid().cpu().numpy())
    y=x[:,355:].astype(float).reshape(13,576,16)
    z=np.concatenate(p).astype(float).reshape(y.shape)
    rms=lambda a:np.linalg.norm(a,axis=2).mean(1)
    scale=rms(y)
    err=.5*(rms(y-z)+rms(y+z))if label!="same"else rms(y-z)
    prob=np.concatenate(q).reshape(13,576).mean(1)if q else np.full(13,np.nan)
    families=[slice(a,b)for a,b in [(0,3),(3,6),(6,10),(10,13)]]
    res=[float(s[f].mean()) for s in (err/scale,rms(z)/scale,prob)for f in families]
    print("Stress",net.kind,label," ".join("%.7f"%v for v in res),flush=True)
    net.train()


def run(base,keys,seed=43537):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    bank=S.E.bank(base,"cuda")
    x,m=S.E.sample(base,"cuda")
    altered=surrogate(x,445501)
    raw=surrogate(x,445531,False)
    print("bank",bank.shape,seed,8192,48.,.00054,flush=True)
    pin=None
    for name in keys:
        net,meta,states=S.C.fit(lambda:S.create(name,bank),bank,seed,limit=48.,fixed=8192,
                                lr=.00054,quantum=128,maximum=65536,device="cuda")
        assert pin is None or meta["draw"]==pin
        pin=meta["draw"]
        print("Model",net.kind,meta["parameters"],meta["draw"][:16],meta["used"],flush=True)
        for arm in ("fixed","time"):
            net.load_state_dict(states[arm])
            S.evaluate(net,x,m,arm,False)
            score(net,x,"same")
            score(net,altered,"units")
            score(net,raw,"raw")
        del net,states
