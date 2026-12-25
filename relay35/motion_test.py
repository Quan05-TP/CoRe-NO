"""Does the exterior-only motion estimator recover simulator directions?"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from aperture32 import gaussian as G
from . import jets,regimes,chain


@torch.no_grad()
def fit(x,style="Travel",diff=False):
    x=torch.as_tensor(x,dtype=torch.double)
    # Hold the same normalization and aligned flank as the model.
    # The true direction is compared in the original image axes.
    e=chain.Lift(None,native=True).double()
    v=e.features(x)[0][:,:1]
    d=v[...,84:]if diff else v[...,:84]
    pool=jets.pooling().double()
    h=d@jets.derivative().double()
    f=jets.constraints(h,pool,style).reshape(len(x),11,11).numpy()
    return f[:,6:8,0],f[:,8,0]


def direction(a,b):
    scale=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return np.sum(a*b,axis=1)/scale.clip(1.e-14)


def run(folder,dest):
    torch.set_num_threads(1)
    rows=[]
    with threadpool_limits(1):
        for law in regimes.LABELS:
            with np.load(folder/(law+"Check.npz"))as f:
                for j in range(regimes.SHIFTS):
                    k=f["shift"]==j
                    data=f["values"][k]
                    target=f["rates"][k].copy().astype(float)
                    # For pulses the random source is at R(a,b,c).
                    # Increasing delay and arrival point away from it.
                    y=target[:,:,1:3]*(-1. if law=="Pulse"else 1.)
                    x=data[:,:,:75].reshape(-1,75)
                    for style,diff in (("Travel",False),("Disorder",False),("WrongJet",False),("Travel",True)):
                        uv,power=fit(x,style,diff)
                        for i in range(4):
                            a,b=uv[i::4],y[:,i]
                            cos=direction(a,b)
                            z=power[i::4]
                            best=np.argsort(-z)[:len(z)//2]
                            rows.append(dict(law=law,shift=j,kind=style,diff=int(diff),
                                 clock=i%2,width=i//2,groups=len(b),
                                 speed=np.linalg.norm(b,axis=1).mean(),
                                 estimate=np.linalg.norm(a,axis=1).mean(),cosine=cos.mean(),
                                 aligned=(cos>0.).mean(),high=cos[best].mean(),
                                 power=z.mean(),coverage=(np.linalg.norm(a,axis=1)>1.e-9).mean()))
    G.save(dest,rows)
    for k in regimes.LABELS:
        for s,d in (("Travel",0),("Disorder",0),("WrongJet",0),("Travel",1)):
            rr=[r for r in rows if r["law"]==k and r["kind"]==s and r["diff"]==d]
            print(k,s,d,*[round(np.mean([r[a]for r in rr]),3)for a in ("cosine","high","aligned")])
