"""Prequential evidence for each of four scales, computed from inputs only.

Work in the 74D contrast space. Decompose into side means, along-side
texture, velocity and nonlinear motion using the actual station clocks.
Each new observation block challenges the law inferred from the prefix.
Conditional log scores require signed, cross-scale covariance. A competing
block diagonal model has exactly the same per-block covariances.
"""
import numpy as np
import torch
from torch import nn
from observatory.h22 import bank, movement, sector, supply, balance
from observatory.h15.source import norm, rms
from observatory.h15 import operator


def frames(plan):
    x,y,t=plan.T
    sides=np.stack([x<5,x>=15,y<5,y>=15],1).astype("f8")
    if not (sides.sum(1)==1).all():raise ValueError("outside")
    totals=sides@sides.T / sides.sum(0)[sides.argmax(1)]
    coarse=totals-1./len(plan)
    a,b,v,w=movement.projections(plan)
    def span(m):
        val,vec=np.linalg.eigh((m+m.T)*.5)
        return vec[:,val>.5]
    cells=list(map(span,[coarse,a+b-coarse,v,w]))
    E=np.column_stack(cells)
    if E.shape!=(75,74)or not np.allclose(E.T@E,np.eye(74),atol=1.e-8):
        raise ValueError("orthogonal factorization")
    return cells


def decompose(C,lengths,isolate=False):
    # C is covariance of the contrasts in consecutive frames.
    # Use Cholesky factors separately to retain the log normalizers.
    if isolate:
        C=torch.block_diag(*[block[:,j:j+n] for block,j,n in
                           zip(C.split(lengths),np.cumsum([0]+lengths[:-1]),lengths)])
    L=torch.linalg.cholesky(C)
    q=torch.eye(len(C),device=L.device,dtype=L.dtype)
    B=torch.linalg.solve_triangular(L,q,upper=False).T
    logdet=torch.stack([2.*v.log().sum() for v in L.diagonal().split(lengths)])
    return B,logdet


@torch.no_grad()
def make(mode,fit,isolate=False,ridge=.036):
    frames_=frames(bank.geometry(mode)[0])
    lengths=[q.shape[1] for q in frames_]
    dev=fit[0][0].device
    E=torch.tensor(np.column_stack(frames_),device=dev,dtype=torch.float64)
    ops=[]
    for x,_ in fit:
        z,s=norm(x.double())
        H=z@E
        C=(H.T@H)/len(H)
        # A separate noise scale per band preserves small velocities.
        d=torch.stack([t.mean() for t in C.diagonal().split(lengths)]).clamp_min(1.e-6)
        D=torch.cat([v.expand(l) for v,l in zip(d,lengths)])
        C=C+torch.diag(ridge*D+.0000004)
        A,f=decompose(C,lengths,isolate)
        ops.append((E@A,f))
    root,logdet=map(torch.stack,zip(*ops))
    # Z @ W -> per-law residual whitened in its conditional covariance.
    return dict(whiten=root.transpose(0,1).reshape(75,-1).float().contiguous(),
            logdet=logdet.float(),concatenate=E.float(),
            bands=torch.tensor(np.repeat(np.eye(4),lengths,axis=0),device=dev,dtype=torch.float32),
            bandlen=torch.tensor(lengths,device=dev,dtype=torch.float32))


def evidence(z,m,parts=False):
    w=(z@m.whiten).view(len(z),-1,74)
    energy=w.square()@m.bands
    # Integrated Gaussian likelihood with unknown common amplitude.
    a=energy.cumsum(2)
    n=m.bandlen.cumsum(0)
    cumulative=-.5*(m.logdet.cumsum(1)+n*(a/n).clamp_min(1.e-8).log())
    score=torch.cat((cumulative[:,:,:1],cumulative[:,:,1:]-cumulative[:,:,:-1]),2)
    independent=-.5*(m.logdet+m.bandlen*(energy/m.bandlen).clamp_min(1.e-8).log())
    if parts:return score,independent,w
    return score,independent


def beliefs(z,m,temp=.23):
    a,b=evidence(z,m)
    overall=a.sum(2)
    # Cumulative log evidence with a partial outlier-robust contribution
    # from scores which marginalize the gain of each block separately.
    plus=.73*overall+.27*b.sum(2)
    return (plus*temp).softmax(-1),a,b


def survey(sim,cross,mode):
    from . import historical as H
    from observatory.h22 import screen
    torch.set_num_threads(1)
    d=H.compact(sim,cross,mode)
    hist=screen.history(sim,mode)
    for k in [False,True]:
        m=nn.Module()
        operator.register(m,make(mode,d["fit"],k))
        print("isolated",k,"mode",mode)
        for name,(x,y)in list(hist.items())+list(zip(supply.SOURCES,d['dev'])):
            z,s=norm(x)
            q,a,b=beliefs(z,m)
            u=q.mean(0)
            scores=a.sum(2)
            gap=(scores.amax(1)-scores.median(1).values).mean()
            print(name,*[f"{supply.SOURCES[j]}={float(u[j]):.2f}" for j in u.argsort(descending=True)[:3]],
                  f"gap={float(gap):.2f} max={float(q.amax(1).mean()):.2f}",flush=True)


if __name__=="__main__":
    import sys
    from pathlib import Path
    survey(*map(Path,sys.argv[1:3]),sys.argv[3])
