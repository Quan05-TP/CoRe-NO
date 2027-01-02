"""Do individual waveform directions carry an absolute time reference?

Use an uncentered second moment so that receiver-wise positive scaling
cancels exactly. All draws are on a compute host and omit evaluation labels.
"""
import sys,time,math
from pathlib import Path
import torch
from probe520 import data
from effects import publish
from spectral import real

def design(src,n,ridge):
    y=src[...,:n].to(torch.complex128)
    power=y.abs().square().mean(0)
    w=(power+.02*power.mean(dim=-1,keepdim=True)).rsqrt()
    z=real(y*w)
    q=z.T@z/len(z)
    q.diagonal().add_(ridge)
    P=torch.cholesky_inverse(torch.linalg.cholesky(q))
    h=w.flatten().repeat_interleave(2)
    return h[:,None]*P*h

def response(x,dt):
    k=x.size(-1)
    w=torch.arange(k,device=x.device,dtype=x.real.dtype)*(-2*math.pi/2030.)
    return x[:,None]*torch.exp(1j*dt[...,None]*w)

def energy(x,dt,P):
    u=response(x,dt)
    v=real(u.flatten(0,1))
    return (v*(v@P)).sum(1).view(len(x),-1)

def exercise():
    torch.manual_seed(19)
    z=torch.randn(300,10,dtype=torch.complex128)
    P=design(z,10,.02)
    dt=torch.randn(10,26,dtype=torch.float64)
    a=energy(z[:10],dt,P)
    b=energy(z[:10]*2,dt,P)
    assert (a>0).all() and torch.allclose(a*4,b)
    w=response(z[:10],dt)
    assert torch.allclose(w.abs(),z[:10,None].abs())

def run(root,task):
    exercise()
    assert task in ('sv','sm')
    torch.set_num_threads(4)
    start=time.monotonic()
    z=data(root.parent,task,'train')
    idx=torch.arange(128)+12976
    rows=[]
    for n,ridge in ((320,2.e-8),(320,1.e-11),(320,2.e-5),(96,2.e-8),(160,2.e-8),(240,2.e-8)):
        times=torch.arange(-24,25,dtype=torch.float64)*.25
        estimates=[]
        for j in range(32):
            P=design(z[:12976,j,:n],n,ridge)
            x=z[idx,j,:n].to(torch.complex128)
            # Offset is the discrepancy from the true time. No perturbation
            # is necessary for this translation-equivariant diagnostic.
            e=energy(x,times[None,:],P)
            assert torch.isfinite(e).all() and (e>0).all()
            loc=e.argmin(1).clamp(1,len(times)-2)
            i=torch.arange(len(e))
            m=e[i,loc]
            left,right=e[i,loc-1],e[i,loc+1]
            dt=times[loc]+.125*((left-right)/(left+right-2*m).clamp_min(1.e-12)).clamp(-2.,2.)
            q=e/e[:,24:25]
            r=(q+q.flip(1))*.5
            estimates.append(dt)
            rows.append(dict(task=task,freq=n,ridge=ridge,sensor=j,records=len(x),
                    bias=float(dt.mean()),mae=float(dt.abs().mean()),rms=float(dt.square().mean().sqrt()),
                    p50=float(dt.abs().median()),p90=float(dt.abs().quantile(.9)),
                    energy=float(e[:,24].median()),quarter=float(r[:,25].median()),
                    half=float(r[:,26].median()),one=float(r[:,28].median()),two=float(r[:,32].median()),
                    four=float(r[:,40].median()),six=float(r[:,48].median())))
        t=torch.stack(estimates,1)
        print(task,n,ridge,'rms',float(t.square().mean().sqrt()),'p50',float(t.abs().median()),
             'medians',[(i,round(float(t[:,i].abs().median()),4))for i in range(0,32,4)],
             'one',round(float(torch.tensor([a['one']for a in rows[-32:]]).median()),5),
             'seconds',round(time.monotonic()-start,2))
    publish(root/(task+'.csv'),rows)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
