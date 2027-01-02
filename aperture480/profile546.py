"""Training-only calibration stress test. Independent CPU draws on compute nodes."""
import math,sys,time
from pathlib import Path
import torch
from closure import Precision,solve,subspace
from probe520 import data
from reliability import transform,drift
from profiles512 import sample,disparity
from effects import publish

def harmonic(k,dev):
    theta=torch.arange(32,device=dev,dtype=torch.float64)*(2*math.pi/32)
    phi=torch.arange(1,k+1,device=dev)[:,None]*theta
    W=torch.cat([phi.cos(),phi.sin()],0).float()*.25
    return W,W

def basis(name,dev):
    if name.startswith('h'):return harmonic(int(name[1:]),dev)
    return subspace(name,dev)

def precise(x,n,ridge):
    # Recompute from the data. A rounded explicit precision can lose the
    # directions with least curvature when the spectrum is very ill conditioned.
    z=x[:,:,:n].to(torch.complex128)
    obj=Precision.__new__(Precision)
    obj.n=n
    obj.m=z.mean(0)
    r=z-obj.m
    e=r.abs().square().mean(0)
    obj.w=(e+.02*e.mean()).rsqrt()
    mat=obj.corr(z)
    C=mat.T@mat/len(mat)
    C.diagonal().add_(ridge)
    obj.Q=torch.cholesky_inverse(torch.linalg.cholesky(C))
    return obj

def refine(model,y,u,t,g,iters=4,damp=1.e-6,pen=(1.,1.),jac='gn'):
    dtype=model.Q.dtype
    y=y[:,:,:model.n].to(model.m.dtype)
    t,g=t.to(dtype),g.to(dtype)
    u=tuple(a.to(dtype)for a in u)
    for _ in range(iters):
        t,g=model.one(y,t,g,u,pen,jac,damping=damp)
    return t.float(),g.float()

def test():
    torch.manual_seed(17)
    z=torch.randn(300,32,4,dtype=torch.complex64)
    M=precise(z,4,.1)
    W=harmonic(5,z.device)
    assert (W[0]@W[0].T-torch.eye(10)).abs().max()<1.e-6
    assert W[0].mean(1).abs().max()<2.e-7
    t=g=torch.zeros((8,32))
    a,b=refine(M,z[:8],W,t,g)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    A=M.energy(z[:8].to(torch.complex128))
    B=M.energy(transform(z[:8].to(torch.complex128),-a.double(),-b.double()))
    assert (B+a.square().sum(1)+(b/.08).square().sum(1)<=A+1.e-5).all()

@torch.no_grad()
def run(home,task):
    torch.set_num_threads(4)
    test()
    start=time.monotonic()
    assert task in ('sv','sm')
    x=data(home.parent,task,'train')
    assert tuple(x.shape)==(14000,32,320)
    src=x[:9000]
    valid=x[9000:-1024]
    print(task,'source',time.monotonic()-start)
    warm=[Precision(src,n,2.e-7)for n in (12,22,38,56)]
    models={('double',56):precise(src,56,2.e-7),
            ('narrow',56):precise(src,56,2.e-9),('joint',80):precise(src,80,2.e-8)}
    evidence=Precision(valid,64,.00001)
    print(task,'moments',time.monotonic()-start)
    rows=[]
    modes=('slow','h3','h5','free','piece')
    for idx,kind in enumerate(('smooth5','independent2','sector2','smooth2','mix','clean','echo')):
        n=96 if idx==0 else 48
        ids=torch.arange(n)+idx*110+12976
        target=x[ids]
        if kind.startswith(('smooth','sector','independent')):
            y,dt,dg=drift(target,ids,kind,510679)
        else:
            y=sample(target,ids,kind,510679)
            dt=dg=None
        def collect(method,t,g):
            assert torch.isfinite(t).all()and torch.isfinite(g).all()
            pred=transform(y,-t,-g)
            err=disparity(pred,target)
            q=evidence.energy(pred)
            assert torch.isfinite(err).all()and torch.isfinite(q).all()
            row=dict(task=task,kind=kind,method=method,n=n,relative=float(err.mean()),
                     median=float(err.median()),p90=float(err.quantile(.9)),evidence=float(q.mean()),
                     clock=float((t-dt).square().mean().sqrt())if dt is not None else '',
                     gain=float((g-dg).square().mean().sqrt())if dt is not None else '')
            rows.append(row)
            print(kind,method,round(row['relative'],6),round(row['median'],6),round(row['evidence'],1),round(time.monotonic()-start,1))
        zeros=torch.zeros((n,32))
        collect('input',zeros,zeros)
        for mode in modes:
            u=basis(mode,x.device)
            _,t,g=solve(warm,y,u,(1.,1.),'gn',4)
            collect(mode,t,g)
            t0,g0=refine(warm[-1],y,u,t,g,5)
            collect(mode+'-float',t0,g0)
            for (name,_),M in models.items():
                t1,g1=refine(M,y,u,t,g,5)
                collect(mode+'-'+name,t1,g1)
    publish(home/(task+'.csv'),rows)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
