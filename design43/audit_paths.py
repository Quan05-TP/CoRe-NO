"""Numerical access, geometry, shift, propagation and symmetry checks."""
import torch
import numpy as np
from . import designs as D,paths as P,continuum as U,screen as S,transport as T
from . import aperture as A,diversity as E,reference as V


def propagation():
    torch.manual_seed(1111)
    angle=.283
    phase=2.*.818
    f=lambda v:torch.tensor([np.cos(v),np.sin(v)],dtype=torch.float64).repeat(9,1)
    torch.testing.assert_close(P.multiply(f(angle),f(phase)),f(angle+phase))
    pair,raw=P.forward_phase(20.*f(angle),20.*f(phase))
    torch.testing.assert_close(pair,f(phase-angle))
    v=torch.cat([20.*f(angle*j) for j in (-1,0,11,12)],-1)
    a,g=U.kernel(v,"Coupling",f(-phase)[0])
    u,w=g.chunk(2,-1)
    for s,z in [(5,u),(6,w)]:
        den=torch.linalg.norm(z,dim=1,keepdim=True)
        torch.testing.assert_close(z/den,f(angle*s-phase))
    _,wrong=U.kernel(v,"Backward",f(-phase)[0])
    assert torch.norm(wrong-g)>1.
    # Exact slope check. Gradients from two exterior faces describe
    # a common linear field and the residual at the gap must vanish.
    from inverse29.generators import grid
    pos=torch.as_tensor(grid("Thermal1Now")[:75]).float()
    x=pos@torch.tensor([1.32,-.27,.131])
    obs=torch.nn.functional.pad(x,(0,9))@U.jet()
    _,_,z,_=A.layout()
    ref,_=D.extend()
    old=A.layout()[1][ref,:2]
    dist=torch.tensor(z[D.table()[3],:2]-old,dtype=torch.float32)
    e=dist@torch.tensor([1.32,-.27])
    a,b=U.flow(obs[None,None],e[None,None],torch.ones(1,1,2),"Coupling")
    torch.testing.assert_close(b[...,26:],torch.zeros_like(b[...,26:]),atol=1.e-6,rtol=0.)
    print("phase, five-cell continuation and affine cross-gap slope pass")


@torch.no_grad()
def audit(net,x,all_modes=True):
    net.eval()
    modes=("Learned","Static","Open","Cap",0,1,2,3)if all_modes else ("Learned",)
    for mode in modes:
        y,j,q=S.predict(net,x,mode)
        assert y.shape==(len(x),16) and q.shape==(len(x),2)
        assert torch.isfinite(y).all() and torch.isfinite(q).all()
        ids=net.sensor.plan[j]
        if mode=="Cap"and net.fixed is None:assert int((ids>=8).sum(1).max())<=4
        # Supply NaNs at all unrequested addresses. Altering the
        # second report must never alter the first action.
        raw=x[:,67:]
        masked=torch.full_like(raw,float("nan")).scatter_(1,ids,raw.gather(1,ids))
        clean=torch.cat([x[:,:67],masked],1)
        pred=S.predict(net,clean,mode)
        replay=S.predict(net,clean,forced=j)
        inv=S.predict(net,clean.flip(0),mode)
        for z,ref,v in zip(pred,(y,j,q),inv):
            torch.testing.assert_close(z,ref)
            torch.testing.assert_close(v.flip(0),ref)
        for z,ref in zip(replay,(y,j,q)):torch.testing.assert_close(z,ref)
        change=clean.clone()
        change[:,67:].scatter_(1,ids[:,4:],raw.gather(1,ids[:,4:])*.3-7.)
        _,second,_=S.predict(net,change,mode)
        assert torch.equal(j,second)
        h,k,r=S.predict(net,-2.*clean+.125,mode)
        torch.testing.assert_close(k,j)
        torch.testing.assert_close(h,-2*y,rtol=.0002,atol=.0002)
        torch.testing.assert_close(r,q,rtol=.0002,atol=.0002)
        if isinstance(mode,int) and net.fixed is None:
            assert (j==mode).all()
        if net.fixed is not None:break
    net.train()


def check():
    torch.set_num_threads(1)
    propagation()
    x=torch.randn(48,371)
    for name in ("Balanced","Choice","Paths","Coupling","OnMix","Position","NoLong"):
        n=S.create(name,x)
        v=n.loss(x,None)
        v.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in n.parameters())
        m=S.create(name,None)
        m.load_state_dict(n.state_dict())
        audit(m,x[:,:355])
        print("audit",name,float(v),flush=True)
    print("checks passed")


if __name__=="__main__":check()
