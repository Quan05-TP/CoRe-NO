"""Verify the solver under degenerate sensor designs. Purely numerical test, no data."""
import torch
from .fast463 import polynomial,centered

def check(device="cuda",solver=polynomial):
    rng=torch.Generator(device=device).manual_seed(1992)
    def rand(*s):return torch.rand(*s,dtype=torch.float64,device=device,generator=rng)
    rhs=rand(3,4,24,12)
    v=rand(3,4,24,32)
    diag=torch.diag_embed(rand(3,4,24))
    for mode,a in (("diagonal",diag),("correlated",v),("identical",v[...,:1].expand_as(v)),("zero",v*0.)):
        gram=a@a.transpose(-2,-1)
        t=rand(3,4,24,1)*.05+.015
        mat=gram+torch.diag_embed(t[...,0])
        sol=torch.linalg.solve(mat,rhs)
        old=None
        for order in (1,3,5,7,9):
            out,r=solver(gram,rhs,t,order)
            err=out-sol
            energy=(err*(mat@err)).sum((-1,-2)).clamp_min(0.)
            assert (r>=0).all() and (r<=1).all()and torch.isfinite(out).all()
            if mode in ("diagonal","zero"):assert torch.allclose(out,sol,rtol=2.e-12,atol=1.e-11)
            if old is not None:assert (energy<=old+1.e-7).all()
            old=energy
        print(mode,"max_energy",float(old.max()))
    u=rand(2,3,6,7).requires_grad_(True)
    t=rand(2,3,6,1).requires_grad_(True)
    q=rand(2,3,6,3).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a,b,c:solver(a@a.transpose(-2,-1),b,c+.2,3),(u,q,t),fast_mode=True)
    print("gradient ok")
if __name__=="__main__":
    import sys
    for f in (polynomial,centered):
        print(f.__name__)
        check("cpu"if "cpu"in sys.argv else "cuda",f)
