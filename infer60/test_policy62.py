"""Regression tests and finite-world policy checks using generated inputs only."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture_source import choose
from .atlas62 import ARMS,Witness,straight
from .ambiguity_policy import (PRIMARY,NEW,CONTROLS,CANDIDATES,factory,objective,
                               TAIL,N,LENGTH,unpack,simplex,robust,RADIUS)
from .decision import outcomes


def check():
    configure()
    torch.manual_seed(366831)
    n=96
    x=torch.randn(n,333)
    x[:5,:27]=.33
    x[:8,-16:]=0.
    x[:,27]=torch.arange(n)%3
    x[:,28]=1.
    pred=torch.randn(n,N,16)
    pred[:6]=pred[:6,:1].clone()
    a=outcomes(x,pred)
    assert torch.isfinite(a).all()
    z=torch.cat([x[:,:LENGTH],(torch.arange(n)%4).float()[:,None],a],1)
    assert z.size(1)==TAIL+6*N
    for name in CANDIDATES:
        model=factory(name)
        v=objective(model,z)
        v.backward()
        assert torch.isfinite(v) and all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters())
        s,t=model.scores(z[:,:LENGTH])
        assert s.shape==(n,6) and torch.isfinite(s).all() and torch.isfinite(t).all()
        if name in NEW:
            torch.testing.assert_close(s[:1],model.scores(z[:1,:LENGTH])[0],atol=2.e-5,rtol=1.e-4)
            k,w=model.path(z[:,:LENGTH])
            m,b=unpack(k)
            torch.testing.assert_close(m.sum(1),torch.ones(n),atol=2.e-6,rtol=1.e-5)
            assert torch.linalg.eigvalsh(b-m[:,:,None]*m[:,None,:]).min()>-1.e-6
    print("finite",len(CANDIDATES),flush=True)

    # The optimum against a chi-square ball lies below the support
    # expression. When its signed-density maximizer is feasible, equality
    # is attained. Test a family of supported finite worlds.
    e=torch.rand(n,N).double()
    g,h=simplex(e)
    mass=h[:,0]/h.sum()
    q=(mass[:,None]*g).T@g
    mean=q.sum(1)
    optimal,sd=robust(mean[None],q[None],RADIUS)
    assert (optimal>=0.).all()
    short=0
    for i in range(N):
        for j in range(N):
            if i==j:continue
            delta=g[:,i]-g[:,j]
            b=mass@delta
            direct=(mass@(delta-b).square()).sqrt()
            torch.testing.assert_close(direct,sd[0,i,j])
            density=1.+RADIUS*(delta-b)/direct
            assert float((mass*((density-1.)**2)).sum())<=RADIUS**2+1.e-12
            if density.min().item()>=0.:
                short+=1
                torch.testing.assert_close((density*mass)@delta,b+RADIUS*direct)
                assert float((density*mass)@delta-optimal[0,i])<1.e-12
    assert short>0
    torch.testing.assert_close((mean-mean.mean())*h.sum()/len(e),e.mean(0)-e.mean())
    print("valid dual",short,flush=True)

    for name in ARMS:
        m=Witness(name)
        packet=choose(x,torch.arange(n)%6)
        z=torch.cat([packet,x[:,-16:]],1)
        value=m.paired_loss(z)
        value.backward()
        assert torch.isfinite(value) and all(p.grad is None or torch.isfinite(p.grad).all()for p in m.parameters()),name
        with torch.no_grad():
            pred=m(packet)
            flip=packet.clone()
            flip[:,:75]=-flip[:,:75]
            torch.testing.assert_close(pred,-m(flip),rtol=3.e-4,atol=1.e-6)
            torch.testing.assert_close(pred[:1],m(packet[:1]),rtol=2.e-4,atol=1.e-5)
            const=packet.clone()
            const[:,:75]=.5
            assert m(const).abs().amax()<1.e-12
    print("finite reader",len(ARMS),flush=True)
    y,a,b=torch.randn(3,2048,16)
    r,d=straight((y,a,b))
    torch.testing.assert_close(r*d,((y-a).norm(dim=-1,keepdim=True)-
                                (y-b).norm(dim=-1,keepdim=True))/4.,rtol=.001,atol=1.e-6)
    print("end",flush=True)


if __name__=="__main__":check()
