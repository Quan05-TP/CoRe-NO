"""Deterministic tests disconnected from every transfer archive."""
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.aperture_source import choose
from reach53.aperture import GAPS
from .select65 import (operator,TRAIN,K,magnitude,distance,distances,step,potential,
                       objective_energy,ANCHORS,FAMILIES,PRIMARY)
from .transport65 import field


def toy(dev):
    torch.manual_seed(910214)
    N=32
    y=torch.randn(N,16,device=dev,dtype=torch.double)
    x=torch.randn(N,31,16,device=dev,dtype=torch.double)
    w=torch.softmax(torch.randn(N,31,device=dev,dtype=torch.double),1)
    d=distances(x)
    explicit=distance(x[:,:,None],x[:,None])
    torch.testing.assert_close(explicit,d,rtol=1.e-7,atol=2.e-9)
    cross=(explicit*w[:,None,:]*w[:,:,None]).sum((1,2))
    z=(distance(y[:,None],x)*w).sum(1)-.5*cross
    torch.testing.assert_close(z,objective_energy(x,w,y),rtol=1.e-8,atol=2.e-9)
    # Identical exterior with opposite signs. No point beats the null in expectation.
    pair=torch.stack([y,-y],1)
    b=w.new_full((N,2),.5)
    mu=(pair*b[:,:,None]).sum(1)
    assert (step(pair,b,mu,7)==0.).all()
    assert (potential(pair,b,y*.76)>=potential(pair,b,mu)-1.e-12).all()
    # Known measurement that separates the pair yields positive oracle value.
    assert (distance(y,y)<potential(pair,b,mu)).all()
    a=(x*w[:,:,None]).sum(1)
    for i in range(7):
        v=step(x,w,a,1)
        assert torch.all(potential(x,w,v)<=potential(x,w,a)+1.e-10)
        a=v
    print("energy_and_majorization",N,flush=True)


def model(dev="cpu"):
    configure()
    toy(dev)
    torch.manual_seed(90117)
    rows=[]
    for j,g in enumerate(GAPS):
        for k in range(8):
            b=field(99197791+j*1000+k*12,6,g,k,dev)
            p=choose(b,torch.arange(6,device=dev))
            rows.append(torch.cat((p,b[:,-16:]),1))
    v=torch.cat(rows)
    for name in TRAIN:
        net=operator(name).to(dev)
        p=v[:,:77]
        loss=net.paired_loss(v)
        loss.backward()
        assert torch.isfinite(loss)
        for k,h in net.named_parameters():
            assert h.grad is not None and h.grad.isfinite().all(),(k,name)
        net.eval()
        with torch.no_grad():
            q=net.path(p)
            assert q["atoms"].shape==(len(p),ANCHORS+2*K,16)
            assert q["w"].shape==(len(p),ANCHORS+2*K)
            assert (q["w"]>=0.).all()
            torch.testing.assert_close(q["w"].sum(1),torch.ones(len(p),device=dev))
            if name=="NoPhysics":assert (q["w"][:,ANCHORS:]==0).all()
            if name=="NoTransport":
                mask=torch.tensor([k==0 for k,*_ in FAMILIES],device=dev)
                assert (q["w"][:,ANCHORS:].view(len(p),2,K)[:,:,mask]==0.).all()
            if name=="NoOrigin":assert (q["w"][:,0]==0.).all()
            b=net(p)
            idx=torch.randperm(len(p),device=dev)
            torch.testing.assert_close(net(p[idx]),b[idx],rtol=5.e-5,atol=5.e-6)
            assert torch.isfinite(b).all()
            flip=p.clone()
            flip[:,:75]*=-1.
            torch.testing.assert_close(net(flip),-b,rtol=1.e-5,atol=3.e-6)
            zero=p.clone()
            zero[:,:75]=0.
            assert net(zero).abs().max()<1.e-9
            empirical=potential(q["atoms"],q["w"],q["median"])
            bound=potential(q["atoms"],q["w"],q["start"])
            assert (empirical<=bound+1.e-5).all()
        print("pass",name,round(float(loss),5),sum(h.numel()for h in net.parameters()),flush=True)


if __name__=="__main__":
    model(sys.argv[1] if len(sys.argv)>1 else "cpu")
