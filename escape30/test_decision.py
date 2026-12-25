"""Synthetic checks against a one-dimensional solution and convex optimization."""
import numpy as np
import torch
from .decision import frontier, gap, limits, norm, risk, step


def test():
    torch.set_num_threads(1)
    torch.manual_seed(201)
    z=torch.randn(96,63,16,dtype=torch.double)
    w=torch.softmax(torch.randn_like(z[...,0]),-1)
    b=torch.randn_like(z[:,0])*.27
    z[:24,:12]=b[:24,None]
    z[24:32]=0.
    z[32:35]=b[32:35,None]
    g,p,s,t=limits(z,w,b)
    assert torch.all((t>=0.)&(t<=.5+1.e-12))
    a=torch.linspace(0.,.4,len(z),dtype=torch.double)
    c,v=step(z,w,b,a,steps=80)
    gain,d,l=frontier(z,w,b,c)
    upper=gap(z,w,b,c,a)
    torch.testing.assert_close(v,(1.-a)*gain-a*d,rtol=2.e-9,atol=1.e-11)
    assert (l<=t+1.e-10).all()
    assert (v>=0.).all() and ((v<=1.e-10)|(l>=a)).all()
    assert torch.all((v>1.e-12)==(a<t-1.e-10))
    # A contaminant placed exactly at the reference realizes the bound.
    any_point=torch.randn_like(c)*10.
    h=norm(b-any_point)-norm(c-any_point)
    assert torch.all((1.-a)*gain+a*h>=v-1.e-12)
    from scipy.optimize import minimize
    for j in range(24):
        f=lambda q:float((1.-a[j])*risk(z[j],w[j],torch.tensor(q))+a[j]*norm(torch.tensor(q)-b[j]))
        opt=minimize(f,c[j].numpy(),method="BFGS",options={"gtol":1.e-8})
        assert f(c[j].numpy())-opt.fun<=upper[j]+1.e-9
    unit=torch.tensor([[[-1.],[0.],[3.]]],dtype=torch.double).expand(3,-1,-1)
    weights=torch.tensor([[.45,.1,.45],[.2,.25,.55],[.12,.1,.78]],dtype=torch.double)
    base=unit[:,1]
    r=limits(unit,weights,base)
    torch.testing.assert_close(r[2],torch.tensor([-.1,.1,.56],dtype=torch.double))
    u,v=step(unit,weights,base,.12,steps=180)
    torch.testing.assert_close(u,torch.tensor([[0.],[0.],[3.]],dtype=torch.double))
    print("checked",len(z),int((v>0.).sum()),float(upper.median()),float(upper.max()))


if __name__=="__main__":
    test()
