"""Run before releasing the H69 pilot. Only analytic + artificial arrays."""
import sys
import torch
import numpy as np
from reach53.budget import configure
from . import book69 as b,response69 as read,orderbook69 as decide
from . import episodes69 as data,innovation69 as d,heads69 as h,secant69 as s


@torch.no_grad()
def suite(g,device):
    n=11
    t=3
    torch.manual_seed(1091)
    history=torch.randn(n,b.inherited.prices(b.PANELS[0],g)["unique_history"],device=device)
    history[0]=0.
    history[1]=.3825
    x,y=data.gather(history,g)
    assert x.shape==(n,32,6,75) and y.shape==(n,32,16)
    v=torch.randn(n,t,6,75,device=device)
    v[:,:,:,:27]=v[:,:,:1,:27].clone()
    v[0]=0.
    v[1]=.3825
    pol={k:d.Decision(k).eval().to(device)for k in d.STRATEGIES}
    base={k:b.bank.match68.factory(k).eval().to(device)for k in b.bank.MODELS}
    nets={k:h.Readout(k).eval().to(device) for k in h.HEADS}
    def decision(pilot):
        result=decide.choices(pol,g,x,y,pilot,0)
        assert np.isfinite(result["value"]).all()
        return result
    pilot=v[:,:,0,:27].contiguous()
    a=decision(pilot)
    a1=decision(pilot[:,:1])
    np.testing.assert_allclose(a["value"][::t],a1["value"],atol=2.e-5,rtol=1.e-5)
    a2=decision(-pilot)
    # Sign inversion of the current packet changes odd predictions but
    # should not affect any first-stage costs.
    np.testing.assert_allclose(a["value"],a2["value"],atol=2.e-5,rtol=1.e-5)
    pred,_=read.predict(g,x,y,v,base,nets,measure=False)
    assert pred["field"].shape==(n*t,6,len(b.NEW),16) and np.isfinite(pred["field"]).all()
    full=pred["field"].reshape(n,t,6,len(b.NEW),16)
    assert np.isfinite(pred["audit"]).all()
    for act in range(6):
        q=v[:,:,act].contiguous()
        p,z=read.forward(base["MeanShell"],q,g,act)
        chosen=x[:,:,act]
        u,info,hist,moves=s.estimate(g,act,chosen,y,q)
        for j in (0,2):
            c=read.transport(g,act,chosen,y,q[:,j:j+1],z[:,j:j+1],p[:,j:j+1],nets)
            for ix,key in enumerate(b.CORE):
                np.testing.assert_allclose(c[0][key][:,0].cpu(),full[:,j,act,ix],atol=8.e-5,rtol=1.e-5)
        # Test an odd input flip, with and without flipping the support.
        rev=s.estimate(g,act,chosen,y,-q)
        inv=s.estimate(g,act,-chosen,-y,q)
        for i,arr in enumerate((u,info,hist,moves)):
            torch.testing.assert_close(rev[i],arr if i!=3 else -arr,atol=1.e-4,rtol=1.e-4)
            torch.testing.assert_close(inv[i],arr,atol=1.e-4,rtol=1.e-4)
        lhs=read.transport(g,act,chosen,y,q,z,p,nets)[0]["NoHistory"]
        rhs=read.transport(g,act,chosen.flip(0),-y,q,z,p,nets)[0]["NoHistory"]
        torch.testing.assert_close(lhs,rhs)
        assert not torch.any(h.package(z[:,0],p[:,0],u[:,0],info[:,0],hist[:,0],moves[:,0])[:,:12].sum(1)!=1.)
    print("ok",g,"choices",len(b.ACTIONS),"readers",len(b.READERS),flush=True)


def checks(device):
    configure()
    assert len(b.SLOTS)==8 and len(b.plans())==8
    for g in b.GAPS:suite(g,device)
    print("pipeline checked",flush=True)


if __name__=="__main__":checks(sys.argv[1] if len(sys.argv)>1 else "cpu")
