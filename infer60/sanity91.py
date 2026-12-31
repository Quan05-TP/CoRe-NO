"""Check all gradients and independence before the full matched runs."""
from pathlib import Path
import sys,torch,numpy as np
from . import source91 as src, basis91 as a,dynamics91 as d
from .registry import table


def run(dest,home):
    torch.set_num_threads(4)
    torch.manual_seed(91203)
    cases=[]
    for j in (0,1):
        g,h,q,y=src.load(home,0,"choice",j,"cpu")
        pair=src.paired(h[:18],q[:18],g,y[:18])
        x,r=a.prepare(h[:18,0],q[:18,None],g)
        z=a.pack(pair,a.full(h[:18].flatten(0,1),g).unflatten(0,(-1,2)))
        assert torch.equal(x[:,0],z[:,0,:a.F])
        assert z.shape==(18,2,a.STEP)
        cases.append(torch.cat((z.flatten(1),torch.ones(18,1)),1))
    data=torch.cat(cases)
    rec=[]
    for arm in d.ARMS:
        torch.manual_seed(421)
        net=d.make(arm)
        pars=list(net.parameters())
        x=data[:,:a.F]
        v=net(x)
        p=x.clone()
        p[1:]=p[1:]*1.7-.025
        u=net(p)
        torch.testing.assert_close(v[0],u[0],rtol=1.e-6,atol=1.e-7)
        optim=torch.optim.AdamW(pars,lr=.0007)
        losses=[]
        for i in range(12):
            optim.zero_grad(set_to_none=True)
            loss=a.loss(net,data,0.)
            assert torch.isfinite(loss)
            losses.append(float(loss))
            loss.backward()
            if i==0:
                assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in pars)
                active=sum(int(torch.count_nonzero(p.grad))for p in pars)
                train=sum(p.numel()for p in pars)
                print(arm,"active",active,train,"init",losses[0],flush=True)
                for k,p0 in net.named_parameters():
                    if torch.count_nonzero(p0.grad)==0:print("inactive",k)
            optim.step()
        assert losses[-1]<losses[0]
        rec.append(dict(arm=arm,parameters=train,active=active,initial=losses[0],final=losses[-1]))
    assert len({v["parameters"]for v in rec})==1
    table(dest/"checks.csv",rec)
    print("end",flush=True)


if __name__=="__main__":
    job,path=sys.argv[1:]
    run(Path(job),Path(path))
