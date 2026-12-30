"""Small source-only checks of the conditional risk minimization and its dual."""
import sys
import torch
from .layer68 import *
from reach53.budget import configure


def verify(device="cpu"):
    configure()
    torch.manual_seed(148281)
    z=torch.randn((40,WIDTH),device=device)
    z[:,27]=torch.arange(40,device=device)%3
    z[:,28]=1.
    z[:,LENGTH]=torch.arange(40,device=device)%TYPES
    z[:3,:27]=0.
    z[:,LENGTH+1:]=z[:,LENGTH+1:].abs()
    for name in NEW:
        model=factory(name).to(device)
        loss=objective(model,z)
        loss.backward()
        assert torch.isfinite(loss)
        for k,q in model.named_parameters():assert q.grad is not None and q.grad.isfinite().all(),k
        x=z[:,:LENGTH]
        v,p=model.scores(x)
        w=certificate(p,model.book)
        torch.testing.assert_close(v,w[:,:N]-w[:,N:2*N],rtol=1.e-5,atol=3.e-6)
        b=model.path(x)
        mass=b.flatten(1).softmax(1).view_as(b)
        m=amount(mass.sum(1),model.book)
        floor=torch.stack([amount(q.softmax(1),model.book)for q in b.unbind(1)],1).amin(1)
        torch.testing.assert_close(v,m+model.eta*(floor-m),rtol=1.e-5,atol=3.e-6)
        torch.testing.assert_close(p.sum(2),torch.ones_like(v))
        print("verified",name,float(loss))


if __name__=="__main__":verify(sys.argv[1]if len(sys.argv)>1 else "cpu")
