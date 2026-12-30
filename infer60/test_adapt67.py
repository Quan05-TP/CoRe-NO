"""Validate accelerator paths against independent array code before data access."""
import sys
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import design
from . import adapt67 as a,history67 as h


def check(device):
    configure()
    torch.manual_seed(834736)
    def rand(*s):return torch.randn(*s,device=device,dtype=torch.double)
    def cpu(v):return v.detach().cpu().numpy()
    def close(v,desired,tol=1.e-7):
        np.testing.assert_allclose(cpu(v),desired,rtol=tol,atol=tol)
    b=4
    x=rand(b,64,75)
    y=rand(b,64,16)
    q=rand(b,5,75)
    model=.72*y+rand(b,64,16)
    new=rand(b,5,16)
    z=design(14)[2]
    bank=a.Bank(x,z)
    held,forecast=bank.use(y,bank.query(q))
    out,diag=a.evaluate(bank,q,y,model,new)
    assert torch.isfinite(diag).all()
    for j in range(b):
        ref=h.Bank.build(cpu(x[j]),z)
        close(bank.gram[j],ref.gram)
        for name in h.BLOCKS:close(bank.cv[name][j],ref.cv[name])
        panels,queries,power=ref.predict(cpu(y[j]),cpu(q[j]))
        for name in h.BLOCKS:close(held[name][j],panels[name])
        close(forecast[j],queries)
        res,weight,obj=h.evaluate_rules(cpu(y[j]),cpu(model[j]),queries,panels,ref,cpu(q[j]),cpu(new[j]))
        for k,p in res.items():close(out[k][j],p)
        close(diag[j,0,5],obj)
        close(diag[j,0,:2],weight[:2])
        close(a.local(x[:,:,:27],q[:,:,:27])[0][j],h.localized(cpu(x[j,:,:27]),cpu(q[j,:,:27])))
    print("independent fold inverse, stacking and analog decisions verified",flush=True)
    v=rand(b,64,6,75)
    v[:,:,:,:27]=x[:,:,None,:27]
    t=rand(b,64,6,16)
    a0,cost=a.heldout(z,v[:,:,2],y,t[:,:,2])
    assert (a0>=0).all()and (cost>=0).all()
    # The inference on side 0 cannot change if we only change another
    # target on side 0. The *measured* error does change on that target.
    altered=y.clone()
    altered[:,0]+=rand(b,16)*1.e4
    z0,_=a.heldout(z,v[:,:,2],altered,t[:,:,2])
    idx=[i for i in range(64)if i%8<4 and i!=0]
    torch.testing.assert_close(z0[:,idx],a0[:,idx])
    p=q[:,:,:27]
    order=a.decide(v,y,t,p,design(14))
    test=a.decide(v[:2],y[:2],t[:2],p[:2,:1],design(14))
    for u,w in zip(order,test):torch.testing.assert_close(u[:2,:1],w,atol=1.e-8,rtol=1.e-8)
    assert (order[0][:,:,0]==order[2].argmin(-1)).all()
    assert torch.equal(a.unsplit(a.split_half(v)),v)
    # Every degenerate case must get a purchase and a finite response.
    v.zero_()
    y.zero_()
    t.zero_()
    bank=a.Bank(v[:,:,0],design(4)[0])
    pred,aux=a.evaluate(bank,q,y,t[:,:,0],new)
    assert all(torch.isfinite(e).all()for e in [*pred.values(),aux])
    zero=a.decide(v,y,t,p,design(4))
    assert all(not e.any()for e in zero)
    print("nested spatial exclusion and all-zero controls passed",flush=True)


if __name__=="__main__":check(sys.argv[1]if len(sys.argv)>1 else "cpu")
