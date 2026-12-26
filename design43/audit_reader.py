"""Information, continuation and time-budget tests on synthetic small inputs."""
import numpy as np
import torch
from . import blocks as B,aperture as A,prolong as P,transport as T,arrangement as R
from . import reference as V,clock


def report(net,a,cap=8,forced=None):
    w=T.Queries(a[:,67:])
    f,g,v,p=B.observe(net,a[:,:67],w.ask,forced=forced,cap=cap)
    idx=w.design()
    assert (idx>=8).sum(1).max()<=cap
    return f,g,v,p,idx


@torch.no_grad()
def replay(net,a):
    net.eval()
    for cap in (4,8):
        x=a[:,:355]
        f,g,v,p,idx=report(net,x,cap)
        assert all(torch.isfinite(y).all()for y in (f,v,p))
        assert torch.equal(net.loc[g].flatten(1),idx)
        clean=torch.full_like(x[:,67:],float("nan")).scatter_(1,idx,x[:,67:].gather(1,idx))
        z=torch.cat([x[:,:67],clean],1)
        for alt in (report(net,z,cap),report(net,z,cap,g),
                    [r.flip(0)for r in report(net,z.flip(0),cap)]):
            for u,h in zip(alt,(f,g,v,p,idx)):torch.testing.assert_close(u,h)
        # A zero innovation must not change the forecast even when
        # a new site is marked as used.
        b=torch.cat([x[:,:67],net.references(x[:,:67])],1)
        null,_,_,_,_=report(net,b,cap,g)
        assert torch.equal(null,null[:,:1].expand_as(null))
        # Sign/gain and offset are tested with forced designs too.
        y=-2.*x+.1
        h,j,s,t,i=report(net,y,cap,g)
        torch.testing.assert_close(-2.*f,h,atol=4.e-5,rtol=5.e-5)
    net.train()


def check():
    torch.set_num_threads(1)
    torch.manual_seed(433)
    x=torch.randn(48,371)
    net=P.Prolong(x,width=64)
    loss=net.loss(x,None)
    loss.backward()
    assert all(u.grad is not None and torch.isfinite(u.grad).all()for u in net.parameters())
    replay(net,x)
    p,v=B.layouts()
    c=(p>=8).sum(-1)
    assert (v&(c[:,None]+c<=4)).any(1).all()
    for i,layout in enumerate(R.layouts()):
        vals=x[:,67+layout]
        init=P.fill(x[:,:67],net.anchor.lag,'Predict')
        exact=R.complete(x[:,:67],vals,torch.as_tensor(R.representations()[0][i]),init)
        hit=torch.as_tensor(np.isin(np.arange(8),layout))
        torch.testing.assert_close(exact[:,hit],x[:,67:75][:,hit])
        torch.testing.assert_close(exact[:,~hit],init[:,~hit])
    old=R.Specialist(x,j=0)
    x1=V.Fixed("OrderHybrid",x)
    x1.reader.load_state_dict(old.reader.state_dict())
    torch.testing.assert_close(x1(x[:,:75]),old(x[:,:67],R.examples(x,0)),atol=4.e-5,rtol=4.e-5)
    assert clock.choose_cap([(128,2.),(256,4.),(384,6.)],128,4.)=={
        "time":(256,4.),"fixed":(128,2.)}
    print("OK",len(p),"groups",len(R.layouts()),"designs, gradients, replay, caps, zero, sign, fixed, clock")


if __name__=="__main__":check()
