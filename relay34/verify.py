"""Synthetic unit, measurability, rank and phase tests."""
from threadpoolctl import threadpool_limits
import torch
import numpy as np
from resolve31 import propagation as P
from . import continuation as C,geometry as G


def tests():
    torch.set_num_threads(1)
    torch.manual_seed(34103)
    G.verify()
    x=torch.randn(19,75)
    y=torch.randn(19,160)
    a,b=P.feature(y.numpy())
    t=b*np.conj(b[...,:1])
    v=np.stack([t.real,t.imag],-1)[...,1:,:].reshape(19,-1)
    np.testing.assert_allclose(C.phase(y.double()).numpy()*.25,v,atol=2.e-13)
    data=[torch.randn(84,4,235)for _ in range(3)]
    for style in C.TYPES:
        m=C.Reader(style,data,width=128)
        pred,extra=m(x)
        cost=C.loss(pred,y,extra,m)
        cost.backward()
        assert torch.isfinite(cost)
        for name,q in m.named_parameters():
            assert q.grad is not None and torch.isfinite(q.grad).all(),(style,name)
        with torch.no_grad():
            a=m(x[1:4])[0]
            assert (pred[1:4]-a).abs().max()<.001
            if style!="Native":
                q=m(x*.37+1.4)[0]
                assert (pred*.37-q).abs().max()<.001
            if style not in ("Static","Standing","Unlinked"):
                for o in range(4):
                    b,h=G.waves(style=style,orient=o)
                    s=m.free[o].numpy()
                    assert np.max(abs(b@s))<1.e-6
                    np.testing.assert_allclose(b@m.inverse[o].numpy().T,np.eye(55),atol=.000003)
        print(style,round(cost.item(),4),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):tests()
