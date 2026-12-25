"""CPU structural tests that do not access any benchmark history."""
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from . import subspace as Z


def checks():
    torch.manual_seed(344202)
    torch.set_num_threads(1)
    a=torch.randn(1500,328,dtype=torch.float64)
    cov=a.T@a/len(a)
    u,s,v,p=Z.solve(cov,160)
    expected=torch.linalg.solve(cov[:168,:168]+.007*torch.eye(168,dtype=cov.dtype),cov[:168,168:])
    torch.testing.assert_close((u*s)@v,expected,rtol=1.e-9,atol=1.e-10)
    assert p.min()>=0. and p.max()<=1.
    a=torch.randn(10,32)
    torch.testing.assert_close(Z.quarter(Z.quarter(a)),-a)
    bank=[torch.randn(300,4,235)for _ in range(3)]
    x=torch.randn(31,75)
    y=torch.randn(31,160)
    for k in Z.NAMES:
        net=Z.Reader(k,width=96,rank=16)
        if net.use:
            net.analysis.copy_(torch.randn_like(net.analysis)*.05)
            net.synthesis.copy_(torch.randn_like(net.synthesis)*.11)
            net.gain.fill_(1.)
            net.ident.fill_(.44)
        net.enc.white.copy_(torch.eye(168))
        pred,q=net(x)
        loss=Z.loss(pred,y,q,net)
        loss.backward()
        assert torch.isfinite(loss)
        for name,u in net.named_parameters():
            assert u.grad is not None and torch.isfinite(u.grad).all(),(k,name)
        net.eval()
        with torch.no_grad():
            y0=net(x[:1])[0]
            torch.testing.assert_close(y0,pred[:1],rtol=5.e-4,atol=2.e-4)
            assert net(torch.ones_like(x))[0].abs().max()<.0001
        if k=="UnitFree":
            torch.testing.assert_close(net(x*.125+.1)[0],pred*.125,rtol=.0003,atol=.0001)
    print("validated",len(Z.NAMES),"readers and full-rank identity")


if __name__=="__main__":
    with threadpool_limits(1):checks()
