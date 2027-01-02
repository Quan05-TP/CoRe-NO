"""Check every feedback arm on artificial observations on the compute host."""
import torch
from feedback528 import Feedback,KINDS
from fit522 import Pair
from spectral import Resolver

def test():
    torch.manual_seed(9573)
    torch.set_num_threads(1)
    H=torch.randn(64,256*256)*.004
    R=Resolver(H,H,torch.zeros(64),torch.ones(64))
    h=torch.randn(2,20,256,256)*.08
    a=torch.randn(2,13)
    v=torch.randn(2,64)*.08
    src=Pair(h,torch.cat([a,v],1))
    y=torch.rand(2,256,256)
    for arm in KINDS:
        m=Feedback(R,arm,torch.tensor(.08),8,2)
        q=src.float()
        o,e,r=m.loss(q,y,.018,.08)
        o.backward()
        assert all(torch.isfinite(p.grad).all()for p in m.parameters())
        with torch.no_grad():
            t=m(q)[0]
            assert t.shape==y.shape
            assert torch.equal(t,m.compute(h,a,v,1-y)[0][0])
            assert torch.isfinite(t).all()
        print(arm,round(float(o),6),round(float(e),6),flush=True)
    print('feedback OK',len(KINDS))

if __name__=='__main__':test()
