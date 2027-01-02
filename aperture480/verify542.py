"""Algebra and isolation tests for receiver-space extraction, on the cluster."""
import math
import torch
from transfer542 import Steering,STEER,slope,residual,aswave,asvector,normals,capacity
from spectral import Resolver
from fit522 import Pair

def test():
    torch.manual_seed(347111)
    torch.set_num_threads(2)
    a=torch.arange(32,dtype=torch.double)*(math.pi/16)
    theta=torch.stack([a,301.-a,.2*torch.ones_like(a)],1)
    Q=normals(theta)
    assert (Q-Q.T).abs().max()<1.e-12 and (Q@Q-Q).abs().max()<1.e-12
    assert abs(float(Q.trace())-2.)<1.e-10 and sum(map(capacity,STEER))==4
    f=torch.arange(320,dtype=torch.double)
    w=f*(2*math.pi/2030.)
    mask=((f//12)%2==0).double()
    s=torch.randn(3,32,320,dtype=torch.complex128)
    delay=torch.randn(3,32,1,dtype=torch.double)*.11
    gain=torch.randn_like(delay)*.03
    r=s*(gain-1j*w*delay)
    t,g,_,_=slope(s,r,w,mask,0.)
    assert (t-delay).abs().max()<1.e-6 and (g-gain).abs().max()<1.e-6
    assert torch.equal(aswave(asvector(r)),r)
    # A target frequency cannot change its own held-out fit.
    u=torch.randn_like(r)*mask
    v=residual(s,r+u,w,mask,Q,'cross')-residual(s,r,w,mask,Q,'cross')
    assert ((v-u)*mask).abs().max()<1.e-10
    z=residual(s,r,w,mask,Q,'protect')
    q=((r-z)/s)[:,:,1:]
    assert (Q@(q.imag/w[1:])).abs().max()<1.e-9 and q.real.mean(1).abs().max()<1.e-9
    zero=torch.zeros_like(s)
    assert torch.equal(residual(zero,r,w,mask,Q,'protect'),r)
    print('timing, gain, split, reference, translation and zero-mode checks passed',flush=True)
    # 16 frequencies ensure both folds participate in this small fixture.
    m=32*16*2
    H=torch.randn(m,256*256)*.0008
    op=Resolver(H,H,torch.randn(m)*.01,torch.ones(m))
    h=torch.randn(2,20,256,256)*.05
    v=torch.randn(2,m+13)*.08
    inp=Pair(h,v).float()
    y=torch.rand(2,256,256)
    for mode in STEER:
        net=Steering(op,mode,torch.tensor(.08),theta,8,2)
        obj,err,risk=net.loss(inp,y,.018,.0)
        obj.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        with torch.no_grad():
            a=net(inp)
            b=net.compute(h,v[:,:13],v[:,13:].contiguous(),1.-y)[0]
            assert all(torch.equal(p,q)and torch.isfinite(p).all()for p,q in zip(a,b))
        print('ok',mode,round(float(err),5),flush=True)
    print('steering verified',len(STEER),flush=True)
if __name__=='__main__':test()
