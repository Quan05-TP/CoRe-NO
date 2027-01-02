"""CPU regression, algebra and derivative fixtures on the cluster."""
import math
import torch
from spectral import Resolver
from fit522 import Pair
from lag545 import NT,Align,Lag,LAGS,aswave,asvector,scalar_shift,adjust
from verify544 import check

def fixtures():
    torch.manual_seed(987526)
    torch.set_num_threads(1)
    check()
    head=Align(320).double()
    z=torch.polar(torch.rand(2,32,320,dtype=torch.float64)+.2,torch.randn(2,32,320,dtype=torch.float64))
    delays=torch.linspace(-7.5,7.5,32,dtype=torch.float64)[None,:,None].expand(2,-1,-1)
    y=z*scalar_shift(delays,head.w)
    peak=head.peak(head.lag(y,z))
    assert (peak-delays).abs().max()<.20, float((peak-delays).abs().max())
    assert head.peak(head.lag(z,z)).abs().max()<1.e-6
    alt=Align(320,True).double()
    scramble=alt.peak(alt.lag(y,z))
    assert (scramble-delays).abs().mean()>1.
    H,taps,d=head(y,z,'lag')
    assert H.abs().min()>=.56-1.e-6 and H.abs().max()<=1.44+1.e-6
    assert torch.allclose(adjust(y,torch.ones_like(H)),y)
    assert (adjust(y,H)-z).norm()<(y-z).norm()
    a=torch.randn(2,32,320,dtype=torch.complex128)
    assert torch.allclose((asvector(H*z)*asvector(a)).sum(),(asvector(z)*asvector(H.conj()*a)).sum())
    # A five-mode field fixture checks the sign of the nuisance Schur gain.
    N,K,M=29,5,19
    A=torch.randn(M,N,dtype=torch.float64)
    J=torch.randn(M,K,dtype=torch.float64)
    D=torch.cat([A,J],1)
    I=torch.eye(M,dtype=A.dtype)
    R=torch.diag(torch.rand(K+N,dtype=A.dtype)+.1)
    H=D.T@D+R
    direct=torch.linalg.solve(H,D.T)[:N]
    S0=torch.linalg.inv(H[:N,:N])
    G=S0@A.T@J
    T=I-A@S0@A.T
    S=J.T@T@J+R[N:,N:]
    gain=S0@A.T-G@torch.linalg.solve(S,J.T@T)
    wrong=(S0+G@torch.linalg.solve(S,G.T))@A.T
    assert (gain-direct).norm()<1.e-11 and (wrong-direct).norm()>.01
    assert (S0+G@torch.linalg.solve(S,G.T)-torch.linalg.inv(H)[:N,:N]).norm()<1.e-11
    print('lag tests',float((peak-delays).abs().max()),float((scramble-delays).abs().mean()),
          'profiled gain',float((gain-direct).norm()),float((wrong-direct).norm()),flush=True)
    m=32*16*2
    mat=torch.randn(m,256*256)*.0006
    op=Resolver(mat,mat,torch.randn(m)*.01,torch.ones(m))
    x=torch.randn(1,20,256,256)*.05
    v=torch.randn(1,m+13)*.08
    q=Pair(x,v).float()
    target=torch.rand(1,256,256)
    for mode in LAGS:
        net=Lag(op,mode,torch.tensor(.08),8,2)
        loss,err,risk=net.loss(q,target,.018,1.)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(a.grad is not None and torch.isfinite(a.grad).all()for a in net.parameters())
        if mode!='lag-prior':
            assert sum(float(a.grad.abs().sum())for a in net.instrument.parameters())>0.
        with torch.no_grad():
            p=net(q)
            b=net.compute(x,v[:,:13],v[:,13:].contiguous(),1.-target)[0]
            assert all(torch.equal(a,c)and torch.isfinite(a).all()for a,c in zip(p,b))
        print('finite, hidden target invariant',mode,round(float(err.detach()),5),flush=True)
    print('lag verified',len(LAGS),flush=True)
if __name__=='__main__':fixtures()
