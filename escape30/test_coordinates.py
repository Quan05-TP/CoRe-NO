"""Numerical checks of restricted decisions against the ambient risk."""
import torch
from scipy.optimize import minimize
from . import coordinates as C,decision as D


def test():
    gen=torch.Generator().manual_seed(781039)
    def r(*shape):
        return torch.randn(*shape,dtype=torch.float64,generator=gen)
    m,n,d,k=96,42,16,9
    x=r(m,n,d)
    x[::2,0]=0.
    w=r(m,n).softmax(1)
    frame=torch.linalg.qr(r(m,d,k)).Q.transpose(1,2)
    frame[::3,3:]=0.
    frame[::7]=0.
    live=(D.norm(frame)>.5).double()
    # The reference can be nonzero, work throughout in residuals to b.
    origin=r(m,d)
    target=x+origin[:,None]
    f=frame[:,None].expand(-1,n,-1,-1).flatten(0,1)
    c=C.coordinates(x.flatten(0,1),f).reshape(m,n,-1)
    trial=C.project(r(m,k+1))
    trial[:,:k]*=live
    base=torch.zeros_like(trial)
    close=lambda a,b:torch.testing.assert_close(a,b,rtol=2.e-11,atol=2.e-12)
    close(D.risk(c,w,trial),D.risk(target,w,origin+C.render(trial,frame)))
    g,p,_,_=D.limits(target,w,origin)
    u,atom,slope,radius=C.recover(c,w,base)
    close(u[:,:k],(g[:,None,:]*frame).sum(2))
    close(p,atom)
    for left,right in zip(D.frontier(c,w,base,trial),
        D.frontier(target,w,origin,origin+C.render(trial,frame))):
        close(left,right)
    assert (D.frontier(c,w,base,trial)[2]<=radius+1.e-11).all()
    z=r(m,n,k+1)
    z[:,:,-1].abs_()
    folded=C.cloud(z,frame)
    close(D.risk(folded,w,trial),D.risk(z,w,trial))
    eps=torch.linspace(.0,.31,m,dtype=x.dtype)
    result,gap=C.solve(c,w,base,eps,niter=96)
    gain,dist,threshold,worst=C.objective(c,w,base,result,eps)
    assert (worst>=-1.e-12).all()
    assert (threshold<=radius+1.e-10).all()
    assert (D.norm(result)[eps>=radius]<1.e-10).all()
    close(result[:,:k]*(1.-live),torch.zeros_like(live))
    floor=(c[:,:,-1]*w).sum(1)
    assert (D.risk(c,w,result)>=floor-1.e-11).all()
    # Compare to unconstrained optimization in the coefficients,
    # computing the objective independently in 16 original components.
    for j in range(32):
        def ambient(a):
            h=torch.as_tensor(a)@frame[j]
            return float((1.-eps[j])*D.risk(target[j],w[j],origin[j]+h)+eps[j]*D.norm(h))
        at=result[j,:k].numpy()
        opt=minimize(ambient,trial[j,:k].numpy(),method="BFGS",options={"gtol":2.e-8})
        assert ambient(at)-opt.fun<=gap[j]+1.e-9
    print("restricted",m,"active",int((worst>1.e-10).sum()),
          "max_gap",float(gap.max()),"numerical_checks",32)


if __name__=="__main__":
    test()
