"""Independent full conditional algebra and information checks on small batches."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import transport as T, sense as S


def reference(bank,x,sites,k,t,rate):
    # Refit all conditional regressions from scratch on the realized
    # adaptively chosen subset at every step. No rank-one updates here.
    u=x[:67].astype(float)[None]
    lp=bank.posterior(u,t)[0]
    sel=np.argsort(-lp)[:k]
    u0=u.mean()
    scale=max(u.std(),1.e-10)
    mu=bank.transfer[sel]@((u[0]-u0)/scale)
    v=bank.residual[sel]
    logit=lp[sel]
    result=[]
    risks=[]
    for r in range(9):
        i=sites[:r]
        if r:
            gain=v[:,:,i]@np.linalg.inv(v[:,i,:][:,:,i])
            dev=(x[67+i].astype(float)-u0)/scale-mu[:,i]
            m=mu+(gain@dev[...,None]).squeeze(-1)
            a=v-gain@v[:,i,:]
        else:m,a=mu,v
        p=T.soft(logit[None])[0]
        y=p@m[:,288:]
        e=np.trace(a[:,288:,288:],axis1=1,axis2=2)+((m[:,288:]-y)**2).sum(1)
        risks.append((p@e)*scale**2)
        if r in (0,8):result.extend(y*scale)
        if r<8:
            j=sites[r]
            d=a[:,j,j]
            z=((x[67+j]-u0)/scale-m[:,j])/np.sqrt(d)
            logit-=rate*(.5*np.log(d)+2.5*np.log1p(.25*z*z))
    return np.array(result+risks)


@threadpool_limits.wrap(limits=1)
def check(bank,val,k=6,t=4.,rate=.65,device="cpu"):
    torch.set_num_threads(1)
    e=S.Engine(bank,device=device,k=k,t=t,rate=rate)
    x=val[np.arange(16)*209,:355].astype(float)
    for mode in ('Full','Original','Within','Prior','Between','Volume'):
        pred,sites=e.evaluate(x,mode,batch=7)
        np.testing.assert_allclose(pred,[reference(bank,w,j,k,t,rate) for w,j in zip(x,sites)],
                                   rtol=1.e-7,atol=1.e-10)
        # Replace all reports that were not requested with NaNs.
        # Reproduce decisions with different batch order and shape.
        hidden=np.full_like(x,np.nan)
        rows=np.arange(len(x))[:,None]
        hidden[:,:67]=x[:,:67]
        hidden[rows,67+sites]=x[rows,67+sites]
        y,j=e.evaluate(hidden[::-1].copy(),mode,batch=8)
        np.testing.assert_array_equal(j[::-1],sites)
        np.testing.assert_allclose(y[::-1],pred,rtol=1.e-10,atol=1.e-13)
        fixed,fj=e.evaluate(x,'Fixed',design=sites)
        np.testing.assert_array_equal(fj,sites)
        np.testing.assert_allclose(fixed,pred,rtol=1.e-10,atol=1.e-13)
        y,j=e.evaluate(.58-3.7*x,mode)
        np.testing.assert_array_equal(j,sites)
        np.testing.assert_allclose(y[:,:32],-3.7*pred[:,:32],rtol=1.e-8,atol=1.e-10)
        np.testing.assert_allclose(y[:,32:],3.7**2*pred[:,32:],rtol=1.e-8,atol=1.e-10)
        _,p=e.evaluate(x,mode,cap=4)
        assert (bank.inst.new[p].sum(1)<=4).all()
    return True
