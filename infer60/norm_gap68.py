"""Exact population risk ratio for an unidentified covariance sign.

A separate, entirely geometric study. Each world has spectrum
1 +/- 2*rho*cos(omega.h). The test packet is a fresh sample. Auxiliary
observations share a stationary law, not a random realization with it.
"""
import numpy as np
from pathlib import Path
import sys
from scipy.integrate import quad
from scipy.special import gammaln
from .grid68 import TARGET,GAPS,NAMES,layout,source_book
from .lag68 import code,lags,canonical
from .placement68 import requirements,charges,graphs,binary,by_mask
from .registry import ar,table

RHO=.45
DIM=15


def radius(s):
    """Expected Euclidean norm of a centered normal with eigenvalues s.

    Apply the Laplace identity with t=u**2/(1-u)**2, then subtract the
    exponential via expm1 for the removable singularity at u=0.
    """
    s=np.asarray(s,dtype='d')
    assert s.ndim==1 and s.min()>0.
    def f(u):
        if u<=0:return s.sum()
        if u>=1:return 1.
        t=(u/(1-u))**2
        return -np.expm1(-.5*np.log1p(2.*t*s).sum())/(u*u)
    val,err=quad(f,0.,1.,epsabs=1.e-12,epsrel=2.e-13)
    assert err<1.e-10
    return val/np.sqrt(np.pi)


def bounds(s,steps=12):
    """Independent negative binomial expansion on the unit sphere.

    1 - E sqrt(1-U) = sum c_k E U^k where c_1=1/2 and all c_k>0.
    U is a quadratic form on a uniform direction, with coefficients s.
    Compute spherical moments from the generating function.
    """
    s=np.asarray(s,dtype='d')
    assert len(s)==DIM and s.min()>=0. and s.max()<1.
    # If D~Dirichlet(1/2,...,1/2), [t^k]prod(1-s_i t)^(-1/2)
    # equals (d/2)_k E[(s.D)^k]/k!
    a=[1.]
    coef=.5
    rem=1.
    ratio=1.
    total=0.
    for k in range(1,steps+1):
        a.append(.5*sum(a[k-j]*np.sum(s**j)for j in range(1,k+1))/k)
        ratio*=k/(DIM/2.+k-1.)
        moment=a[-1]*ratio
        total+=coef*moment
        rem-=coef
        coef*=(k-.5)/(k+1.)
    return total,total+max(0.,rem)*s.max()**(steps+1)


def block(plan,h):
    """Construct the two covariance matrices and check the Schur law."""
    d=code(TARGET[:,None]-plan[None])
    p=np.eye(16)-1./16
    pt=np.hstack((-p,p))
    px=np.eye(len(plan))-1./len(plan)
    assert h not in set(code(TARGET[:,None]-TARGET[None]).flat)
    assert h not in set(code(plan[:,None]-plan[None]).flat)
    b=pt@(d==h)@px
    sites=np.vstack((plan,TARGET))
    visible=np.eye(len(sites))
    adjacent=code(sites[:,None]-sites[None])==h
    result=[]
    for sign in (-1.,1.):
        cov=visible+sign*RHO*adjacent
        assert np.linalg.eigvalsh(cov).min()>=1.-2.*RHO-1.e-12
        a=px@cov[:75,:75]@px
        c=pt@cov[75:,75:]@pt.T
        u=pt@cov[75:,:75]@px
        np.testing.assert_allclose(a,px,atol=1.e-13)
        np.testing.assert_allclose(c,2.*p,atol=1.e-13)
        np.testing.assert_allclose(u,sign*RHO*b,atol=1.e-13)
        result.append(c-u@np.linalg.pinv(a,rcond=1.e-10)@u.T)
    np.testing.assert_allclose(*result,atol=1.e-12)
    vals=np.linalg.eigvalsh(result[0])
    assert abs(vals[0])<1.e-12 and vals[1]>0. and vals[-1]<2.+1.e-11
    return b,vals[1:]


def run(g):
    plans=layout("Dispersive",g)
    sites,x,y=source_book("Dispersive",g)
    base,fees=charges(sites,x,y)
    need=set().union(*(s for q in plans for s in requirements(q)))
    known,active=graphs(sites,x,y,need)
    p=np.eye(16)-1./16
    pt=np.hstack((-p,p))
    bench=2.*np.exp(gammaln((DIM+1)/2.)-gammaln(DIM/2.))
    assert abs(bench-radius(np.full(DIM,2.)))<1.e-11
    out=[]
    for tag,row in zip(NAMES,plans):
        d=code(TARGET[:,None]-row[None])
        for access,seen in (("Packet",lags(row)),("Bank",known)):
            missing=set(d.flat)-seen
            info=dict(gap=g,layout=tag,access=access,unmeasured=len(missing))
            if not missing:
                out.append(dict(**info,identified=1))
                continue
            def value(h):
                a=pt@(d==h)
                return float(np.sum((a-a.mean(1,keepdims=True))**2))
            energy,h=max((value(h),h)for h in missing)
            b,vals=block(row,h)
            lag=canonical((TARGET[:,None]-row[None])[d==h][0])
            assert int(code(lag))==h
            reduction=1.-radius(vals)/bench
            lower,upper=bounds((1.-vals/2.).clip(0.),steps=24)
            assert lower-2.e-13<=reduction<=upper+2.e-13
            amount=RHO**2*energy/(DIM*2)
            np.testing.assert_allclose(np.sum(b*b),energy,rtol=1.e-10)
            assert 0.<amount*.5-1.e-12<=reduction<=amount+1.e-12
            assert h in known or h in active
            if h in known:
                price=0
                mask=0
            else:
                covers=np.flatnonzero(binary(active[h]))
                mask=covers[np.argmin(fees[covers])]
                price=fees[mask]
                assert price>0.
                ids=np.union1d(x,y[:,:,by_mask(mask)])
                assert h in lags(sites[ids][sites[ids,2]<10])
            out.append(dict(**info,identified=0,dx=int(lag[0]),dy=int(lag[1]),dt=int(lag[2]),lag_code=int(h),
                 norm_gap=reduction,lower=lower,upper=upper,squared_gap=amount,oracle_ratio=1.-reduction,
                 added_to_bank=int(price),price=int(price)+base,mask=format(int(mask),"04x")))
            print("pair",g,tag,access,h,"norm",reduction,"extra",price,flush=True)
    return out


def release(dst):
    labels=[r for g in GAPS for r in run(g)]
    assert len(labels)==24
    assert {k for q in labels for k in q}==set(labels[0])
    f=Path(dst)/"norm.csv"
    table(f,labels)
    print("checked",len(labels),ar.stamp(f),flush=True)


if __name__=="__main__":release(sys.argv[1])
