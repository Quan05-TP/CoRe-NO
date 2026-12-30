"""A second solver for deleted folds, visibility and analytic minimax checks."""
import time
import numpy as np
from . import history67 as h,radius67 as r
from reach53.aperture import design


def check_bank():
    rng=np.random.default_rng(6744)
    x=rng.normal(size=(64,75))
    y=rng.normal(size=(64,16))
    q=rng.normal(size=(7,75))
    a=design(14)[2]
    bank=h.Bank.build(x,a)
    assert all(np.linalg.eigvalsh(g).min()>-1.e-8 for g in bank.gram)
    held,forecast,power=bank.predict(y,q)
    for name,folds in h.BLOCKS.items():
        for test in folds:
            train=np.setdiff1d(np.arange(h.H),test)
            for i,(kernel,lam) in enumerate(h.INDEX):
                g=bank.gram[h.KERNEL.index(kernel)]
                coeff=np.linalg.solve(g[np.ix_(train,train)]+lam*np.eye(len(train)),
                                      y[train]/bank.scale[train])
                expected=g[np.ix_(test,train)]@coeff*bank.scale[test]
                np.testing.assert_allclose(expected,held[name][test,i],atol=5.e-10)
            plus=y.copy()
            plus[test]+=rng.normal(size=(len(test),16))*5.e3
            changed=bank.predict(plus,q)[0]
            np.testing.assert_array_equal(changed[name][test],held[name][test])
    other=h.Bank.build(4.*x-40,a).predict(4.*y,4.*q-40)
    np.testing.assert_allclose(forecast*4,other[1],atol=3.e-7)
    np.testing.assert_allclose(power,other[2],atol=3.e-7)
    anchor=.7*y+rng.normal(size=y.shape)
    guess=rng.normal(size=(7,16))
    cand,w,loss=h.evaluate_rules(y,anchor,forecast,held,bank,q,guess)
    assert set(cand)=={"Guarded","Average","TimeStack","BothBest","TimeBest","SoftCV"}
    assert np.isclose(w.sum(),1.)and w.min()>=0. and loss>=0.
    assert np.isfinite(list(cand.values())).all()
    for keep in (0,6):
        v=q[[keep]]
        b=bank.predict(y,v)
        chosen=h.evaluate_rules(y,anchor,b[1],b[0],bank,v,guess[[keep]])[0]
        for k,s in cand.items():np.testing.assert_allclose(s[keep],chosen[k][0],atol=1.e-8)
    x[:]=1.
    bank=h.Bank.build(x,a)
    out=bank.predict(np.zeros_like(y),q)
    assert all(np.isfinite(u).all() for u in (*out[0].values(),out[1],out[2]))
    print("blocked kernel transfers, rescaling and row isolation passed",flush=True)


def check_radius():
    for rho in (.01,.1,.8):
        x=np.array([[1.,0.],[0.,1.]])
        z=np.array([1.,0.])
        lo,hi,coef,hvec=r.radius(x,z,[rho,2.])
        np.testing.assert_allclose([lo,hi],rho,atol=1.e-7)
        np.testing.assert_allclose(r.exact(x,z)[1],0.)
        # One coordinate is unobservable. The support ball constrains
        # only the other axis.
        x=x[:1]
        z=np.array([.5,1.])
        assert np.isclose(r.exact(x,z)[1],1.)
        b=min(rho,1./np.sqrt(5.))
        answer=b*.5+np.sqrt(1.-b*b)
        lo,hi,coef,hvec=r.radius(x,z,rho)
        np.testing.assert_allclose([lo,hi],answer,atol=1.e-6)
        assert np.linalg.norm(hvec)<=1.+1.e-10 and np.max(abs(x@hvec))<=rho+1.e-10
    print("analytic 2-D radii passed",flush=True)


if __name__=="__main__":
    start=time.monotonic()
    check_bank()
    check_radius()
    print("validation complete",time.monotonic()-start)
