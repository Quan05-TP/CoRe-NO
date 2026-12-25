"""Reproduce the temperature integration audit using training suffix 42 only."""
from pathlib import Path
import numpy as np
import json
from . import boussinesq as B


def check(where,dest):
    # All panel widths use these same native cell averages.
    cut=.6*np.arange(1,6)
    gaps=(.03,.075,.15)
    ts=lambda c,d,s:round(200.*(c+d*s))
    steps=sorted({ts(c,d,i)for d in gaps for i in range(-4,3)for c in cut})
    def run(size,fac):
        t=[i*fac for i in steps]
        a,_=B.simulate(file,ra,t,.005/fac,size)
        return np.stack([a[i]for i in t]),np.stack([
             a[ts(c,d,2)*fac]-a[ts(c,d,1)*fac]for d in gaps for c in cut])
    def norm(x):return float((x*x).mean()**.5)
    results=[]
    for ra in B.RA:
        file=where/B.path(ra,42)
        rows=[((80,144),1,[((80,144),2),((96,192),1),((112,240),2)])]
        if ra==1000000:rows.append(((112,240),2,[((112,240),4),((144,288),2),((144,288),4)]))
        for method,s,checks in rows:
            a,b=run(method,s)
            for size,fac in checks:
                v,w=run(size,fac)
                results.append(dict(ra=ra,ref=size,dt=.005/fac,level=norm(a-v),
                      delta=norm(w),abs=norm(w-b),relative=norm(w-b)/norm(w)))
    dest.write_text(json.dumps(results,indent=2)+"\n")


def test_solver():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        c=B.Channel(100000,.001)
        b,d=B.bases(64)
        z=np.array([-1.,1.])
        for u in (b,d,B.C.chebder(b)):
            np.testing.assert_allclose(B.C.chebvander(z,len(u)-1)@u,0.,atol=1.e-10)
        v=np.zeros((60,48),complex)
        h=np.zeros(62)
        t=np.zeros((62,48),complex)
        s=v,h,t
        # The linear conduction profile has no discrete buoyant motion.
        a,p=c.step(s)
        assert all(not np.any(u)for u in (*a,*p))
        np.testing.assert_allclose(c.cells(a).mean(),1.5)
        g=np.random.default_rng(38098)
        for r in (v,t):
            r[:5,1:6]=.033*(g.normal(size=(5,5))+1j*g.normal(size=(5,5)))
        h[:5]=g.normal(size=5)*.12
        # The projected nonlinear terms conserve velocity energy and
        # scalar variance. Subtract only buoyancy and background slope.
        f,u,q=c.tendencies(s)
        x,y,z=c.fields(s)
        k=np.arange(1,48)
        q=q-.5*c.Dt@x
        f=f[:,1:]/(k*k)-c.Bt@z[:,1:]
        pe=2.*np.vdot(v[:,1:],f).real+u@h
        ph=2.*np.vdot(t[:,1:],q[:,1:]).real+np.vdot(t[:,0],q[:,0]).real
        np.testing.assert_allclose([pe,ph],0.,atol=1.e-9)
        a=c.cells(s)
        b=c.cells(s,nz=120,nx=360)
        np.testing.assert_allclose(a,b.reshape(60,2,180,2).mean((1,3)),atol=1.e-11)
    print("no slip, conduction, nonlinear energy and area integrals verified")
