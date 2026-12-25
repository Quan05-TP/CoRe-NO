"""Known-law upper and lower controls on recovering an interior response.

All test functions are exact smooth solutions on a continuous periodic
square. They are generated independently of the production task. Answers
are used for diagnosis only. In particular no null component is fitted to
confuse a particular method.
"""
import numpy as np
from . import plan as A


def output_grid():
    x,y=np.mgrid[8:12,8:12]
    return np.stack((x.ravel(),y.ravel(),np.ones(16)),axis=1)


def modes(width):
    u,v=np.mgrid[-width:width+1,-width:width+1]
    take=((u>0)|((u==0)&(v>0)))&((u*u+v*v)<=width**2)
    return 2*np.pi/20*np.stack((u[take],v[take]),axis=1)


def design(law,width,tempo=1.):
    k=modes(width)
    spectral=(k*k).sum(1)
    envelope=(1.+spectral/.21)**(-.64)
    u=A.I.sites()[A.I.arrays()[A.MODE]]
    r=output_grid()
    assert u.shape==(75,3) and np.max(u[:,2])==0
    assert not (((u[:,:2]>=5)&(u[:,:2]<15)).all(1)).any()
    def eval_field(pts):
        g=pts[:,:2]@k.T
        t=tempo*pts[:,2:]
        if law=="sound":
            # Independent position and momentum for each wavevector.
            omega=1.16*np.sqrt(spectral)
            f=np.concatenate([g+t*omega,g-t*omega],axis=1)
            val=np.exp(1j*f)*np.tile(envelope,2)/np.sqrt(2.)
        elif law=="transport":
            # Periodic convection-diffusion of a passive scalar. This
            # does not model Rayleigh-Benard momentum-temperature feedback.
            drift=k@np.array([.37,-.64])
            val=np.exp(1j*(g-t*drift)-.035*spectral*(t+4.*tempo))*envelope
        else:
            raise ValueError(law)
        return np.concatenate([val.real,val.imag],axis=1)/np.linalg.norm(envelope)
    h=eval_field(u)
    b=eval_field(r+[0.,0.,1.])-eval_field(r)
    return h,b


def split(h,b,eps=1.e-11):
    u,s,v=np.linalg.svd(h,full_matrices=True)
    n=int((s>eps*s[0]).sum())
    fit=v[:n]
    dark=v[n:]
    d=b@dark.T
    # Right singular vectors of the hidden *response*, not the input.
    q,sv,w=np.linalg.svd(d,full_matrices=False)
    return fit,dark,n,s,sv


def twins(law,width,tempo=1.,count=64,seed=310069):
    h,b=design(law,width,tempo)
    f,d,n,s,sig=split(h,b)
    rng=np.random.default_rng(seed)
    coeff=rng.standard_normal((count,h.shape[1]))
    common=(coeff@f.T)@f
    hidden=(coeff@d.T)@d
    a=common+hidden
    c=common-hidden
    x=common@h.T
    v=common@b.T
    z=hidden@b.T
    # Both solutions must individually reproduce one common stored row.
    residual=max(abs(a@h.T-x).max(),abs(c@h.T-x).max())
    assert residual<5.e-10
    np.testing.assert_allclose(a@b.T,v+z,atol=2.e-12)
    np.testing.assert_allclose(c@b.T,v-z,atol=2.e-12)
    np.testing.assert_allclose(h@d.T,0.,atol=5.e-10)
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),np.linalg.norm(c,axis=1),atol=1.e-10)
    # Supply exactly one row per pair, with no independent float32 rounding.
    y=np.stack([v+z,v-z],1)
    total=np.square(b).sum()
    floor=np.square(b@d.T).sum()
    vals=dict(law=law,width=width,tempo=tempo,modes=h.shape[1],rank=n,
              nullity=len(d),largest=float(sig[0])if len(sig)else 0.,
              invisible=floor/total,max_input_gap=residual,
              independent_response=int((sig>1.e-10*np.linalg.norm(b)).sum()),
              condition=s[0]/s[n-1])
    return x.astype("f4"),v,y,vals


def rms(a):
    return np.sqrt(np.mean(np.square(a),axis=-1))


def score(p,y):
    # One prediction receives both symmetric continuations, without
    # either target being available at prediction. Compute both losses.
    p=p.astype(float)
    assert p.shape==y[:,0].shape and y.shape[1:]==(2,16)
    v=y.mean(1)
    half=(y[:,0]-y[:,1])*.5
    err=rms(p[:,None]-y)
    ref=rms(y)
    np.testing.assert_allclose(np.square(err).mean(1),rms(half)**2+rms(p-v)**2,
                               rtol=1.e-10,atol=1.e-12)
    assert np.all(err.mean(1)+1.e-10>=rms(half))
    return dict(rmse=err.mean(),hold=ref.mean(),floor=rms(half).mean(),
          skill=100.*(1.-err.mean()/ref.mean()),ceiling=100.*(1.-rms(half).mean()/ref.mean()),
          invisibleMSE=(rms(half)**2).mean(),decisionMSE=(rms(p-v)**2).mean(),
          win=(err<ref).mean(),both=(err<ref).all(1).mean(),neither=(err>=ref).all(1).mean())


def suites():
    for law in ("sound","transport"):
        for w in (2,4,6,8):
            for tempo in (.5,1.,1.5):
                yield twins(law,w,tempo,seed=312333+w)


def check():
    for x,v,y,q in suites():
        a=score(v,y)
        np.testing.assert_allclose(a["skill"],a["ceiling"],atol=1.e-9)
        assert x.shape==(64,75) and np.isfinite(x).all() and x.dtype==np.float32
        if q["width"]==2:assert q["invisible"]<1.e-11
        if q["width"]>=6:assert q["invisible"]>1.e-4
        if q["tempo"]==1.:
            print(q["law"],q["width"],q["modes"],q["rank"],q["independent_response"],
                  round(q["invisible"],4),round(a["ceiling"],3),q["max_input_gap"])
    return True


if __name__=="__main__":
    check()
