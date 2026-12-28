"""Physical ambiguity examples for the 23+2 retrospective design.

The solutions are superpositions of compact C^3 plane pulses on the
infinite plane and smooth broad pilot waves at the same propagation
speed. The common trace can carry a clue to *where* a pulse could be
measured without revealing its unknown sign. The no-pilot control removes
that clue. The pulse templates are hidden from learned procedures.
"""
import numpy as np
from itertools import combinations,product
from .geometry import ACTIVE, CORE, PAIRS

SIGNS=np.array(list(product((-1.,1.),repeat=2)))
LOCATIONS=np.array(list(combinations(range(2,10),2)))
PRIORITIES=np.asarray(PAIRS)


def space(l):
    return np.array([(x+.5,y+.5,t)for t in l.times() for x,y in l.sites()]+
                    [(x+.5,y+.5,t)for t in (-1,0)for x,y in CORE])


def pulse(x):
    a=np.abs(x)
    return np.where(a<1.,np.cos(.5*np.pi*np.minimum(a,1.))**4,0.)


def front(l,v,angle,d):
    x,y,t=space(l).T
    return np.cos(angle[:,None])*x+np.sin(angle[:,None])*y-v[:,None]*t-d[:,None]


def generate(l,speed,count,rng,width=(.22,.68),rounds=200,batch=8192):
    # Match acceptance counts per location to prevent a preferred diagonal.
    groups=[[]for _ in range(8)]
    for _ in range(rounds):
        angle=rng.uniform(-np.pi,np.pi,batch)
        d=rng.uniform(-2.,2.,batch)
        w=rng.uniform(*width,batch)
        v=np.full(batch,speed)
        raw=front(l,v,angle,d)
        h=pulse(raw/w[:,None])
        b=h[:,:99].reshape(-1,3,33).max(1)
        dy=h[:,-16:]-h[:,-32:-16]
        u=dy-dy.mean(1,keepdims=True)
        energy=np.linalg.norm(u,axis=1)
        ok=((b[:,:25].max(1)==0.)&(b[:,25:].max(1)>.28)&
             ((b[:,25:]>0.).sum(1)==1)&(energy>.45))
        loc=b[:,25:].argmax(1)
        for i,g in enumerate(groups):
            if len(g)==count:continue
            for j in np.flatnonzero(ok&(loc==i))[:count-len(g)]:
                g.append([angle[j],speed,d[j],w[j],energy[j]])
        if min(map(len,groups))==count:return np.asarray(groups)
    raise RuntimeError(("insufficient template support",l,speed,width,list(map(len,groups))))


def fields(l,theta):
    a,c,d,w,en=theta.T
    s=front(l,c,a,d)
    h=pulse(s/w[:,None])/en[:,None]
    # A broad coherent component with the same direction, center and speed.
    # No sign enters it. Its amplitude and bandwidth do not encode a station ID.
    p=.15*np.cos(s*.213)+.09*np.sin(s*.511)+.073*np.sin(s*.114)
    return h,p


def pairs(l,templates,rng,repeats=4):
    # Equal count of each of 28 nontrivial designed locations.
    # All four signs of a pair belong to a single sampling unit.
    loc=np.tile(LOCATIONS,(repeats,1))
    i=rng.integers(0,templates.shape[1],size=loc.shape)
    theta=templates[loc-2,i]
    h,p=fields(l,theta.reshape(-1,5))
    return loc,h.reshape(len(loc),2,-1),p.reshape(len(loc),2,-1),theta


def observe(h,p,mode="pilot",noise=0.,seed=0):
    rng=np.random.default_rng(seed)
    if mode=="shuffled":
        p=p[rng.permutation(len(p))]
    elif mode=="none":p=0.*p
    elif mode!="pilot":raise ValueError(mode)
    ref=p.sum(1)
    field=ref[:,None]+np.einsum('uk,bkt->but',SIGNS,h)
    y=field[:,:,-16:]-field[:,:,-32:-16]
    o=field[:,:,:99].reshape(len(h),4,3,33)
    # A common measurement noise realization within the four paired signs.
    # Noise does not alter the hidden clean target.
    if noise:
        o=o+noise*rng.normal(size=(len(h),1,3,33))
    assert np.array_equal(o[:,:,:,:25],np.broadcast_to(o[:,:1,:,:25],o[:,:,:,:25].shape))
    return o,y


def certificate(l,loc,h,p):
    """Exact noiseless known-template Bayes risk for squared spatial error."""
    n=len(h)
    o,y=observe(h,p)
    a=h[:,:,:99].reshape(n,2,3,33).max(2)
    assert np.all(a[:,:,:25]==0.)
    assert np.all((a>0.).sum(2)==1)
    np.testing.assert_array_equal(a.argmax(2)-23,loc)
    foot=h[:,:,-16:]-h[:,:,-32:-16]
    target=foot-foot.mean(-1,keepdims=True)
    np.testing.assert_allclose(np.linalg.norm(target,axis=2),1.,atol=1.e-12)
    b=target[:,0]*target[:,1]
    coherent=b.sum(1)
    # If the two centered responses coincide, the conditional observations
    # can still determine both signs. Their sum then has three outcomes.
    seen=(PRIORITIES[None,:,:,None]==loc[:,None,None,:]).any(2)
    remaining=2-seen.sum(2)
    # Each sign has unit energy after centering, hence a 1/16 MSE contribution.
    np.testing.assert_allclose(remaining.mean(0).min(),1.5)
    np.testing.assert_allclose(remaining.mean(),1.6)
    assert np.all(remaining.min(1)==0)
    assert np.all(remaining[:,0]==2)
    centered=y-y.mean(-1,keepdims=True)
    residual=centered-centered.mean(1,keepdims=True)
    np.testing.assert_allclose(np.mean(residual**2,axis=(1,2)),2./16.,rtol=1.e-10)
    # Verify sign revelation and posterior means for all 45 choices using
    # the actual readings. Marginal predicted classes alone are insufficient.
    for i,act in enumerate(PRIORITIES):
        iq=o[:,:,:,act+23].reshape(n,4,6)
        same=(iq[:,:,None]==iq[:,None]).all(-1)
        counts=same.sum(-1)
        np.testing.assert_array_equal(counts,np.broadcast_to((2**remaining[:,i])[:,None],counts.shape))
        posterior=(same.astype('d')@centered)/counts[:,:,None]
        mse=np.mean((centered-posterior)**2,axis=(1,2))
        np.testing.assert_allclose(mse,remaining[:,i]/16.,atol=1.e-12)
    return dict(units=n,common=2/16.,original=float(remaining[:,0].mean()/16.),
                best_fixed=float(remaining.mean(0).min()/16.),
                uniform=float(remaining.mean()/16.),targeted=float(remaining.min(1).mean()/16.),
                max_pulse_correlation=float(np.max(np.abs(coherent))))


def validation():
    rng=np.random.default_rng(534732)
    reports=[]
    for l in ACTIVE:
        for speed in (.47,.83,1.21):
            templates=generate(l,speed,10,rng)
            loc,h,p,_=pairs(l,templates,rng,4)
            reports.append(dict(gap=l.gap,step=l.step,speed=speed,**certificate(l,loc,h,p)))
    return reports


if __name__=="__main__":
    import json
    print(json.dumps(validation(),indent=2,allow_nan=False))
