"""Pre-outcome exterior arrays for a known *set* of possible lags.
No test signal enters this search or its training simulations.
"""
import numpy as np
from . import finite137 as f


def offsets(g,alt=False):
    w=f.rk.witness(g)
    x,y=abs(w["x"]),abs(w["y"])
    if alt:
        # Other distances, excluded from design and model fitting.
        x,y=(16,8)if g==14 else (6,3)
    return np.array([[a,b*s]for (a,b)in ((x,y),(y,x))for s in (1,-1)],int)


def key(v):return np.abs(v[...,0]*199+v[...,1])


def geometries(home,g,count=4):
    old,cover=f.arrays(home,g)
    v=offsets(g)
    t=np.array(f.l.CORE)
    pilot=old[:9]
    radius=36 if g==14 else 18
    allx=np.array([(x,y)for x in range(-radius,radius)for y in range(-radius,radius)
                   if max(abs(x+.5),abs(y+.5))>=g+1.5])
    # Candidate sites adjacent to a target or to an informative station,
    # plus exterior anchors and both old designs.
    def moves(a):return (a[:,None]+np.r_[v,-v][None]).reshape(-1,2)
    def trim(a):
        q=np.abs(a+.5).max(1)
        return np.unique(a[(q<radius)&(q>=g+1.5)],axis=0)
    focus=trim(np.r_[moves(t),pilot])
    bank=trim(np.r_[focus,moves(focus),old,cover,allx[::17]])
    codes={tuple(x):i for i,x in enumerate(bank)}
    # targets are never adjacent at the admitted lags. Each carrier
    # column links to at most one target for a fixed lag here.
    a=(key(t[:,None]-bank[None])[...,None]==key(v)).sum(0)
    assert a.max()==1
    b=key(bank[:,None]-bank[None])[...,None]==key(v)
    seed=[codes[tuple(x)]for x in pilot]
    def search(m,r):
        rng=np.random.default_rng(13810000+131*g+r)
        ids=seed.copy()
        remain=np.ones(len(bank),bool)
        remain[ids]=False
        links=a[ids].sum(0)
        contrasts=b[ids].sum(0)
        edges=contrasts[ids].sum(0)//2
        while len(ids)<33:
            q=links+a
            e=edges+contrasts
            if m=="Retain":z=np.log1p(q)
            if m=="Diagnose":z=np.log1p(e)
            if m=="Joint":z=np.log1p(q*(1.-np.exp(-.85*e)))+.025*np.log1p(q+e)
            if m=="Robust":z=np.log1p(q*(1.-np.exp(-.16*e)))+.025*np.log1p(q+e)
            # Make it feasible to obtain a gain for each hypothesis
            # before greedy joint selection. Otherwise a second direction
            # can have zero marginal value at both of its first two sites.
            if m in ("Joint","Robust")and links.min()==0:
                z=np.log1p(q)
            s=z.mean(1)+.33*z.min(1)
            s[~remain]=-np.inf
            w=np.argmax(s+rng.gumbel(size=len(s))*(.002*(r+1)))
            links+=a[w]
            edges+=contrasts[w]
            contrasts+=b[w]
            ids.append(w)
            remain[w]=False
        return bank[ids]
    yield "Dense",old
    yield "Complete",cover
    for mode in ("Retain","Diagnose","Joint","Robust"):
        for r in range(count):
            sites=search(mode,r)
            assert len(set(map(tuple,sites)))==33
            np.testing.assert_array_equal(sites[:9],pilot)
            yield mode+str(r),sites


def bank(g,sites,alt=False,coefficient=.42):
    v=offsets(g,alt)
    t=np.array(f.l.CORE)
    full=np.r_[sites,t]
    # 4 orientations x 2 signs. Known zero mean.
    E=(key(full[:,None]-full[None])[None]==key(v)[:,None,None]).astype(float)
    theta=np.r_[E,-E]*coefficient
    K=np.eye(len(full))+theta
    assert np.linalg.eigvalsh(K).min()>=1.-2*coefficient-1.e-9
    return K,E
