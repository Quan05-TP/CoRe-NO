"""Exact adversarial and ordinary worlds from four withheld Fourier generators.

Only the construction and privileged certificates use the wave vectors,
coefficients and operators. All ordinary readers receive 75 scalar values.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr
from scipy.optimize import linprog
from reach53 import archive as ar
from reach53.aperture import contract,CORE,GAPS

TAGS=("plate","massive","internal","fractional")
WORLDS=("ordinary","silent","revealed","noisy")
CASES=128
MODES=168
SIGMA=.035
OFFSET=6055313


def norm(x):return np.sqrt(np.mean(x*x,axis=-1))


def family(tag,idx):
    g=np.random.default_rng(OFFSET+TAGS.index(tag)*100003+idx)
    # Nondimensional units. Spectral parameters are hidden, with no
    # coefficient, speed or geometry code in the observations.
    phi=g.uniform(0.,np.pi)
    theta=phi+g.normal(size=MODES)*g.uniform(.18,2.2)
    s=np.exp(g.uniform(np.log(.052),np.log(.85)))
    r=np.clip(s*np.exp(g.normal(size=MODES)*.53),.012,1.38)
    dx,dy=np.cos(theta)*r,np.sin(theta)*r
    speed=np.exp(g.uniform(-1.3,.86))
    decay=0.
    if tag=="massive":
        omega=np.sqrt((r*speed)**2+g.uniform(.025,1.25)**2)
    elif tag=="plate":
        omega=speed*r**2
    elif tag=="internal":
        omega=speed*dx/r
    elif tag=="fractional":
        omega=np.zeros(MODES)
        decay=speed*r**1.5
    else:raise ValueError(tag)

    def eval_at(points):
        x,y,t=points.T
        phase=(x[:,None]+.5)*dx+(y[:,None]+.5)*dy-(t[:,None]+4.)*omega
        raw=np.exp(1j*phase-(t[:,None]+4.)*decay)/np.sqrt(MODES)
        return np.column_stack((raw.real,raw.imag))
    return g,eval_at


def space(f):
    u,s,v=np.linalg.svd(f,full_matrices=False)
    # Components below the relative tolerance cannot be resolved with
    # float observations. Always verify actual packet residuals.
    active=s>2.e-12*s[0]
    return v[active],s[active]


def null(x,v):
    return x-(x@v.T)@v


def radius(f,h):
    v,_=space(f)
    q=null(h,v)
    u,s,w=np.linalg.svd(q,full_matrices=False)
    a=null(w[0],v)
    if np.linalg.norm(a)<1.e-5:
        a=null(np.eye(1,len(a),0)[0],v)
    return s[0]/4.,a/max(1.e-30,np.linalg.norm(a)),len(v)


def target(evaluate):
    p=np.asarray(CORE)
    h=evaluate(np.column_stack([p,np.zeros(16)]))-evaluate(np.column_stack([p,-np.ones(16)]))
    return h-h.mean(0,keepdims=True)


def witness(tag,index,g):
    rng,f=family(tag,index)
    h=target(f)
    q=contract()
    union=f(q["union"])
    ids=q["index"][GAPS.index(g)]
    z=union[ids]
    pilot=z[0,:27]
    used=union[np.unique(ids)]
    # Silent pair, and a pilot-null pair with maximum target response.
    # No archive row may be selected or rejected by a candidate reader.
    sa,hidden,r0=radius(used,h)
    sp,reveal,r1=radius(pilot,h)
    sv,_,rh=radius(h,h)
    assert sv<1.e-9 and 0<=sa<=sp+1.e-9
    assert np.max(np.abs(used@hidden))<1.e-8 or sa<1.e-8
    assert np.max(np.abs(pilot@reveal))<1.e-8 or sp<1.e-8
    residual=np.array([radius(plan,h)[0]for plan in z])
    # Restrict the nuisance background to the response nullspace.
    coeff=rng.normal(size=2*MODES)
    base=null(coeff,space(h)[0])
    assert norm(h@base)<1.e-9
    scale=np.sqrt(2.*MODES)
    extra=(z[:,27:]@reveal)*scale
    signal=norm(extra)
    standard_pair_risk=2.*ndtr(-np.linalg.norm(extra,axis=-1)/SIGMA)
    stats=np.r_[sa,sp,r0,r1,residual,signal,standard_pair_risk]
    noise=rng.normal(size=len(union))*SIGMA
    data=[]
    errors=[]
    for kind in WORLDS:
        if kind=="ordinary":
            whole=union@coeff
            truth=h@coeff
            values=np.stack((whole,-whole))
            answers=np.stack((truth,-truth))
            discrepancy=0.
        else:
            v=hidden if kind=="silent" else reveal
            change=scale*(union@v)
            back=union@base
            truth=scale*(h@v)
            idx=np.unique(ids)if kind=="silent"else ids[0,:27]
            discrepancy=np.max(np.abs(change[idx]))
            # Project numerical roundoff at exact matched sites to the same
            # stored float. The raw perturbation is retained and reported.
            change[idx]=0.
            if kind=="noisy":
                # Shared noise in paired worlds. Independent across observed
                # coordinates. The likelihood formula is for a single sign.
                back=back+noise
            values=back[None]+np.array([[1.],[-1.]])*change[None]
            answers=np.stack((truth,-truth))
        errors.append(discrepancy)
        data.append((values[:,ids],answers))
    x=np.stack([d[0]for d in data]).astype("f")
    y=np.stack([d[1]for d in data]).astype("f")
    assert x.shape==(4,2,6,75) and y.shape==(4,2,16)
    assert np.array_equal(x[1,0],x[1,1])
    assert np.array_equal(x[1:,0,:,:27],x[1:,1,:,:27])
    assert np.all(x[:,:,:,:27]==x[:,:,:1,:27])
    return x,y,stats,np.asarray(errors)


def finite_bounds(y,p):
    n=len(y)
    dist=norm(y[:,None]-y[None])
    i,j=np.triu_indices(n,1)
    c=np.eye(n)[i]+np.eye(n)[j]
    res=linprog(-dist[i,j],A_ub=c.T,b_ub=p,bounds=(0.,None),method="highs")
    assert res.success
    return -res.fun,(dist@p).min()


def algebra():
    rng=np.random.default_rng(73039)
    # Exact full row rank and noninjective maps with target-null nuisance.
    f=rng.normal(size=(7,19))
    m=rng.normal(size=(16,7))
    h=m@f
    assert radius(f,h)[0]<1.e-11
    j=rng.normal(size=(16,19))
    r,v,_=radius(f,j)
    assert norm(j@v)>0 and np.isclose(norm(j@v),r) and np.linalg.norm(f@v)<1.e-10
    a=radius(np.vstack([f,v]),j)[0]
    assert a<r
    # Conditional directional threshold. A rare positive outlier dominates
    # the mean but cannot reverse the sign of the norm minimizer.
    y=np.array([[-1.],[100.],[0.]])
    p=np.array([.65,.15,.2])
    assert (p@y[:,0])>0 and p@norm(y+.12)<p@norm(y)
    for n in (2,3,6):
        v=rng.normal(size=(n,16))
        p=rng.dirichlet(np.ones(n))
        lower,upper=finite_bounds(v,p)
        assert 0<=lower<=upper+1.e-10
        if n==2:assert np.isclose(lower,upper)
    print("limits pass",round(r,5),round(a,5),flush=True)


def run(dest,slot):
    if slot==0:algebra()
    for tag in TAGS:
        for gap in GAPS:
            out=dest/f"{tag}_{gap}_{slot}.npz"
            samples=[witness(tag,j,gap) for j in range(slot,CASES,8)]
            x,y,t,d=map(np.stack,zip(*samples))
            assert np.isfinite(t).all() and d.max()<2.e-6
            key=ar.pack(out,x=x,y=y,truth=t,discrepancy=d)
            ar.put(out.with_suffix(".json"),dict(sha=key,tag=tag,gap=gap,slot=slot))
            print("challenge",tag,gap,len(y),float(d.max()),float(t[:,0].min()),flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]))
