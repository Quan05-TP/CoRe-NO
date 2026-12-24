"""Query-independent profile library for testing mixed unknown laws.

The arrays are numerical priors inside the training distribution. The
profile algorithm is identical for every query. Add the corresponding
forward and inverse costs to every competitor receiving the library.
"""
import sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from . import resonance as R, excitation as E, clocks as C, repair as Z, mixture as M
B = R.B
SPEEDS = np.arange(97.,562.,3.)


@lru_cache(None)
def factors(mode):
    v = M.grid_models(R.plan(mode),SPEEDS,25.,.0001)
    rows = []
    for c,mean,a,r,f,s in v:
        rows.append((a,r,f,np.trace(s)))
    return tuple(map(np.stack,zip(*rows)))


def initial(x,mode):
    a,r,f,u = factors(mode)
    rate,q = [],[]
    for z,w in zip(a,f):
        rate.append(((x@z)**2).mean(1))
        q.append(x@w)
    scale = np.column_stack(rate).clip(1.e-12)
    p = np.stack(q,1)
    ll = -.5*(r[None]+75*np.log(scale))
    y,t,within,between = M.average(p,ll,scale*u[None])
    ids = C.peaks(ll)
    return dict(linear=y,trust=t,within=within,between=between,
                likelihood=np.take_along_axis(ll,ids,axis=1),ids=ids)


def prepare(x,mode,ids,n=21,scales=(2.,3.4,4.8,6.),simple=False):
    grid = R.plan(mode)[:75]
    prior = E.dictionary(n,scales)
    seeds = np.zeros((*ids.shape,3,3))
    cost = np.zeros((*ids.shape,2))
    for j in np.unique(ids):
        b,i = np.where(ids==j)
        mat = E.sample(R.kernels(SPEEDS[j],25.,grid),n,scales)
        if simple:
            seeds[b,i] = prior[E.greedy(x[b],mat,rule="profile")]
        else:
            seeds[b,i],cost[b,i] = C.propose(x[b],mat,prior)
    return dict(speed=SPEEDS[ids],cost=cost,seed=seeds)


def first(x,mode,p,chunk=6):
    seed = prepare(x,mode,p["ids"][:,:1],19,(2.,4.,5.75),True)
    return C.refine(x,mode,seed,np.zeros(len(x),dtype=int),steps=11,chunk=chunk)


def fit(x,mode,broad=3,threshold=1.e-8,stop=1.e-6,alternate=True):
    x = x.astype(float)
    if x.ndim!=2 or x.shape[1]!=75 or not np.isfinite(x).all():
        raise ValueError("observation")
    prior = initial(x,mode)
    base = first(x,mode,prior)
    j = np.arange(len(x))
    opt = base[j,base[:,:,0].argmin(1)].copy()
    # Allocate effort by measured misfit, never with the true speed or
    # the target response. Always record the first stage as a baseline.
    extra = np.zeros((len(x),broad*2,30))
    valid = np.zeros((len(x),broad*2),bool)
    guess = opt[:,0]>threshold
    if np.any(guess):
        new = prepare(x[guess],mode,prior["ids"][guess])
        ll = prior["likelihood"][guess]
        cost = new["cost"].min(2)+(ll[:,0:1]-ll).clip(0.,150.)*.005
        new["order"] = np.argsort(cost,axis=1,kind="stable")
        rec = C.search(x[guess],mode,new,rounds=broad,steps=17,stop=threshold,universal=True)
        alt = Z.consolidated(None,rec)
        extra[guess],valid[guess] = rec["fits"],rec["valid"]
        ix = np.flatnonzero(guess)[alt[:,0]<opt[guess,0]]
        opt[ix] = alt[alt[:,0]<opt[guess,0]]
    before = opt.copy()
    passes = np.zeros(len(x),int)
    if alternate:
        for h in range(2):
            # A poor fit to this family has alternatives in the other charts.
            w = (opt[:,0]>stop)&(opt[:,0]<.32)
            if not np.any(w):
                break
            opt[w],_ = Z.repair(x[w],opt[w],mode,step=2. if not h else 1.5,unseen=bool(h))
            passes[w] += 1
    return dict(**prior,base=base,extra=extra,valid=valid,before=before,opt=opt,passes=passes)


def path(joint):
    # Rows store exactly the support, pulse dimensions, clock and drag.
    # Expose each candidate's own inferred strip for path diagnostics.
    a = joint
    w = np.zeros((len(a),4,4,10))
    for k in (2,3):
        idx = np.flatnonzero(a[:,2]==k)
        for start in range(0,len(idx),12):
            j = idx[start:start+12]
            g = a[j,3:3+3*k].reshape(len(j),k,3)
            init = R.initial(g,np.ones(g.shape[:2]))
            _,p,q = R.spectrum()
            u = q@init@q.T
            h = R.oscillator(a[j,12,None],a[j,13,None],np.arange(25,30)[None])
            v = R.pixel()@p
            out = v[8:12]@(u[:,None]*h)@v[5:15].T
            w[j] = np.diff(out,axis=1)
    if not np.allclose(w[:,-1,:,3:7].reshape(len(a),16),joint[:,14:],atol=1.e-8,rtol=1.e-5):
        raise ArithmeticError("path mismatch")
    return w.reshape(len(a),160)


def simulate(root,mode,fold,n,offset=0):
    from . import sets as S
    t = time.process_time()
    where = root/"clock"/mode
    where.mkdir(exist_ok=True,parents=True)
    data = S.new(root/"training","radiant",fold)
    idx = np.random.default_rng(5061181+list(S.SLICES).index(fold)).permutation(len(data))[offset:offset+n]
    f = B.select(data[idx],mode)
    res = []
    for j in range(0,n,64):
        z = fit(f[j:j+64,:75],mode)
        v = path(z["opt"])
        res.append(dict(**z,rays=v))
        print(mode,fold,j+len(v),np.round(B.status(f[j:j+64,75:],z["opt"][:,14:])["gain"],4),
              round(time.process_time()-t,2),flush=True)
    out = {k:np.concatenate([a[k] for a in res])for k in res[0]}
    np.savez(where/f"{fold}_{offset}_{n}.npz",idx=idx,cpu=time.process_time()-t,**out)
    e = out["opt"][:,0]
    for name in ("linear","base","before","opt"):
        v = out[name]
        if name=="base":
            v = v[np.arange(len(v)),v[:,:,0].argmin(1)]
        q = B.status(f[:,75:],v[:,-16:])
        print(name,n,round(q["gain"],5),round(q["hit"],5),flush=True)
    print(mode,"local",np.round(np.quantile(e,[.5,.9,.95,1.]),10),flush=True)


if __name__=="__main__":
    simulate(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
