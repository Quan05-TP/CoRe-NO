"""Equal-price exterior sensing on exact smooth travelling-wave pairs.

Only registered geometry enters this calculation. No fitted predictor or
public trajectory appears here. A relaxed set of 48 positions need not
satisfy the additional engineering constraints of the six fixed layouts.
"""
from pathlib import Path
import sys
from itertools import product
import numpy as np
from scipy.special import ndtr
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
from . import grid68 as geom
from .registry import ar,table

T0=32
SLOPES=((1,0),(0,1),(1,1),(1,-1))
SPEED=tuple(range(9,20))
NOISE=(.5,1.,2.)
COST=48


def phase(z,r,c):
    return z[...,:2]@np.array(r)-z[...,2]*c


def basis(g):
    designs=geom.layout("Cavity",g)
    pilot=designs[0,:27]
    pool,idx=np.unique(designs[:,27:].reshape(-1,3),axis=0,return_inverse=True)
    idx=idx.reshape(6,COST)
    assert np.array_equal(pool[idx],designs[:,27:])
    old=geom.source_book("Cavity",g)[0]-np.array([0,0,T0])
    assert set(map(tuple,pilot)).isdisjoint(map(tuple,pool))
    modes=[]
    signals=[]
    responses=[]
    for r,c0,sgn in product(SLOPES,SPEED,(-1,1)):
        c=c0*sgn
        p=phase(geom.TARGET,r,c)
        for d in np.unique(p):
            y=(p==d).reshape(2,16).astype(float)
            f=y[1]-y[0]
            f-=f.mean()
            if not np.linalg.norm(f):continue
            assert not np.any(phase(old,r,c)==d)
            if np.any(phase(pilot,r,c)==d):continue
            signals.append(phase(pool,r,c)==d)
            responses.append(f)
            modes.append(dict(x=r[0],y=r[1],speed=c,offset=int(d)))
    m=np.array(signals,dtype=np.int32)
    y=np.stack(responses)
    assert np.allclose(y.sum(1),0.) and np.all((y*y).sum(1)>0.)
    incidence=np.stack([np.bincount(i,minlength=len(pool)) for i in idx])
    assert (incidence<=1).all() and (incidence.sum(1)==COST).all()
    assert np.array_equal(m[:,idx].sum(-1),m@incidence.T)
    return modes,m,y,pool,incidence


def gain(n,noise):
    return 1.-2.*ndtr(-np.sqrt(n)/noise)


def game(g):
    # A mixed policy is chosen before the mode is known. A second oracle
    # can randomize over modes before the layout. Check the dual explicitly.
    n,a=g.shape
    f=linprog([0.]*a+[-1.],A_ub=np.column_stack((-g,np.ones(n))),b_ub=np.zeros(n),
              A_eq=[[1.]*a+[0.]],b_eq=[1.],bounds=(0,1),method="highs")
    d=linprog([0.]*n+[1.],A_ub=np.column_stack((g.T,-np.ones(a))),b_ub=np.zeros(a),
              A_eq=[[1.]*n+[0.]],b_eq=[1.],bounds=(0,1),method="highs")
    assert f.success and d.success and abs(f.fun+d.fun)<2.e-7
    x=f.x[:-1]
    y=d.x[:-1]
    assert min(g@x)>-f.fun-2.e-7 and max(y@g)<d.fun+2.e-7
    return x,y,float(-f.fun)


def relaxed(m,noise):
    # For every twin, a binary variable for each prefix 1,...,n_i.
    # Decreasing increments imply optimal prefixes are contiguous.
    from scipy.sparse import csr_matrix,eye,kron,hstack,vstack
    patterns,weights=np.unique(m,axis=0,return_counts=True)
    n,p=patterns.shape
    a=min(COST,int(patterns.sum(1).max()))
    diff=np.diff(gain(np.arange(a+1),noise))
    assert (diff>0).all()and (np.diff(diff)<0).all()
    obj=np.r_[np.zeros(p),-np.outer(weights,diff).ravel()/weights.sum()]
    M=hstack([-csr_matrix(patterns),kron(eye(n),np.ones((1,a)))])
    cap=csr_matrix(np.r_[np.ones(p),np.zeros(n*a)][None])
    con=LinearConstraint(vstack([cap,M]),np.r_[COST,np.full(n,-np.inf)],np.r_[COST,np.zeros(n)])
    # The prefix variables may be continuous since the activation count
    # is integral and the optimal prefix fills it exactly.
    res=milp(obj,integrality=np.r_[np.ones(p),np.zeros(n*a)],bounds=Bounds(0,1),
             constraints=con,options=dict(mip_rel_gap=1.e-9,time_limit=150.))
    assert res.success and res.mip_gap<1.e-7,(res.message,res.mip_gap)
    selected=np.rint(res.x[:p]).astype(int)
    assert selected.sum()==COST and np.max(abs(res.x[:p]-selected))<1.e-6
    actual=gain(m@selected,noise)
    assert abs(actual.mean()+res.fun)<2.e-7
    return selected,actual,float(res.mip_gap)


def run(home):
    from .report69 import archive
    rows=[]
    details=[]
    positions=[]
    cases=[]
    for g in geom.GAPS:
        modes,m,y,pool,A=basis(g)
        hit=m@A.T
        valid=hit.max(1)>0
        assert valid.any() and (~valid).any()
        magnitude=np.sqrt((y*y).mean(1))
        for u,v,h,found in zip(modes,magnitude,hit,valid):
            cases.append(dict(gap=g,**u,amplitude=v,visible=int(found),**dict(zip(geom.NAMES,h))))
        for noise in NOISE:
            z=gain(hit[valid],noise)
            prior,dual,bound=game(z)
            pick,actual,gap=relaxed(m[valid],noise)
            for j,(xyz,yes) in enumerate(zip(pool,pick)):
                if yes:positions.append(dict(gap=g,noise=noise,id=j,x=xyz[0],y=xyz[1],t=xyz[2]))
            names=np.array(geom.NAMES)
            avg=z.mean(0)
            assert actual.mean()>=max(avg)-2.e-7
            row=dict(gap=g,noise=noise,pool=len(pool),pairs=len(y),visible=int(valid.sum()),
                  blind=int((~valid).sum()),blind_fraction=1.-valid.mean(),
                  fixed_name=names[avg.argmax()],fixed_avg=max(avg),uniform_avg=avg.mean(),
                  worst_pure=z.min(0).max(),worst_mixed=bound,
                  known_mode_avg=z.max(1).mean(),known_mode_worst=z.max(1).min(),
                  design_avg=actual.mean(),design_min=actual.min(),mip_gap=gap)
            rows.append(row)
            for j,k in enumerate(names):
                details.append(dict(gap=g,noise=noise,layout=k,visible=int((hit[:,j]>0).sum()),
                         avg=avg[j],prior=prior[j],dual_bound=dual@z[:,j],worst=z[:,j].min()))
            print("pair",g,noise,len(y),valid.sum(),max(avg),bound,actual.mean(),flush=True)
    dst=home/"pairs69a"
    outputs=dict(design=positions,summary=rows,layouts=details,cases=cases)
    for label,values in outputs.items():table(dst/(label+".csv"),values)
    ar.put(dst/"proof.json",dict(window=T0,offsets=geom.GAPS,slopes=SLOPES,speeds=SPEED,noise=NOISE,
                 cost=COST,normalization="per pair response RMS",fixture=True))
    archive(home,dst,["proof.json"]+[k+".csv"for k in outputs],"pairs69_")


if __name__=="__main__":run(Path(sys.argv[1]))
