"""Does one need more samples, different addresses, or longer history?

An exact calculation for the signed-bump advection prior of identities65.
The target arrays and trained models are not loaded.
"""
from pathlib import Path
from collections import defaultdict
import sys,zipfile,io
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csc_matrix,eye,hstack,vstack,csr_matrix
from reach53.aperture import PRICE,COMMON
from reach53 import archive as ar
from .registry import table
from .identities65 import enumerate_cases,decode,GAPS

PROBE="placement65a"
PAST=(4,8,20)


def columns(g,v,p,past):
    # y = x - v*t. To hit center p at time 0, take x = p + v*t.
    outcomes=defaultdict(list)
    for k in range(1,past+1):
        sites=p-k*v
        eligible=(abs(sites+.5).max(1)>=g+1.5)&(abs(sites+.5).max(1)<=17.5)
        for i in np.flatnonzero(eligible):
            a,b=sites[i]
            outcomes[(int(a),int(b),-k)].append(i)
    return outcomes


def conditioned(v,p,hit,sizes,layout):
    # A given space-time point and a fixed velocity can identify at most
    # one center. Thus the best one-step design costs one value per hit.
    used={}
    for address,jobs in hit.items():
        for i in jobs:used.setdefault(i,address)
    covered=np.zeros(len(v),bool)
    covered[list(used)]=True
    rate=1.-sizes[covered].sum()/sizes.sum()
    w,group=np.unique(v,axis=0,return_inverse=True)
    group=group.reshape(-1)
    count=np.bincount(group[covered],minlength=len(w))
    assert count.max()<=16 and count.max()<=PRICE
    # Price tally with unused slots filled deterministically at time 0.
    rates=[]
    for j,vel in enumerate(w):
        ix=np.flatnonzero(group==j)
        pick=[used[i]for i in ix if i in used]
        assert len(set(pick))==len(pick)
        pad=[tuple(a)for a in layout[0,COMMON:]if tuple(a) not in pick]
        address=np.vstack((layout[0,:COMMON],np.array(pick+pad[:PRICE-len(pick)])))
        assert address.shape==(75,3) and len(set(map(tuple,address)))==75
        x=address[None,:,:2]-v[ix,None,:]*address[None,:,2:]
        b=(x==p[ix,None]).all(-1)
        assert not b[:,:COMMON].any() and np.array_equal(b.any(1),covered[ix])
        plane=(x[...,0]+23*x[...,1])/512.
        for sign in (1.,-1.):
            _,seen=decode(address,plane+sign*b)
            assert np.array_equal(seen,covered[ix])
        rates.append(len(pick)*len(ix))
    return rate,covered,max(count),sum(rates)/len(v)


def shared(hit,sizes,seconds=120.,return_sites=False,price=PRICE):
    # A certificate for a single shared 48-address layout. Optimize weighted
    # maximum coverage with binary addresses and continuous pair indicators.
    # Also retain a safe upper bound on attainable covered mass at timeout.
    ids=np.unique(np.fromiter((k for q in hit.values()for k in q),dtype=int))
    pos=np.full(len(sizes),-1,dtype=int)
    pos[ids]=np.arange(len(ids))
    rows=np.concatenate([pos[q] for q in hit.values()])
    cols=np.repeat(np.arange(len(hit)),[len(v)for v in hit.values()])
    n=len(hit)
    m=len(ids)
    a=csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(m,n))
    objective=np.concatenate((np.zeros(n),-sizes[ids]))
    cost=csr_matrix(np.r_[np.ones(n),np.zeros(m)][None])
    lhs=vstack([cost,hstack([-a,eye(m)])]).tocsc()
    rhs=np.r_[price,np.zeros(m)]
    r=milp(objective,integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0.,1.),
           constraints=LinearConstraint(lhs,-np.inf,rhs),
           options=dict(time_limit=seconds,mip_rel_gap=1.e-8,disp=False,threads=1))
    assert r.x is not None and r.status in (0,1)
    decision=r.x[:n]>.5
    assert decision.sum()<=price
    found=(a@decision)>0
    attained=sizes[ids][found].sum()
    assert abs(r.fun+attained)<1.e-5
    lower=1.+float(r.mip_dual_bound)/sizes.sum()
    risk=1.-attained/sizes.sum()
    assert lower<=risk+1.e-8
    if return_sites:
        assert abs(risk-lower)<1.e-7
        return np.asarray(list(hit))[decision]
    return dict(status=int(r.status),fixed_count=int(decision.sum()),
           fixed_risk=float(risk),fixed_lower=float(lower),coverage=int(found.sum()),
           options=n,certified=int(abs(risk-lower)<1.e-7))


def run(home):
    path=home/PROBE
    data=[]
    for g in GAPS:
        layout,v,p,background,b,visible,y,size=enumerate_cases(g)
        original=(size[:,None]*(~visible)).sum(0).min()/size.sum()
        prior=1.
        for past in PAST:
            hit=columns(g,v,p,past)
            r,covered,count,mean=conditioned(v,p,hit,size,layout)
            overall=shared(hit,size)
            assert r<=overall["fixed_risk"]+1.e-9 and r<=prior+1.e-12
            assert not np.any(visible.any(1)&(~covered))
            prior=r
            q=dict(gap=g,past=past,pilot=COMMON,price=PRICE,total=len(v),
                  reachable=int(covered.sum()),rejected=int((~covered).sum()),max_slots=int(count),
                  avg_slots=mean,risk=float(r),earlier_fixed=float(original),
                  improvement=100*(1.-r/overall["fixed_risk"]),**overall)
            data.append(q)
            print("coverage",g,past,len(hit),q["reachable"],round(r,6),round(overall["fixed_risk"],6),
                  round(overall["fixed_lower"],6),round(q["improvement"],4),overall["certified"],flush=True)
    table(path/"placement.csv",data)
    ar.put(path/"manifest.json",dict(sha256={"placement.csv":ar.stamp(path/"placement.csv")}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in ("manifest.json","placement.csv"):
            z.writestr(zipfile.ZipInfo(k),(path/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(home/("design65_"+h[:12]+".zip"),buf.getvalue())
    print("archive",h,len(buf.getvalue()),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
