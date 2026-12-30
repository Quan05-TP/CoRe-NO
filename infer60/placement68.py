"""Exhaust the design space for exterior response supervision.

Each bit adds a two-frame sensor at one relative position in each
translated patch. Pay only for unique scalar addresses beyond the
earlier bank. Work entirely from integer addresses. No archive input.
"""
import numpy as np
from pathlib import Path
import sys
from collections import Counter,defaultdict
from .grid68 import TARGET,GAPS,NAMES,layout,source_book
from .lag68 import code,lags,response
from .registry import ar,table

SITE=16
COUNT=1<<SITE
ALL=(1<<COUNT)-1


def containing(i):
    """Bit s = 1 if sensor position i occurs in mask s."""
    length=1<<i
    unit=((1<<length)-1)<<length
    return unit*(ALL//((1<<(2*length))-1))


BIT=tuple(containing(i)for i in range(SITE))


def binary(t):
    return np.unpackbits(np.frombuffer(int(t).to_bytes(COUNT//8,"little"),dtype="u1"),
                         bitorder="little")


def occurrences(index):
    v=0
    for i in index:v|=BIT[int(i)]
    return v


def charges(sites,x,y):
    base=np.unique(x)
    over=defaultdict(set)
    for i in range(SITE):
        for k in np.setdiff1d(np.unique(y[:,:,i]),base):
            over[int(k)].add(i)
    assert len(over)+len(base)==len(sites)
    # Count overlapping addresses once, even across shifted patches.
    fee=np.zeros(COUNT,dtype=np.int32)
    for key,mass in Counter(tuple(sorted(ix))for ix in over.values()).items():
        fee+=mass*binary(occurrences(key)).astype(np.int32)
    assert fee[0]==0 and fee[-1]==len(over)
    return len(base),fee


def graphs(sites,x,y,required):
    # The largest required delay is four. Adjacent five-frame windows
    # realize every such delay. Independent replay below uses all four.
    def take(ids):
        u=sites[np.unique(ids)]
        return u[u[:,2]<10]
    base=take(x)
    options=[take(y[:,:,i])for i in range(SITE)]
    known=lags(base)
    need=required-known
    active={k:0 for k in need}
    def register(a,b,val):
        z=code(a[:,None]-b[None,:])
        for k in set(np.unique(z).tolist())&need:active[k]|=val
    for i,a in enumerate(options):
        register(a,base,BIT[i])
        for j in range(i+1):register(a,options[j],BIT[i]&BIT[j])
    assert all(active.values())
    return known,active


def requirements(plan):
    # For a fixed lag and packet address, at most one of +h and -h
    # can land in the target, since the sensor lies outside its hull.
    # The two target times are distinct. At least one input column of
    # the indicator is zero (75 > 2*32). Hence every missing lag forces
    # a zero coefficient at *each* target site it touches.
    d=code(TARGET[:,None]-plan[None])
    assert d.shape==(32,75)
    assert all(len(set(q))==32 for q in d.T)
    assert np.unique(d,return_counts=True)[1].max()<75
    return [set(d[[i,16+i]].flat)for i in range(SITE)]


def ranks(required,known,active):
    accessible=[]
    for group in required:
        valid=ALL
        for h in group-known:valid&=active[h]
        accessible.append(valid)
    count=np.stack([binary(q)for q in accessible]).sum(0,dtype=np.int32)
    return np.maximum(count-1,0),accessible


def by_mask(i):
    return [j for j in range(SITE)if (int(i)>>j)&1]


def exact_present(sites,lagset):
    """Independent full-address check via membership of translated sets."""
    z=sites.astype(np.int64)
    def scalar(p):return (p[...,0]*1024+p[...,1])*1024+p[...,2]
    base=scalar(z)
    seen=set(base.tolist())
    # Integer linear packing has no carries for differences on this grid.
    assert np.abs(z).max()<256 and len(seen)==len(z)
    return {h for h in lagset if any(int(v)+int(h)in seen for v in base)}


def witness(plan,available):
    """Two positive definite stationary Gaussian extensions.

    The finite-lattice covariance is white noise plus or minus rho at
    one real lag pair, rho<1/2. The observed packet law is exactly the
    same. Return the sharp squared-risk price of that ambiguity for
    this pair, relative to the RMS-squared target scale.
    """
    d=code(TARGET[:,None]-plan[None])
    missing=set(d.flat)-available
    if not missing:return 0,0.,0
    masses=[]
    c=np.eye(16)-1./16
    p=np.hstack((-c,c))
    for h in sorted(missing):
        mat=p@(d==h)
        a=mat-mat.mean(1,keepdims=True)
        masses.append((float(np.sum(a*a)),h))
    energy,h=max(masses)
    rho=.45
    # The target-only covariance may differ, but the average is 2*C.
    # A canonical lag cannot be present in the input autocovariance.
    assert h not in set(code(plan[:,None]-plan[None]).flat)
    return int(h),rho*rho*energy/(2*15),len(missing)


def run(g):
    plans=layout("Dispersive",g)
    sites,x,y=source_book("Dispersive",g)
    base,fee=charges(sites,x,y)
    req=[requirements(z)for z in plans]
    relevant=set().union(*(r for a in req for r in a))
    known,active=graphs(sites,x,y,relevant)
    assert all(set(code(row[:,None]-row[None]).flat)<=known for row in plans)
    m=np.stack([ranks(a,known,active)[0]for a in req])
    # Require a common subspace for an arbitrary purchase. This differs
    # from identifying the same *number* of different directions.
    common=[set.union(*q)for q in zip(*req)]
    both=ranks(common,known,active)[0]
    assert np.all(both<=m.min(0)) and both[-1]==15
    assert len(both)==COUNT and m.shape==(6,COUNT)
    assert np.all(m[:,0]==int(g==4)*15)
    raw=np.arange(COUNT)
    count=np.zeros(COUNT,dtype=int)
    for k in range(SITE):count+=(raw>>k)&1
    groups=list(zip(NAMES,m))+[("WorstLayout",m.min(0)),("CommonSpace",both)]
    # Independent full rank calculations on representative designs.
    rng=np.random.default_rng(687701+g)
    check={0,COUNT-1,*rng.integers(COUNT,size=6)}
    details=[]
    for tag,score in groups:
        for k in range(16):
            possible=raw[score>=k]
            i=possible[np.lexsort((possible,count[possible],fee[possible]))[0]]
            seen=fee<=fee[i]
            rival=(count==count[i])
            cost_equal=fee==fee[i]
            details.append(dict(gap=g,criterion=tag,required=k,achieved=score[i],baseline=base,
                    extra=fee[i],total=base+fee[i],all=base+fee[-1],positions=count[i],
                    design=format(int(i),"04x"),eligible=int(seen.sum()),solutions=int((seen&(score>=k)).sum()),
                    equal_cost_n=int(cost_equal.sum()),equal_cost_mean=float(score[cost_equal].mean()),
                    equal_cost_min=int(score[cost_equal].min()),equal_cost_max=int(score[cost_equal].max()),
                    position_mean=float(score[rival].mean())))
            if tag=="CommonSpace"and k in (1,7,15):check.add(i)
    pairs=[]
    for j,plan in enumerate(plans):
        h,delta,n=witness(plan,known)
        pairs.append(dict(gap=g,layout=NAMES[j],missing=n,lag_code=h,normalized_squared_ambiguity=delta))
    # Use all 4 windows, verify with the independent matrix characterization.
    for i in sorted(check):
        ids=np.union1d(x,y[:,:,by_mask(i)])
        assert len(ids)==base+fee[i]
        valid=exact_present(sites[ids],relevant-known)|known
        for j,plan in enumerate(plans):
            q=response(plan,valid)
            assert q["recoverable"]==m[j,i]
        shared=sum(r<=valid for r in common)
        assert max(shared-1,0)==both[i]
    print("gap",g,"check",len(check),"base",base,"all",base+fee[-1],flush=True)
    for v in details:
        if v["required"]==15:print(v["criterion"],v["extra"],v["design"],v["equal_cost_mean"],flush=True)
    return details,pairs


def release(path):
    parts=[run(g)for g in GAPS]
    dst=Path(path)
    hashes={}
    for i,name in enumerate(("placements.csv","pairs.csv")):
        f=dst/name
        table(f,[r for t in parts for r in t[i]])
        hashes[name]=ar.stamp(f)
    ar.put(dst/"manifest.json",dict(sha256=hashes))
    print("summary",hashes,flush=True)


if __name__=="__main__":release(sys.argv[1])
