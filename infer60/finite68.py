"""What can one finite exterior history say about the sign of a missing lag?

Each sign pair is a separate controlled experiment. The query is fresh.
The history has correlated windows. Every number uses the actual union
of observed historical sites, with no independent-edges approximation.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import io,sys,zipfile
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln,betainc
from .grid68 import TARGET,GAPS,NAMES,layout,source_book
from .placement68 import (ALL,BIT,COUNT,SITE,charges,binary,by_mask,witness)
from .norm_gap68 import DIM,block,radius
from .lag68 import code,canonical,lags
from .registry import ar,table

STRENGTHS=(.15,.30,.45)


def add(v,h):return tuple(int(a)+int(b)for a,b in zip(v,h))


def tubes(positions,lag):
    """Maximal arithmetic progressions with unsigned step lag."""
    lag=tuple(map(int,lag))
    assert len(lag)==3 and any(lag)
    neg=tuple(-a for a in lag)
    pts={tuple(map(int,z))for z in positions}
    assert len(pts)==len(positions)
    chains=[]
    for p in sorted(pts):
        if add(p,neg)in pts:continue
        chain=[]
        while p in pts:
            chain.append(p)
            p=add(p,lag)
        chains.append(chain)
    assert sum(map(len,chains))==len(pts)
    return chains


def signature(points,h):
    sizes=Counter(map(len,tubes(points,h)))
    return tuple(sizes[k]for k in range(2,max(sizes,default=1)+1))


def exact_table(sites,x,y,h):
    """Path components on each of the 65536 admissible historical sets.

    For k>=2 let c_k be the number of fully observed runs of k vertices,
    allowing overlap. The component count of order k is the second
    forward difference c_k-2*c_(k+1)+c_(k+2). Compute all runs as bitsets.
    """
    active={tuple(p):0 for p in sites}
    for p in sites[np.unique(x)]:active[tuple(p)]=ALL
    for j in range(SITE):
        for p in sites[np.unique(y[:,:,j])]:active[tuple(p)]|=BIT[j]
    assert all(active.values())
    spans=tubes(sites,h)
    kmax=max(2,max(map(len,spans)))
    runs=[Counter()for _ in range(kmax+1)]
    for span in spans:
        for j,u in enumerate(span[:-1]):
            kept=active[u]
            for k,v in enumerate(span[j+1:],start=2):
                kept&=active[v]
                runs[k][kept]+=1
    cols=np.zeros((kmax+3,COUNT),dtype=np.int32)
    for k in range(2,kmax+1):
        for mask,reps in runs[k].items():cols[k]+=reps*binary(mask).astype(np.int32)
    counts=np.diff(cols[2:],n=2,axis=0).T.copy()
    assert counts.shape==(COUNT,kmax-1) and counts.min()>=0
    np.testing.assert_array_equal(counts@np.arange(1,kmax),cols[2])
    return counts


def spectrum(sig):
    values=[]
    for k,count in enumerate(sig,start=2):
        for i in range(1,k//2+1):
            values.extend([2.*np.cos(np.pi*i/(k+1))]*count)
    return np.asarray(values,dtype=float)


@lru_cache(None)
def decision(sig,rho):
    """Exact sign Bayes error and residual variance by 1D quadrature."""
    assert 0.<rho<.5
    a2=(rho*spectrum(sig))**2
    if not len(a2):return 1.,.5,1.
    affinity=np.exp(.5*np.log1p(-a2).sum())
    x,m=np.unique(a2,return_counts=True)
    def phi(t):return np.exp(-.5*np.dot(m,np.log1p(t*t*x)))
    pe,e=quad(lambda t:phi(np.tan(t)),0.,np.pi/2.,epsabs=3.e-12,epsrel=1.e-11)
    var,d=quad(lambda t:phi(t)/np.cosh(np.pi*t*.5),0.,32.,epsabs=3.e-12,epsrel=1.e-11)
    assert max(d,e)<1.e-9
    pe=pe*affinity/np.pi
    var=var*affinity
    tiny=2.e-12
    assert abs(np.sum(spectrum(sig)**2)-sum(i*c for i,c in enumerate(sig,1)))<1.e-8
    assert 0<=2.*pe<=var+tiny<=min(affinity,4.*pe*(1.-pe))+2.*tiny<=1.+2.*tiny
    if np.count_nonzero(sig[1:])==0:
        # Disjoint edges. The sufficient statistic is a scaled difference
        # of two independent chi squares with the same degrees of freedom.
        k=sig[0]
        np.testing.assert_allclose(pe,betainc(k/2.,k/2.,(1.-rho)/2.),rtol=1.e-9,atol=1.e-12)
    return float(affinity),float(pe),float(var)


def pad(q):return tuple(map(int,np.trim_zeros(q,"b")))


def pairs(g,row):
    sites,x,y=source_book("Dispersive",g)
    known=lags(sites[np.unique(x)][sites[np.unique(x),2]<10])
    # Use the maximum squared witness of the input bank when one exists.
    # Otherwise use the packet-only witness (already covered by the bank).
    h,_,_=witness(row,known)
    base="Bank"
    if not h:
        base="Packet"
        h,_,_=witness(row,lags(row))
    assert h
    d=TARGET[:,None]-row[None]
    lag=canonical(d[code(d)==h][0])
    B,_=block(row,h)
    return base,h,lag,B


def risk(B,rho,pe,var):
    eigen=np.linalg.eigvalsh(B@B.T)[1:].clip(0.)*rho**2
    base=2.*np.exp(gammaln((DIM+1)/2.)-gammaln(DIM/2.))
    scale=eigen.sum()/(2*DIM)
    oracle=radius(2.-eigen)/base
    low=2.*pe*(1.-oracle)
    mix=radius(2.-(1.-var)*eigen)/base-oracle
    hard=pe*(radius(2.+3.*eigen)/base-oracle)
    high=min(1.-oracle,mix,hard)
    assert -1.e-12<=low<=high+1.e-12 and high<=1.-oracle+1.e-12
    return dict(squared_unknown=scale,squared_left=var*scale,
                norm_unknown=1.-oracle,norm_lower=low,norm_upper=max(low,high),
                norm_mean_upper=mix,norm_hard_upper=hard)


def detailed(g,plan,name,rows,charge):
    sites,x,y=source_book("Dispersive",g)
    base,h,lag,B=pairs(g,plan)
    unique,index=np.unique(rows,axis=0,return_inverse=True)
    index=index.ravel()
    budget=charge[-1]
    m0=charge[np.flatnonzero(rows.sum(1))].min()
    check={0,COUNT-1,*np.random.default_rng(143).integers(COUNT,size=13)}
    out=[]
    exact={}
    norm={}
    edges=rows@np.arange(1,rows.shape[1]+1)
    for rho in STRENGTHS:
        law=np.asarray([decision(pad(sig),rho)for sig in unique])[index]
        assert np.isfinite(law).all()
        loss=law[:,2]*rho*rho*np.sum(B*B)/(2*DIM)
        exact[rho]=loss
        norm[rho]={}
        def detail(j):
            key=int(index[j])
            if key not in norm[rho]:
                norm[rho][key]=risk(B,rho,law[j,1],law[j,2])
            return norm[rho][key]
        for k in np.unique([0,m0,budget,charge[1],charge[3],charge[15],charge[255]]):
            eligible=np.flatnonzero(charge<=k)
            j=eligible[np.lexsort((eligible,charge[eligible],loss[eligible]))[0]]
            check.add(j)
            matched=(charge==charge[j])
            out.append(dict(gap=g,layout=name,ambiguity=base,lag_code=h,dx=int(lag[0]),dy=int(lag[1]),
               dt=int(lag[2]),rho=rho,budget=int(k),paid=int(charge[j]),mask=format(j,"04x"),
               edges=int(edges[j]),components=int(rows[j].sum()),affinity=law[j,0],
               sign_error=law[j,1],sign_mmse=law[j,2],best=loss[j],mean_same_cost=float(loss[matched].mean()),
               worst_same_cost=float(loss[matched].max()),other_masks=int(matched.sum())-1,**detail(j)))
    assert np.all(rows[0]==0)==(base=="Bank")
    for j in check:
        idx=np.union1d(x,y[:,:,by_mask(j)])
        assert pad(signature(sites[idx],lag))==pad(rows[j])
    return out,exact

def run(g):
    sites,x,y=source_book("Dispersive",g)
    base,fee=charges(sites,x,y)
    masks=np.arange(COUNT)
    plans=layout("Dispersive",g)
    outputs=[]
    records=[]
    scores={r:[]for r in STRENGTHS}
    for j,row in enumerate(plans):
        _,_,lag,_=pairs(g,row)
        counts=exact_table(sites,x,y,lag)
        parts,exact=detailed(g,row,NAMES[j],counts,fee)
        outputs.extend(parts)
        for r in STRENGTHS:scores[r].append(exact[r])
        print("finite",g,NAMES[j],tuple(lag),max(counts.sum(1)),decision.cache_info(),flush=True)
    for r,v in scores.items():
        errors=np.array(v)
        assert errors.shape==(6,COUNT)
        for tag,u in (("Average",errors.mean(0)),("Worst",errors.max(0))):
            for k in np.unique(fee):
                within=masks[fee<=k]
                opt=within[np.lexsort((within,fee[within],u[within]))[0]]
                same=masks[fee==fee[opt]]
                assert u[opt]<=u[0]+1.e-12
                records.append(dict(gap=g,rho=r,criterion=tag,baseline=int(base),
                          budget=int(k),paid=int(fee[opt]),positions=len(by_mask(opt)),mask=format(opt,"04x"),
                          excess=float(u[opt]),initial=float(u[0]),full=float(u[-1]),nmatch=len(same),
                          mean_matched=float(u[same].mean()),worst_matched=float(u[same].max()),
                          mean_budget=float(u[fee==k].mean()),solutions=int((u[within]<=u[opt]+1.e-14).sum())))
    return outputs,records


def verify():
    """Quadrature against closed forms and brute graph eigenvalues."""
    for r in STRENGTHS:
        for j in (1,2,4,8,16,32,128):decision((j,),r)
        for s in ((0,1),(0,0,2),(1,4,3,1),(2,4,2,2,6)):
            parts=[]
            for k,count in enumerate(s,2):
                for _ in range(count):
                    adj=np.diag(np.ones(k-1),1)
                    parts.extend(np.linalg.eigvalsh(adj+adj.T))
            a=np.asarray(parts)
            np.testing.assert_allclose(np.sort(a[a>1.e-10]),np.sort(spectrum(s)),atol=1.e-13)
            # Geometric mean of the two determinants to the power 1/2.
            np.testing.assert_allclose(decision(s,r)[0],np.sqrt(np.prod(1.+a*r)),atol=1.e-12)
            f,p,v=decision(s,r)
            assert 0.<p<.5 and 0.<v<f<1.
    print("verified closed forms and overlapping histories",flush=True)


def release(dst):
    verify()
    dst=Path(dst)
    parts=[run(g)for g in GAPS]
    for i,name in enumerate(("finite.csv","shared.csv")):
        rows=[r for pair in parts for r in pair[i]]
        table(dst/name,rows)
        print("computed",name,len(rows),flush=True)
        if i:
            for r in rows:
                if r["rho"]==.45 and r["criterion"]=="Worst"and r["budget"]in (0,64,256,640):
                    print("frontier",r["gap"],r["budget"],r["mask"],r["excess"],r["mean_budget"])
    names=("placements.csv","pairs.csv","norm.csv","finite.csv","shared.csv")
    f=dst/"geoproof.json"
    ar.put(f,dict(sha256={k:ar.stamp(dst/k)for k in names}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for name in names:
            z.writestr(zipfile.ZipInfo(name),(dst/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("manifest.json"),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(dst.parent/("geometry68_"+h[:12]+".zip"),buf.getvalue())
    print("geometry",h,len(buf.getvalue()),flush=True)


if __name__=="__main__":release(sys.argv[1])
