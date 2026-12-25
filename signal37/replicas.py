"""Subspace experiment with independent unlabeled exterior calibration draws.

Do not pool evaluation records. Analytical Gaussian tests and separate
simulation archive splits provide replicas. No H31 or later test file.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from aperture32 import gaussian as G
from . import lag as L,identify as J,pilot, increments as I


def load(k,f):
    c=defaultdict(float)
    for d,v in k.items():
        c[d]=np.mean([f[i,j]for i,j in v])
    return c


def reconstruct(c,pilot=L.PILOT):
    t=J.cross(L.CORE,L.GRID[pilot])
    a=np.zeros((16,len(pilot)))
    for d,v in t.items():
        if d in c:
            for i,j,x in v:a[i,j]+=c[d]*x
    b=np.zeros((16,16))
    for d,v in J.contrast().items():
        if d in c:
            for i,j,x in v:
                b[i,j]+=c[d]*x
                b[j,i]=b[i,j]
    return a,b


def compact(mean,xx,cross,out,shift):
    # Pilot covariance uses measured coordinates directly. The ridge
    # may be zero for analytic positive-definite experiments.
    n=len(xx)
    s=shift*np.trace(xx)/n
    v=np.linalg.solve(xx+s*np.eye(n),cross.T)
    risk=out-cross@v
    return mean,v,(risk+risk.T)*.5


def exact(k,ix,shift=0.):
    covs=load(J.pairs(L.GRID[ix]),k)
    assert not J.measure(ix)["missing"]
    assert not J.measure(ix)["riskMissing"]
    c,y=reconstruct(covs)
    p=np.array([list(ix).index(u)for u in L.PILOT])
    return compact(np.zeros(16),k[np.ix_(p,p)],c,y,shift)


def analytic(ix,seed=371136,particles=200):
    rng=np.random.default_rng(seed)
    g=np.r_[L.GRID[ix],L.CORE]
    omega=rng.normal(size=(3,particles))*np.array([.52,.87,.95])[:,None]
    pr=rng.random(particles)
    pr/=pr.sum()
    phi=np.exp(1j*(g@omega))
    block=((phi*pr)@phi.T.conj()).real+.01*np.eye(len(g))
    _,v,r=exact(block[:75,:75],ix)
    ids=np.array([list(ix).index(u)for u in L.PILOT])
    t=np.eye(len(g))[76::2]-np.eye(len(g))[75::2]
    a=block[np.ix_(ids,ids)]
    cross=t@block[:,ids]
    ycov=t@block@t.T
    beta=np.linalg.solve(a,cross.T)
    target=ycov-cross@beta
    np.testing.assert_allclose(v,beta,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(r,target,atol=1.e-12,rtol=1.e-12)
    return dict(seed=seed,raw=np.trace(ycov),remaining=np.trace(r),
            betaError=abs(v-beta).max(),riskError=abs(r-target).max())


def stress(root,dest):
    plans=pilot.designs(root)
    rows=[]
    for i in range(32):
        for k in ("risk25","risk26","risk30","risk68"):
            rows.append(dict(layout=k,**analytic(plans[k],371136+13*i)))
    G.save(dest,rows)
    return rows


class Maps:
    def __init__(self,ix):
        self.ix=ix
        self.p=np.array([list(ix).index(u)for u in L.PILOT])
        self.w=np.eye(75)[:,self.p]
        self.d=self.w[:,:8]-self.w[:,8:]
        self.g=L.GRID[ix]
        self.pairs=J.pairs(self.g)
        self.links,self.match=I.observed(self.g)
        a,b=self.links.T
        self.inc=np.eye(75)[:,a]-np.eye(75)[:,b]
        self.lag=I.operators()[0]
        assert np.array_equal(self.g[self.p],L.GRID[L.PILOT])
        self.cm=self.cache()

    def cache(self):
        # Three sparse linear maps from observed second moments to a
        # response covariance. Compile once for all calibration draws.
        t=J.cross(L.CORE,L.GRID[L.PILOT])
        cm=np.zeros((16,16,75,75))
        for d,items in t.items():
            hits=self.pairs.get(d,())
            for k,j,sign in items:
                for a,b in hits:cm[k,j,a,b]+=sign/len(hits)
        cov=np.zeros((16,16,75,75))
        for d,items in J.contrast().items():
            hits=self.pairs.get(d,())
            for k,j,c in items:
                for a,b in hits:
                    cov[k,j,a,b]+=c/len(hits)
                    cov[j,k,a,b]=cov[k,j,a,b]
        stable=np.zeros((16,8,75,75))
        for d,items in self.lag.items():
            hits=self.match.get(d,())
            for k,j in items:
                for a,b in hits:
                    stable[k,j]+=np.outer(self.inc[:,a],self.inc[:,b])/len(hits)
        from scipy.sparse import csr_matrix
        return tuple(csr_matrix(c.reshape(-1,75*75))for c in (cm,cov,stable))

    def operators(self,x,levels=False):
        avg=x.mean(0)
        x=x-avg
        sample=x.T@x/(len(x)-1)
        p=self.w
        d=self.d
        cm,cov,stable=(np.asarray(m@sample.ravel()).reshape(16,-1)for m in self.cm)
        if levels:
            yield "Level",avg@p,p,p.T@sample@p,cm,cov
        yield "Difference",avg@d,d,d.T@sample@d,cm[:,:8]-cm[:,8:],cov
        yield "Paired",avg@d,d,d.T@sample@d,stable,cov

    def responses(self,x,u,shifts):
        for name,avg,p,a,c,b in self.operators(x,True):
            for s in shifts:
                _,v,r=compact(avg,a,c,b,s)
                z=(u@p-avg)@v
                yield name,s,z,r


def diagnostic(root,dest):
    # Cal and Check are independent draws from the same simulator,
    # with mesh/parameter/gap differences. Do not call them iid.
    with threadpool_limits(1):
        l=pilot.designs(root)
        models={k:Maps(l[k])for k in ("fixed","risk25","dJoint","dPilot","cover25","dense18","Tracks")}
        out=[]
        check={k:(x,y,g)for k,(x,y),g in G.chunks(root,"Check")}
        for k,(x,y),g in G.chunks(root,"Cal"):
            q,t,_=check[k]
            for name,b in models.items():
                u=q[:,b.ix].astype(float)
                data=x[:,b.ix].astype(float)
                for n in (128,1024,len(data)):
                    for method,eta,z,r in b.responses(data[:n],u,(.01,.2,2.,10.)):
                        out.append(dict(panel=k,design=name,method=method,ridge=eta,ncal=n,
                              groups=len(set(g[:n])),negative=(np.linalg.eigvalsh(r)<0.).sum(),
                              risk=np.trace(r),**G.stats(t,z)))
                for method,p in (("OracleD",b.d),("OracleP",b.w),("OracleAll",np.eye(75))):
                    a=data@p
                    a-=a.mean(0)
                    cov=a.T@a/(len(a)-1)
                    for eta in (.01,.2,2.,10.):
                        v=np.linalg.solve(cov+eta*np.trace(cov)/len(cov)*np.eye(len(cov)),a.T@y/(len(a)-1))
                        z=((u-data.mean(0))@p)@v
                        out.append(dict(panel=k,design=name,method=method,ridge=eta,ncal=len(data),
                            groups=len(set(g)),negative=-1,risk=np.nan,**G.stats(t,z)))
            print("panel",k,len(out),flush=True)
        G.save(dest,out)
        return out
