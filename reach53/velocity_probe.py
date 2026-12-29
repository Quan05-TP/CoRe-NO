"""Can fitting transport on three exterior sides inform which time to query?"""
import sys
from pathlib import Path
import numpy as np
from .branch_responses import READERS,CLOCKS,d,SEEDS,stamp,get,load,read,GAPS
from .span_score import rows
from .branch_probe import feature,regressor
from .cut_plan import SITES
from .geometry import PRIMARY
from .metrics import auc

METHODS=("fixed","rate","slopes","translation","normal","strain","speed","all","incidence")
PANEL=d.PANELS


def stencils(x,l):
    """Four pairs of tangential and outward derivatives on a symmetric cut.

    The common observations are at -2,0. Use the inner two sites on
    each side. Uneven tangent spacings are accounted for analytically.
    All differences have one target pitch as the unit of length.
    """
    assert x.shape[1:]==(2,25)
    u=x[:,:,:24].astype("d").reshape(len(x),2,4,6)
    positions=(l.xy()[:24].reshape(4,6,2)+.5).astype(float)
    outward=positions[:,4:]-positions[:,1:3]
    outer_length=np.linalg.norm(outward,axis=-1)
    normal=outward/outer_length[...,None]
    delta=np.diff(positions[:,:4],axis=1)
    width=np.linalg.norm(delta,axis=-1)
    tangent=delta[:,:2]/width[:,:2,None]
    assert np.allclose(normal*tangent,0.)and np.all(width>0)
    size=np.sqrt(np.mean((u-u.mean((1,2,3),keepdims=True))**2,(1,2,3))).clip(1.e-13)
    u=(u-u.mean((1,2,3),keepdims=True))/size[:,None,None,None]
    rate=(u[:,1]-u[:,0])*.5
    mid=u.mean(1)
    tilt=np.diff(mid[:,:,:4],axis=-1)/width
    dt=(tilt[:,:,1:]*width[:,:2]+tilt[:,:,:2]*width[:,1:])/(width[:,1:]+width[:,:2])
    dn=(mid[:,:,4:]-mid[:,:,1:3])/outer_length
    gradient=dt[...,None]*tangent+dn[...,None]*normal
    return gradient,positions[:,1:3],rate[:,:,1:3],rate,mid,dt,dn


def basis(g,r,k):
    # These are linear spaces of possible velocity fields.
    n=r/np.linalg.norm(r,axis=-1,keepdims=True)
    s=np.einsum("bijk,ijk->bij",g,n)
    u,v=g[...,0],g[...,1]
    x,y=n[...,0],n[...,1]
    if k=="translation":return g
    if k=="normal":return s[...,None]
    if k=="strain":
        return np.stack((u*x-v*y,u*y,v*x),-1)
    raise ValueError(k)


def residual(B,y,omit=None,penalty=.12):
    """Scale-free ridge fit. Held-out sides cannot influence fitted coefficients."""
    n=len(y)
    m=B.shape[-1]
    ok=np.ones(4,bool)
    if omit is not None:ok[omit]=False
    z=B[:,ok].reshape(n,-1,m)
    t=y[:,ok].reshape(n,-1)
    a=z.transpose(0,2,1)@z
    ridge=penalty*np.trace(a,axis1=1,axis2=2)/m+1.e-12
    b=np.einsum("bnm,bn->bm",z,t)
    theta=np.linalg.solve(a+ridge[:,None,None]*np.eye(m),b[...,None])[...,0]
    fit=np.einsum("bijk,bk->bij",B,theta)
    return fit,theta


def stats(x,l):
    g,r,b,s,h,dt,dn=stencils(x,l)
    norm=lambda y:np.sqrt(np.mean(y.reshape(len(y),-1)**2,1)).clip(1.e-9)
    corr=lambda a,z:np.mean((a*z).reshape(len(a),-1),1)/(norm(a)*norm(z))
    def evidence(z):
        # Recoverability of a held exterior secant, not a test target.
        scale=norm(b)
        return [corr(b,z),np.log1p(norm(b-z)/scale),np.log1p(norm(z)/scale)]
    bank={}
    for k in ("translation","normal","strain"):
        B=basis(g,r,k)
        f,theta=residual(B,b)
        q=np.stack([residual(B,b,j)[0][:,j]for j in range(4)],axis=1)
        bank[k]=np.stack([*evidence(q),*evidence(f),np.log1p(norm(theta))],1)
    v=norm(s)/norm(h)
    ratio=norm(b)/norm(g)
    width=np.linalg.norm(np.diff((l.xy()[:24]+.5).reshape(4,6,2)[:,:4],axis=1),axis=-1)
    tang=np.diff(s[:,:,:4],axis=-1)/width
    k1=norm(tang)/norm(s)
    k0=norm(g)/norm(h)
    # A measured directional association is invariant under a shared sign flip.
    local=(b*dn).mean(2)
    e=(b*b).mean(2)
    w=(dn*dn).mean(2)
    beta=local/np.sqrt(1.e-18+e*w)
    energy=e.sum(1).clip(1.e-10)
    fraction=e/energy[:,None]
    roll=lambda x:np.roll(x,2,axis=1)
    log=lambda x:np.log(x.clip(1.e-4))
    bank["speed"]=np.stack([log(v),log(ratio),log(k0),log(k1),log(norm(dt)/norm(dn)),
                         log(k1/k0),k1.clip(0.,2.),log(v)**2],1)
    bank["incidence"]=np.stack([corr(b,dn),np.abs(corr(b,dt)),np.abs(corr(b,h[:,:,1:3])),
                    beta.mean(1),np.mean(beta**2,1),np.mean(beta*roll(beta),1),
                    np.sum(fraction*roll(fraction),1),np.sum(fraction**2,1),
                    (fraction*beta).sum(1), (fraction*beta**2).sum(1)],1)
    bank["all"]=np.hstack(list(bank.values()))
    bank["rate"]=np.stack([log(v),log(v)**2],1)
    bank["fixed"]=np.zeros((len(x),1))
    return bank


def library(root,cut,j):
    l=PRIMARY[2*j]
    table={}
    diagnostics=[]
    for k in PANEL:
        a=read(cut,k)
        stations=[SITES.index(tuple(q)) for q in l.xy()]
        x=a["x"][:,[2,4]][:,:,stations]
        # Common packet only, 2 x 25 floats.
        f=stats(x,l)
        f["slopes"],size=feature(x.reshape(len(x),50),a["t"],l.gap,"space",j%2)
        den=load(root/(k+".npz"),get(root/(k+".json"))["hash"])
        assert all(np.isfinite(u).all() for u in f.values())
        cost=den["cost"][:,:,:,j//2,:,2*(j%2):2*(j%2)+2,:].mean(0)
        _,u=np.unique(a["unit"],return_inverse=True)
        ix=np.random.default_rng(358395).permutation(u.max()+1)[u.ravel()]%4
        table[k]=(f,cost,den["den"],size,ix)
        for scale in np.unique(a["scale"]):
            mask=a["scale"]==scale
            for law in ("translation","strain","normal"):
                q=f[law][mask]
                diagnostics.append(dict(panel=k,gap=l.gap,spacing=l.spacing,scale=int(scale),model=law,
                                  windows=int(mask.sum()),held_cosine=q[:,0].mean(),
                                  held_median=np.expm1(np.median(q[:,1])),
                                  train_cosine=q[:,3].mean(),train_median=np.expm1(np.median(q[:,4])),
                                  speed=np.expm1(np.median(q[:,6]))))
    return table,diagnostics


def fit(table,keys,method):
    z=[]
    w=[]
    labels=[]
    for k,ix in keys:
        f,y,den,unit,group=table[k]
        amount=unit[ix,0].clip(1.e-10)
        delta=y[:,:,ix,0,0]-y[:,:,ix,1,0]
        w.append(amount/den[ix,0].sum())
        labels.append((delta.reshape(-1,len(amount)).T/amount[:,None]).clip(-40.,40.))
        z.append(f[method][ix])
    return regressor(np.concatenate(z),np.concatenate(labels),np.concatenate(w),
                     "simple" if method=="fixed" else "ridge")


def policies(table,j):
    from scipy.stats import rankdata
    l=PRIMARY[2*j]
    for k in PANEL:
        f,cost,den,unit,group=table[k]
        dim=len(den)
        for scope in ("transfer","group"):
            for method in METHODS:
                if scope=="transfer":
                    fn=fit(table,[(p,slice(None)) for p in PANEL if p!=k],method)
                    scores=fn(f[method])
                else:
                    scores=np.full((dim,len(READERS)*len(CLOCKS)),np.nan)
                    for i in range(4):
                        assert (group==i).any()
                        fn=fit(table,[(k,group!=i)],method)
                        scores[group==i]=fn(f[method][group==i])
                assert np.isfinite(scores).all()
                for ix,name in enumerate(READERS):
                    for ti,tick in enumerate(CLOCKS):
                        u=scores[:,ix*2+ti]
                        a=(u>0).astype(int)
                        y=cost[ix,ti]
                        r=y[np.arange(dim),a].sum(0)/den.sum(0)
                        m=y.sum(0)/den.sum(0)
                        mix=np.array([1-a.mean(),a.mean()])@m
                        best=int(m[:,0].argmin())
                        ceiling=y[:,:,0].min(1).sum()/den[:,0].sum()
                        rank=auc(y[:,0,0]>y[:,1,0],rankdata(u))
                        yield dict(panel=k,gap=l.gap,spacing=l.spacing,reader=name,clock=tick,
                                 scope=scope,rule=method,spatial=r[0],full=r[1],rate=a.mean(),
                                 mid=m[0,0],past=m[1,0],best=m[best,0],full_best=m[best,1],
                                 balanced=mix[0],oracle=ceiling,auc=rank)


def main(root,cut,out):
    assert stamp(cut/"manifest.json")==d.REF
    meta={}
    for k in PANEL:
        a=get(root/(k+".json"))
        assert tuple(a["models"])==READERS and tuple(a["seeds"])==SEEDS and tuple(a["ticks"])==CLOCKS
        meta[k]=a["hash"]
    compare=[]
    flags=[]
    for j in range(6):
        table,diagnostics=library(root,cut,j)
        compare+=list(policies(table,j))
        flags+=diagnostics
        print("checked",j,len(compare),flush=True)
    rows(out/"directions.csv",flags)
    rows(out/"timing.csv",compare)


if __name__=="__main__":main(*map(Path,sys.argv[1:4]))
