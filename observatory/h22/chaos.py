"""Development experiment on exterior cross-scale products.

The target is the SIGNED response projected onto the degrees of the
observed trace. No second-moment product of the target is a predictor.
Use one response normalization and small empirical orthogonal expansions.
"""
from pathlib import Path
import sys,time,json
import numpy as np
from . import bank as B,contrast as C

def design(x,epsilon):
    z,y,s=B.split(x)
    pilot=B.rms(z[:,:8]-z[:,8:16])
    pace=pilot+epsilon
    return z,y,s,pace

def normalize(y,s,p,rule):
    ratio=B.rms(y)/s
    r=np.median((ratio+.001)/p)
    if rule=="signed":
        amount=np.maximum(ratio,.0001)
        coef=p*r
    elif rule=="robust":
        amount=ratio+.08
        coef=r*p+.08
    elif rule=="plain":
        amount=coef=np.ones(len(y))
    elif rule=="local":
        amount=coef=p
    else:raise ValueError(rule)
    q=amount*s
    return (y/q[:,None]).clip(-3.,3.),r

def expand(w,clip):
    # Subtract identity in expectation for ideal whitened traces.
    n,k=w.shape
    x=w.clip(-clip,clip)if clip>0 else w
    b=x*np.minimum(1.,2.25/B.rms(x).clip(1.e-8))[:,None]
    i,j=np.triu_indices(k)
    return (b[:,i]*b[:,j]-np.equal(i,j))/(np.sqrt(1.+np.equal(i,j)))

def fit(x,k=14,reg=.002,weight=.25,norm="robust",eps=.005,band="predict",clip=3.):
    z,y,s,p=design(x,eps)
    u,r=normalize(y,s,p,norm)
    n=len(z)
    G=z.T@z/n
    a,w=C.whiten(G)
    g=w/(a+reg)[None,:]**.5
    v=z@g
    M=v.T@u/n
    if band=="predict":
        # Response-predictive directions are followed by the dominant
        # leftover trace modes. The order is fixed within the training fit.
        _,q=np.linalg.eigh(M@M.T+.002*np.diag(a))
    elif band=="energy":q=np.eye(len(a))
    elif band=="rough":q=np.eye(len(a))[:,::-1]
    else:raise ValueError("band")
    h=q[:,-k:]
    psi=expand(v@h,clip)
    mean=psi.mean(0)
    psi-=mean
    b=v.T@psi/n
    free=psi-v@b
    D=free.T@free/n
    gram=D+weight*np.eye(len(mean))
    cross=free.T@(u-v@M)/n
    m=np.linalg.solve(gram,cross)
    ll=w/(a+reg)[None,:]@w.T
    return (g,M,h,b,m,mean,r,ll,np.log(a+reg).sum(),np.log(p).mean(),np.log(p).std(),norm,clip,eps)

def forecast(x,model):
    g,M,h,b,m,mean,r,ll,det,mu,sd,norm,clip,eps=model
    z,_,s,p=design(x,eps)
    val=np.einsum("ni,ni->n",z@ll,z)/74
    ll=-.5*(74*np.log(val.clip(1.e-18))+det)
    d=((np.log(p)-mu)/max(sd,.1))**2
    v=z@g
    f=v@M
    q=(expand(v@h,clip)-mean-v@b)@m
    if norm=="signed":coef=r*p
    elif norm=="robust":coef=r*p+.08
    elif norm=="plain":coef=np.ones(len(p))
    elif norm=="local":coef=p
    mult=(s*coef)[:,None]
    return f*mult,q*mult,ll,d

def decode(x,models):
    fields=[forecast(x,m)for m in models]
    u,v,ll,r=[np.stack(z,axis=1)for z in zip(*fields)]
    z=x[:,:75]
    out=[]
    name=[]
    for k,p in C.design(z,ll,r).items():
        if k not in ("hybrid","saturated","likelihood"):continue
        a,b=np.einsum("sl,xslj->xsj",p,np.stack([u,v]))
        out.extend([a,a+b,b,a-b])
        name.extend([k+"."+t for t in ("linear","joint","even","reverse")])
    return np.stack(out,axis=1),name

def splits(train,cal,hist,mode,n=192):
    take=lambda x:B.select(x,mode)
    subset=lambda q:q[np.linspace(0,len(q)-1,min(n,len(q)),dtype=int)]
    return [take(x)for x in train],np.vstack([take(subset(q))for q in cal]),{k:take(x)for k,x in hist.items()}

def run(root,data=None,**config):
    start=time.time()
    train,cal,hist=(B.rows(root,"fit"),B.rows(root,"cal"),B.dev(root))if data is None else data
    trial={}
    for mode in B.MODES:
        a,b,c=splits(train,cal,hist,mode)
        M=[fit(x,**config)for x in a]
        v,methods=decode(b,M)
        s=B.rms(b[:,-16:])+.25*b[:,:75].std(1)+1.e-10
        g=C.optimize(v/s[:,None,None],b[:,-16:]/s[:,None])
        scores={}
        for k,q in c.items():
            v,labels=decode(q,M)
            if methods!=labels:raise AssertionError(k)
            r=v*g[None,:,None]
            Y=q[:,-16:]
            scores[k]={method:B.status(Y,field)for method,field in zip(methods,r.transpose(1,0,2))}
        trial[mode]=dict(arms=methods,gamma=g.tolist(),outcomes=scores)
    return dict(trial=trial,config=config,elapsed=time.time()-start)

def summary(d):
    print(d["config"],round(d["elapsed"],3))
    for mode,v in d["trial"].items():
        a=v["outcomes"]
        for j,m in enumerate(v["arms"]):
            if "hybrid"in m or m.endswith("joint"):
                print(mode,m,*(round(a[k][m]["gain"],2)for k in B.HISTORY),flush=True)

if __name__=="__main__":
    out=run(Path(sys.argv[1]))
    summary(out)
    with open(sys.argv[2],"x",encoding="utf8")as f:json.dump(out,f,allow_nan=False)
