"""Learn cross-depth agreement in the training bank, then test it on historical profiles.

The WAVE diagnostic for aligned signed quadratures has 2 x 4 x 4 degrees
of freedom on every depth. In THERMAL focus on mean vs texture at fixed area.
The same readers, observations, mixer and time direction are used on both.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from . import bank as B,contrast as C,chaos as O

DIMS=(10,8,6,4)
def split(v):
    x=np.asarray(v).reshape(-1,5,10,10)
    basis=[]
    for d in DIMS:
        lo=(10-d)//2
        m=x[:,:,lo:lo+d,lo:lo+d].mean((-1,-2))
        basis.append(m)
    means=np.stack(basis,-1)
    q=means.copy()
    q[:,:,1:]=np.diff(means,axis=-1)
    last=x[:,:,3:7,3:7].reshape(-1,5,16)
    return q,last-means[:,:,3:]

def reduce(v):
    q,b=split(v)
    # Consecutive increments t=-1.5,-.5,.5,1.5 on each ray.
    f=v.reshape(-1,5,10,10)[:,1:]
    re=.5*(f[:,0]-f[:,2])
    im=.5*(f[:,3]-f[:,1])
    def quadrature(a):
        return np.stack([a[:,3:7,:5],a[:,3:7,::-1][:,:,:5],
                    a[:,:5,3:7].transpose(0,2,1),a[:,::-1,3:7].transpose(0,2,1)[:,:,:5]],1)
    ph=quadrature(re)+1j*quadrature(im)
    return q[:,-1],b[:,-1],ph.reshape(-1,16,5)

def contrast(x,y):
    v=np.sum(np.abs(x)**2)
    w=np.sum(np.abs(y)**2)
    re=np.real(np.sum(np.conj(x)*y))
    return dict(ratio=v/max(w,1.e-36),cos=re/np.sqrt(max(1.e-36,v*w)),
             gain=100*(2.*re-v)/max(w,1.e-36))

def decomposed(x,y):
    a,b,c=reduce(x)
    d,e,f=reduce(y)
    z={k:contrast(u,v)for k,u,v in (("mean",a.sum(-1),d.sum(-1)),("texture",b,e))}
    for j,name in enumerate(DIMS):
        z.update({str(name):contrast(a[:,j],d[:,j])})
    for j in range(5):
        z.update({"depth"+str(j+1):contrast(c[...,j],f[...,j])})
    for j in range(1,5):
        z["cross1to"+str(j+1)]=contrast(c[...,0].conj()*c[...,j],f[...,0].conj()*f[...,j])
    z["endpoint"]=B.status(y[:,B.CENTER],x[:,B.CENTER])
    return z

def observations(z,plan):
    # Two complete snapshots always available. For older records reversed
    # sign is applied to within-site deviations from the local station mean.
    idx={}
    for j,(x,y,t)in enumerate(plan):idx.setdefault((x,y),[]).append(j)
    base=z.copy()
    reverse=z.copy()
    old=z.copy()
    mask=np.zeros(len(plan),bool)
    for k,ids in idx.items():
        j=np.array(ids)[plan[ids,2].argsort()]
        base[:,j]=z[:,j].mean(-1,keepdims=True)
        reverse[:,j]=z[:,j[::-1]]
        prior=j[plan[j,2]<0]
        now=j[plan[j,2]==0]
        if len(prior)and len(now):
            old[:,now]=z[:,prior[-1:]]
            mask[now]=True
    if mask.sum()<8:raise ValueError("last time")
    return dict(actual=z,reverse=reverse,flip=2.*base-z,static=base,without_last=old)

def fit(rows,field,reg=.003,weight=.4,k=14):
    x,y,s=B.split(rows)
    p=B.rms(x[:,:8]-x[:,8:16])+.005
    t=B.rms(y)
    n=len(x)
    r=np.median((t+.001*s)/(p*s))
    norm=t+.08*s
    Y=(field/norm[:,None]).clip(-5,5)
    G=x.T@x/n
    a,w=C.whiten(G)
    g=w/(a+reg)[None,:]**.5
    v=x@g
    M=v.T@Y/n
    _,q=np.linalg.eigh(M[:,B.CENTER]@M[:,B.CENTER].T+.002*np.diag(a))
    h=q[:,-k:]
    psi=O.expand(v@h,3.)
    mu=psi.mean(0)
    psi-=mu
    b=v.T@psi/n
    free=psi-v@b
    gram=free.T@free/n+weight*np.eye(len(mu))
    u=np.linalg.solve(gram,free.T@(Y-v@M)/n)
    return dict(g=g,M=M,h=h,b=b,u=u,mean=mu,r=r,ll=g@g.T,det=np.log(a+reg).sum(),
                mu=np.log(p).mean(),sd=np.log(p).std())

def one(z,s,p,m):
    val=np.einsum("ni,ni->n",z@m["ll"],z)/74
    ll=-.5*(74*np.log(val.clip(1.e-18))+m["det"])
    d=((np.log(p)-m["mu"])/max(m["sd"],.1))**2
    scale=(s*(m["r"]*p+.08))[:,None]
    v=z@m["g"]
    raw=v@m["M"]
    delta=(O.expand(v@m["h"],3.)-m["mean"]-v@m["b"])@m["u"]
    return raw*scale,delta*scale,.13*ll-.5*d

def mix(bank,x):
    z,_,s,p=O.design(x,.005)
    a,b,ll=[np.stack(t,axis=1)for t in zip(*(one(z,s,p,m)for m in bank))]
    prob=C.sm(ll)
    return np.einsum("sl,xslj->xsj",prob,np.stack([a,b])),prob

def run(root,labels):
    train=B.rows(root,"fit")
    cal=B.rows(root,"cal")[6:]
    fields=B.labels(root,train)
    train=train[6:]
    Y=dict(np.load(labels,allow_pickle=False))
    hist=B.dev(root)
    res={}
    for mode in B.MODES:
        pick=lambda x:B.select(x,mode)
        plan=B.geometry(mode)[0]
        ops=[fit(pick(x),v)for x,v in zip(train,fields)]
        # Equal-source validation. Only the 16 target columns, never a test history.
        s=min(map(len,cal))
        val=pick(np.vstack([x[np.linspace(0,len(x)-1,s,dtype=int)]for x in cal]))
        ap,_=mix(ops,val)
        g=ap.sum(0)[:,B.CENTER]
        y=val[:,-16:]
        u=B.rms(y)+.25*val[:,:75].std(1)+1.e-9
        gamma=C.optimize((g/u[:,None])[:,None],y/u[:,None])[0]
        for k,q in Y.items():
            w=pick(hist[k])
            np.testing.assert_array_equal(q[:,B.CENTER],w[:,-16:])
            cases=observations(w[:,:75],plan)
            for label,meas in cases.items():
                x=np.column_stack([meas,np.zeros_like(w[:,-16:])])
                pred,prob=mix(ops,x)
                test=dict(complete=pred.sum(0))
                if label=="actual":test.update(linear=pred[0],even=pred[1],reversed=pred[0]-pred[1])
                for method,out in test.items():
                    z=decomposed(out*gamma,q.astype("f8"))
                    rec=dict(gamma=gamma,score=z,weights=prob.mean(0).tolist())
                    res["/".join([mode,k,label,method])]=rec
                    print(mode,k,label,method,*(round(z[t]["gain"],2)for t in
                        ("endpoint","mean","texture","depth1","depth5")),flush=True)
    return res

if __name__=="__main__":
    res=run(Path(sys.argv[1]),Path(sys.argv[2]))
    with open(sys.argv[3],"x",encoding="utf8")as f:json.dump(res,f,allow_nan=False)
