"""Learning an unknown map from measurements made outside the hole.

Input unit: one trajectory and one fixed query center with disjoint earlier
support. Each map is estimated *without* using any of the query values.
Everything that depends on the query is row-separable. No panel identifier
enters these calculations. Protocol details in HISTORY67.md.
"""
from dataclasses import dataclass
import numpy as np

H=64
S=8
Y=16
LAM=(.003,.1,1.)
KERNEL=("Increment","Profile","Coupled","Local","Matern","Advective")
INDEX=tuple((k,v)for k in KERNEL for v in LAM)
LEARN=len(INDEX)
CANDIDATES=tuple(k+"_"+str(j)for k in KERNEL for j in range(len(LAM)))+("Analogs","POD")
N=len(CANDIDATES)
BLOCKS={"Time":np.arange(H).reshape(S,S),
        "Side":np.arange(H).reshape(S,2,S//2).transpose(1,0,2).reshape(2,H//2)}


def center(x):return x-x.mean(-1,keepdims=True)


def rms(x):
    return np.sqrt(np.mean(np.square(x),axis=-1))


def indices(plan):
    ids=np.arange(75)
    now=ids[plan[:,2]==0]
    prev=np.array([ids[(plan[:,2]==-1)&(plan[:,:2]==plan[k,:2]).all(-1)][0]for k in now])
    return now,prev


def change(x,plan):
    i,j=indices(plan)
    return x[...,i]-x[...,j]


def units(x,plan):
    """Use a different local amplitude for each packet, including support."""
    assert x.ndim==2 and x.shape[1]==75
    z=np.asarray(x,dtype="d")
    d=change(z,plan)
    pilot=z[:,:27].reshape(-1,3,9)
    speed=np.diff(pilot,axis=1)
    accel=speed[:,1]-speed[:,0]
    base=center(z-z[:,:1])
    unit=np.sqrt(rms(d)**2+rms(accel)**2+(.03*rms(base))**2)
    unit=np.where(unit>1.e-28,unit,1.)[:,None]
    def unitvec(q):
        return q/np.sqrt((q*q).sum(1,keepdims=True)+1.e-24)
    a=unitvec(np.concatenate([center(d),.25*d],1)/unit)
    b=unitvec(base/unit)
    c=unitvec(np.concatenate([center(accel),.1*accel],1)/unit)
    # Keep phase. A sign change in the field negates all linear features.
    h=np.concatenate([a,b,c],1)/np.sqrt(3.)
    return unit,(a,b,h)


def grams(x,z):
    """Training or cross Gram matrices. No feature normalization across rows."""
    a,b,h=x
    at,bt,ht=z
    da=a@at.T
    db=b@bt.T
    dh=h@ht.T
    r2=((h*h).sum(1)[:,None]+(ht*ht).sum(1)[None]-2.*dh).clip(min=0.)
    r=np.sqrt(3.*r2)
    # Last model estimates a conditional temporal map using a level kernel
    # as a modulator. This is PSD by the Schur product theorem.
    return np.stack((da,db,dh,np.exp(-2.*r2),(1.+r)*np.exp(-r),da*(.30+.70*db**2)))


def safe_mean(x,axis=-1):
    total=x.sum(axis=axis,keepdims=True)
    return x/np.maximum(total,1.e-24)


def neighbors(gram,train):
    k=min(5,len(train))
    d=gram[:,train]
    i=np.argsort(-d,axis=1,kind="stable")[:,:k]
    s=np.take_along_axis(d,i,axis=1)
    z=np.zeros_like(gram)
    np.put_along_axis(z,train[i],safe_mean(np.exp(7.*(s-s[:,:1]))),axis=1)
    return z


def projection(G,test,train):
    """Truncated SVD least squares on the joint packet representation."""
    eig,v=np.linalg.eigh(G[np.ix_(train,train)])
    idx=np.flatnonzero(eig>max(1.e-9,.001*eig.max()))[-8:]
    p=v[:,idx]
    w=np.zeros_like(test)
    w[:,train]=((test[:,train]@p)/eig[idx])@p.T
    return w


@dataclass
class Bank:
    """Linear maps from proxy change fields to response candidates."""
    plan:np.ndarray
    train:np.ndarray
    scale:np.ndarray
    features:tuple
    inv:np.ndarray
    gram:np.ndarray
    cv:dict

    @classmethod
    def build(cls,x,plan):
        assert x.shape==(H,75)
        scale,feat=units(x,plan)
        gram=grams(feat,feat)
        reg=np.repeat(gram,len(LAM),axis=0)
        reg+=np.tile(LAM,len(KERNEL))[:,None,None]*np.eye(H)[None]
        inv=np.linalg.inv(reg)
        rows=np.arange(H)
        maps={}
        for mode,folds in BLOCKS.items():
            pred=np.zeros((N,H,H))
            for test in folds:
                train=np.setdiff1d(rows,test)
                # A deleted-block inverse identity, equivalent to solving
                # each training fold from scratch, including the ridge.
                p=inv[:,test]
                w=-np.linalg.solve(p[:,:,test],p[:,:,train])
                pred[:LEARN,test[:,None],train[None]]=w
                pred[-2,test]=neighbors(gram[3,test],train)
                pred[-1,test]=projection(gram[2],gram[2,test],train)
                assert not np.any(pred[:,test][:,:,test])
            maps[mode]=pred
        return cls(plan,x,scale,feat,inv,gram,maps)

    def query(self,x):
        scale,features=units(x,self.plan)
        gram=grams(features,self.features)
        raw=np.repeat(gram,len(LAM),axis=0)
        kernels=raw@self.inv
        rows=np.arange(H)
        w=np.concatenate((kernels,neighbors(gram[3],rows)[None],
                          projection(self.gram[2],gram[2],rows)[None]),0)
        p=np.einsum("kbj,kbj->bk",kernels,raw)
        return w,scale,p

    def predict(self,y,x):
        """Support fields and query inputs only. Also return projected power."""
        assert y.shape==(H,Y)
        z=y.astype("d")/self.scale
        held={k:(v@z).transpose(1,0,2)*self.scale[:,None] for k,v in self.cv.items()}
        w,scale,power=self.query(x)
        q=(w@z).transpose(1,0,2)*scale[:,None]
        return held,q,power

def pay(v,y):
    """Errors in the primary measured loss, with candidate axis second."""
    return rms(center(v-y[:,None]))


def simplex(v):
    """Euclidean projection onto a probability simplex, along the last axis."""
    a=-np.sort(-v,axis=-1)
    k=np.arange(1,v.shape[-1]+1)
    t=(a.cumsum(-1)-1.)/k
    j=(a>t).sum(-1,keepdims=True)-1
    return (v-np.take_along_axis(t,j,axis=-1)).clip(min=0.)


def mix(w,z):
    return np.einsum("k,nkd->nd",w,z)


def fit_weights(d,groups,prior,steps=32,penalty=.012,robust=True):
    """Minimize a smoothed worst-transfer error over the probability simplex.

    d contains centered discrepancies, with one record per independent
    holdout prediction and risk carried in native units. groups partitions
    residuals into domains (here two disjoint spatial regions and a time
    transfer test). Each population is normalized once, not each sample.
    """
    assert d.ndim==3 and len(d)==len(groups)and prior.shape==(d.shape[1],)
    assert np.allclose(prior.sum(),1.)and (prior>=0).all()
    k=np.unique(groups)
    membership=(k[:,None]==groups[None]).astype("d")
    m=safe_mean(membership)
    temp=.065
    def evaluate(w):
        r=mix(w,d)
        norm=np.sqrt((r*r).mean(-1)+1.e-6)
        losses=m@norm
        if robust:
            rel=np.exp((losses-losses.max())/temp)
            lam=safe_mean(rel)
            risk=losses.max()+temp*np.log(rel.mean())
        else:
            risk=losses.mean()
            lam=np.ones(len(m))/len(m)
        sensitivity=(lam@m)/norm
        grad=np.einsum("i,ij,ikj->k",sensitivity,r,d)/d.shape[2]
        delta=w-prior
        return risk+penalty*(delta@delta),grad+2.*penalty*delta
    # A bounded Armijo search avoids a data-dependent training budget.
    w=prior.copy()
    rate=1.
    best,grad=evaluate(w)
    for i in range(steps):
        test=simplex(w-rate*grad)
        val,g=evaluate(test)
        if val<=best+.1*grad@(test-w):
            w,best,grad=test,val,g
            rate=min(5.,rate*1.2)
        else:rate*=.5
    return w,float(best)


def groups():
    return np.r_[np.zeros(H,int),1+(np.arange(H)%8>=4)]


def weights(proxy,truth,prior,robust=True,penalty=.012):
    truth=center(truth.astype("d"))
    mat=np.concatenate([center(proxy[k])-truth[:,None]for k in BLOCKS])
    avg=rms(truth).mean()
    if avg<1.e-28:return prior.copy(),0.
    return fit_weights(mat/avg,groups(),prior,robust=robust,penalty=penalty)


def summarize(x):
    """Pilot similarity from increments, level shapes and temporal curvature."""
    assert x.shape[1]==27
    p=x.astype("d").reshape(-1,3,9)
    change=np.diff(p,axis=1)
    def unit(t):
        y=t.reshape(len(t),-1)
        return y/np.sqrt((y*y).sum(1,keepdims=True).clip(min=1.e-30))
    a=unit(center(p[:,2]))
    b=unit(change)
    c=unit(center(change[:,1]-change[:,0]))
    u=rms(change.reshape(len(p),-1))
    z=rms(center(p.reshape(len(p),-1)))
    r=np.log1p(u/(.02*z+1.e-28))
    return np.column_stack([a,b,c,r*.4])


def localized(p,q):
    """Query-wise support weights. The centered target is sign equivariant."""
    a,b=map(summarize,(p,q))
    same=((b[:,None]-a[None])**2).sum(2)
    opp=((b[:,None,:-1]+a[None,:,:-1])**2).sum(2)+(b[:,None,-1]-a[None,:,-1])**2
    d=np.minimum(same,opp)
    soft=safe_mean(np.exp(-1.5*(d-d.min(1,keepdims=True))))
    # A near-exact match among 64 samples should still have competition.
    return .75*soft+.25/len(a)


def select(w,y,cost):
    """Value relative to zero on nearby pilots. Recenter across actions."""
    scores=(cost-rms(center(y))[:,None])
    return -(w@scores)


def joined(base,delta,anchor):
    # Zero, single anchor, direct proxy projection, residual transfer.
    return np.concatenate([anchor[:,None]*0.,anchor[:,None],base,
                           anchor[:,None]+delta],1)


def prior(n=N):
    q=np.zeros(2+2*n)
    q[1]=1.
    return q


def evaluate_rules(y,anchors,base,cv,bank,x,paid):
    """Every arm sees the same support. No access to another purchase."""
    assert anchors.shape==(H,Y)and paid.shape==(len(x),Y)
    residual=bank.predict(y-anchors,x)
    other={k:joined(cv[k],residual[0][k],anchors)for k in BLOCKS}
    q=joined(base,residual[1],paid)
    p=prior()
    robust,obj=weights(other,y,p)
    average,_=weights(other,y,p,robust=False)
    time,_=weights(dict(Time=other["Time"],Side=other["Time"]),y,p,robust=False)
    raw=pay(other["Time"],y)
    side=pay(other["Side"],y)
    choose=(raw+side).mean(0).argmin()
    pick=raw.mean(0).argmin()
    losses=raw.mean(0)
    scale=max(float(rms(center(y)).mean()),1.e-28)
    coef=safe_mean(np.exp((-8.*(losses-losses.min())/scale).clip(min=-500.)))
    res=dict(Guarded=mix(robust,q),Average=mix(average,q),TimeStack=mix(time,q),
             BothBest=q[:,choose],TimeBest=q[:,pick],SoftCV=mix(coef,q))
    return res,robust,obj
