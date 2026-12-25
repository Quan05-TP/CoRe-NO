"""A mixture of conditional source laws. All layout moments use 75 readings.

Removal of the pilot mean makes the features level invariant. A common
unknown positive scale per example is integrated out with log-uniform
weight. The likelihood is on the 74 non-constant coordinates.
"""
import numpy as np
from scipy.special import logsumexp
import csv
from threadpoolctl import threadpool_limits
from . import data as D, design as B


def rms(a):
    return np.mean(a*a,axis=-1)**.5


def chunks(root,split):
    for law in ("flow","Layer","Gauss","Shot"):
        yield from D.source(root,law,split)


def released(root):
    with np.load(root/"history.npz")as f:
        yield from D.reports((f["x"],f["y"]))


def combined(root,split="Check"):
    yield from chunks(root,split)
    yield from released(root)


def basis():
    w=np.zeros(75)
    w[:16]=.25
    q=np.linalg.qr(w[:,None],mode="complete")[0][:,1:]
    assert np.max(abs(q[:16].sum(0)))<1.e-12
    return q


def fit(src,layout,eta):
    q=basis()
    args=[]
    for k,(X,Y),_ in src:
        x=X[:,layout].astype(float)
        x=x-x[:,:16].mean(1,keepdims=True)
        s=np.std(x,1,keepdims=True).clip(1.e-9)
        z=x@q/s
        n=len(x)
        a=z.T@z/n
        a+=np.eye(len(a))*eta**2
        r=(z.T@(Y/s))/n
        c=np.linalg.cholesky(a)
        u=np.linalg.inv(c)
        args.append((np.linalg.solve(a,r),u.T,-np.log(np.diag(c)).sum()))
    return tuple(map(np.stack,zip(*args)))


def predict(data,x,names,temperatures=(1.,4.,12.)):
    assert x.shape[1]==75
    x=x.astype(float)
    v=(x-x[:,:16].mean(1,keepdims=True))@basis()
    operator,inv,logdet=data
    d=np.stack([((v@u)**2).sum(-1) for u in inv],1)
    ll=logdet[None]-37*np.log(d.clip(1.e-36)/74.)
    ys=np.stack([v@a for a in operator],1)
    prior=np.log(B.weights(names))
    z=[]
    for t in temperatures:
        scores=ll/t+prior
        p=np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
        z.append((p[:,:,None]*ys).sum(1))
    return np.stack(z,1)


def stats(y,p):
    dy=rms(y).mean()
    s=rms(y-p)
    num=(y*p).sum()
    denom=np.linalg.norm(p)*np.linalg.norm(y)
    return dict(n=len(y),skill=100.*(1.-s.mean()/dy),cosine=num/max(denom,1.e-18),
                amplitude=rms(p).mean()/dy,win=(s<rms(y)).mean(),
                error=s.mean(),baseline=dy)


def save(dest,rows):
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(root,layout_file,eta=(.02,.08),temp=(1.,4.,12.)):
    with threadpool_limits(1):
        training=list(chunks(root,"Study"))
        validation=list(chunks(root,"Cal"))
        test=list(combined(root))
        plan=B.load(layout_file)
        names=[k for k,_,_ in training]
        out=[]
        for label,layout in plan.items():
            for noise in eta:
                model=fit(training,layout,noise)
                for split,panels in (("Cal",validation),("Eval",test)):
                    for k,(x,y),_ in panels:
                        p=predict(model,x[:,layout],names,temp)
                        for j,t in enumerate(temp):
                            out.append(dict(layout=label,noise=noise,temp=t,
                                    split=split,panel=k,**stats(y,p[:,j])))
            save(root/"pilot.csv",out)
            print(label,len(out),flush=True)
