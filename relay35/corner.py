"""Signed continuation diagnostics on historical and simulated cases only."""
import numpy as np
from . import guard,source


def design():
    a=guard.addresses()
    lookup={tuple(v):j for j,v in enumerate(a)}
    time=np.array([v for v in a if tuple(v-[0,0,1])in lookup])
    pairs=np.array([[lookup[tuple(r)],lookup[tuple(r-[0,0,1])]]for r in time])
    idx=np.stack(np.indices((4,4)),2).reshape(-1,2)+8
    assert len(time)==55
    return time,pairs,idx


def split(x):
    a,j,target=design()
    z=x[:,j[:,0]].astype(float)-x[:,j[:,1]].astype(float)
    return a,z,target


def patterns():
    a,_,target=design()
    x,y,t=a.T
    for k,select in (("next",t==0),("all",t<=0),("sides",y%11==4),
                    ("poles",(x==4)|(x==15)),("rim",(y==3)|(y==16)),
                    ("old",t<0)):
        for s in (1.4,3.8,1.e4):
            q=a[select,:2]
            d=(q[:,None,:]-target[None])**2
            w=np.exp(-.5*d.sum(2)/s**2)
            w/=w.sum(0)
            v=np.zeros((55,16))
            v[select]=w
            yield k+str(s),v


def proxy(v,y):
    ratio=np.sqrt(np.mean(y*y,axis=-1))
    power=np.sqrt(np.mean(v*v,axis=-1))
    den=np.maximum(1.e-40,power*ratio[:,None])
    xy=np.mean(v*y[:,None],axis=-1)
    c=xy/den
    upper=(np.abs(c)*ratio[:,None]).mean(0)/np.mean(ratio)
    pos=(c*ratio[:,None]).mean(0)/np.mean(ratio)
    align=xy/np.maximum(1.e-40,power**2)
    unit=np.sqrt(np.mean((y[:,None]-v*align[...,None])**2,axis=-1))
    move=np.sqrt(np.mean((y[:,None]-v*align.clip(0,2)[...,None])**2,axis=-1))
    return (c.mean(0),pos,upper,1.-unit.mean(0)/np.mean(ratio),1.-move.mean(0)/np.mean(ratio))


def prior(x,y):
    keys,values=zip(*patterns())
    a,z,target=split(x)
    v=(z@np.stack(values,1).reshape(55,-1)).reshape(len(z),-1,16)
    return keys,proxy(v,y)


def tables(args,root):
    from . import replay
    for n,x,y in replay.released(args,root):
        k,res=prior(x,y[:,source.D.I.CORE])
        for i,key in enumerate(k):
            yield dict(panel=n,rule=key,cosine=res[0][i],signed=res[1][i],upper=res[2][i],
                       oracle=res[3][i],positive=res[4][i])


def scaled(args,root,folder,model,seed):
    from . import replay
    from reach33 import innovation as I
    from relay34 import study as S
    import torch
    torch.set_num_threads(1)
    take=source.D.I.CORE
    def rms(x):return np.sqrt((x.astype(float)**2).mean(-1))
    def scale(x):
        e,l,u=I.V.basis(I.D.C.A.MODE)
        _,_,r,s=I.V.normalize(torch.tensor(x),e,l,u)
        return (r*s).numpy()[:,0],s.numpy()[:,0]
    for b,net in replay.load(folder,model,seed):
        for name,x,y in replay.released(args,root):
            v=S.read(net,x,device="cpu")[:,take]
            y=y[:,take]
            s,p=scale(x)
            base=rms(y).mean()
            amp=rms(v)
            xy=(v*y).mean(1)
            unit=xy/(1.e-25+rms(y)*amp)
            a=xy/np.maximum(1.e-25,amp**2)
            h=np.arange(-.5,2.55,.05)
            e=np.array([rms(y-t*v).mean()for t in h])
            best=y-v*a.clip(0.,2.)[:,None]
            yield dict(model=model,seed=seed,budget=b,panel=name,change=np.median(s/p),
                       truth=np.median(rms(y)/s),prediction=np.median(amp/s),
                       cosine=unit.mean(),skill=100.*(1.-rms(y-v).mean()/base),
                       factor=h[e.argmin()],tuned=100.*(1.-e.min()/base),
                       oracle=100.*(1.-rms(best).mean()/base))
