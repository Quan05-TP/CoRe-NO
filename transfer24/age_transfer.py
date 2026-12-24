"""Conditional propagation in a basis of temporal and spatial contrasts.

A single trace produces an ordered strip forecast. Express the action
through data-dependent transmission from incoming modes and a direct
base term. Interventions constrain the *combined* map. The second lag,
the matched sign, and the width-matched response are never model inputs.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import age_ready as Z, age_gain as F
B,A,R=Z.B,Z.A,Z.R
T,I,N,C=R.T,R.T.I,R.T.N,R.T.C
K=16


def cosine(n):
    w=np.cos((np.arange(n)[:,None]+.5)*np.arange(n)*np.pi/n)*np.sqrt(2./n)
    w[:,0]/=np.sqrt(2.)
    return w.astype("f4")


def window(mode):
    g=B.geometry(mode)[0]
    index={tuple(z):j for j,z in enumerate(g)}
    lags=((0,-1,-4,-8)if mode==B.MODES[0]else (0,-1,-2,-3))
    return np.asarray([[[index[x,k,t]for x in range(8,12)] for k in (4,15)]for t in lags])


def change(mode,kind):
    # Hilbert-like quarter-turn and even blocks for the four received
    # values. The sampling intervals are not assumed to be uniform.
    d=cosine(4)
    h=np.array([[1.,1.,1.,1.],[1.,1.,-1.,-1.],[1.,-1.,-1.,1.],[1.,-1.,1.,-1.]],"f4")*.5
    W=np.eye(75,dtype="f4")[window(mode)].reshape(-1,75)
    v=cosine(2)
    eye=np.eye(4,dtype="f4")
    # Zero-mean temporal, DC-transverse, then scale-changing terms.
    if kind=="Wrong":
        W=W.reshape(4,2,4,-1)[[1,3,0,2]].reshape(32,-1)
    if kind=="Space":
        h=eye
    if kind=="Clock":
        d=eye
    a=np.kron(h,np.kron(v,d.T))@W
    return a.T.copy()


def inputs(x,mode):
    z,s,_=I.design(x,np.zeros_like(x,bool),mode)
    return z,s


def parameters(x,mode,kind):
    z,s=inputs(x,mode)
    mu,sd=N.statistics(z)
    basis=change(mode,kind)
    u=(z[:,:75]@basis)
    _,dev=N.statistics(u)
    return mu,sd.clip(.17),basis,dev.clip(.075)


def feature(x,mode,stats):
    z,s=inputs(x,mode)
    mu,sd,basis,dev=stats
    a=(z[:,:75]@basis)/dev
    return (z-mu)/sd,s,a


def vector(y,a,kind):
    # Local transport of observed energy. One generator per mode,
    # grouped by their respective cross-face frequencies.
    if kind not in ("Flow","Wrong","Space","Clock","Mix","Plain"):
        return y[:,:160],None
    u=y[:,160:160+16*K].reshape(len(y),K,16)
    g=y[:,160+16*K:].reshape(len(y),K,32)
    if kind=="Plain":
        b=np.ones_like(a)
    else:
        b=a
    v=np.sum(g*b[:,None],axis=-1)
    z=cosine(4)
    transform=np.kron(z,z)
    if kind=="Mix":
        # Fully coupled action instead of blockwise wavelet gains.
        m=1.
    else:
        m=(.27+.73*(np.arange(16)[:,None]//4==np.arange(16)[None,:]//4)).astype("f4")
    value=y[:,:160].copy()
    t=np.sum((u*m)*v[:,:,None],axis=1)@transform.T
    value[:,C]+=t
    def backward(h):
        d=h[:,C]@transform
        a1=(v[:,:,None]*d[:,None])*m
        a2=((u*m)*d[:,None]).sum(2)[:,:,None]*b[:,None]
        return np.column_stack([h,a1.reshape(len(h),-1),a2.reshape(len(h),-1)])
    return value,backward


def objective(a,y,s,kind,norm):
    h=a*s
    sc,alpha,power=norm
    rule=kind if kind in ("Balanced","Front","Flat","Anchor") else "Balanced"
    if rule in ("Flat","Anchor"):
        return T.P.supervision(h,y,sc,rule)
    loss,da=T.P.supervision(h,y,sc,"Anchor")
    v,g=T.loss(h,y,power,rule)
    return loss+v,da+g


def draw(d,b,rng):
    if b%8:
        raise ValueError("paired lags")
    j=rng.integers(0,len(d),b//8)
    f=rng.integers(0,4,b//8)
    p=d[j,:,f].reshape(b,235)
    return p[:,:75],p[:,75:]


def init(d,mode,kind,seed,width=128):
    x,y=draw(d,4096,np.random.default_rng(seed+340))
    q=parameters(x,mode,kind)
    z,_,_=feature(x,mode,q)
    power=T.factors(T.scale(y),"Front"if kind=="Front"else "Balanced")
    norm=T.P.power(y),R.Q.parameters(x,y),power
    dim=160+(48*K if kind in ("Flow","Wrong","Space","Clock","Mix","Plain")else 0)
    net=N.Signal([z.shape[1],width,width,width,dim],np.random.default_rng(seed))
    return (net,mode,kind,q),norm


def run(model,x,update=None):
    net,mode,kind,q=model
    z,s,a=feature(x,mode,q)
    v,buf=net.predict(z)
    h,back=vector(v,a,kind)
    if update is None:
        return h[:,C]*s
    y,alpha,rate=update
    loss,d=objective(h,y,s,kind,alpha)
    g=back(d*s) if back is not None else d*s
    net.update(buf,g,rate)
    return loss


def orbit(model,x):
    r,c,t=N.action(model[1])
    p=[]
    for i,j,b in zip(r,c,t):
        v=x[:,i]
        p.append(b*run(model,v if b>0 else 1.-v)[:,j])
    return np.mean(p,axis=0)

def fit(d,dev,mode,arm,step,seed,limit=None,width=128):
    start=time.process_time()
    model,norm=init(d,mode,arm,seed,width)
    rng=np.random.default_rng(seed+783151)
    best=np.full(2,-np.inf)
    logs=[]
    states=[None,None]
    for i in range(1,65537):
        x,y=draw(d,96,rng)
        cost=run(model,x,(y,norm,T.schedule(i,step)))
        if i%256 and i!=step:
            continue
        pred=run(model,dev[0])
        v=F.scores(dev[1],pred)
        risk=v[0]+v[1]+.15*v[2]
        if not np.isfinite(cost+risk):
            raise ValueError(arm)
        weights=[w.copy()for w in model[0].params]
        cpu=time.process_time()-start
        for j,ok in enumerate((i<=step,limit is not None and cpu<=limit)):
            if ok and risk>best[j]:
                best[j],states[j]=risk,(i,weights)
        logs.append([i,*v,cpu])
        if i>=step and (limit is None or cpu>=limit):
            return model,logs,states
    raise TimeoutError("budget")


def dev(root,mode,n,steps,arms,seed=691005):
    d=Z.get(root,n,mode)
    val=A.data(root,"learn",mode,True)
    obs,y=A.data(root,"screen",mode,True)
    for k in arms:
        model,logs,states=fit(d,val,mode,k,steps,seed)
        i,model[0].params=states[0]
        p=orbit(model,obs)
        print(mode,n,steps,k,i,round(logs[-1][-1],3),*np.round(F.scores(y,p),4),flush=True)


if __name__=="__main__":
    dev(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
