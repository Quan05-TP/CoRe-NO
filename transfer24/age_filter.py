"""Finite response of a frozen nonlinear propagation operator.

Learn an exterior-only linear filter which predicts the odd part of
one history in simulated interventions. Apply a nonlinear estimator on
both sides of this projection. The output difference is the integral
of its directional derivative along that segment. At inference every
array is computed from a single trace.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from . import age_operator as O
F,B,A,R = O.F,O.B,O.A,O.A.R
READ = ("Anchor","Balanced","Front","Flat")
FILTERS = ("Recover","Young","Old","Quiet","Wide","Band","Flip","Clock","Pca")


def difference(x,kind):
    z=x.reshape(-1,2,2,2,x.shape[-1])
    d=z-z.mean(3,keepdims=True)
    if kind=="Young":
        d[:,1]=0.
    elif kind=="Old":
        d[:,0]=0.
    elif kind=="Wide":
        d=d.mean(2,keepdims=True)+np.zeros_like(d)
    elif kind=="Band":
        d=d-d.mean(2,keepdims=True)
    elif kind=="Quiet":
        d=z-z.mean(2,keepdims=True)
    return d.reshape(x.shape)


def project(x,mode,kind,lam=.001,rank=None):
    x=x.astype(float)
    mu=x.mean(0)
    v=x-mu
    g=v.T@v/len(x)
    tar=difference(x,kind)
    pos=np.array(B.geometry(mode)[0])
    if kind=="Clock":
        j=np.arange(len(pos))
        for i,k in np.unique(pos[:,:2],axis=0):
            t=np.flatnonzero((pos[:,0]==i)&(pos[:,1]==k))
            s=t[np.argsort(pos[t,2])]
            j[s]=s[::-1]
        tar=tar[:,j]
    if kind=="Flip":
        # Break the spatial correspondence without changing spectrum.
        ix={tuple(p):i for i,p in enumerate(pos)}
        t=[ix.get((19-i,j,k),q)for q,(i,j,k)in enumerate(pos)]
        tar=tar[:,t]
    # Map from an input to its signed exterior deviation. Moments are
    # fitted before reading the evaluation set, including the mean.
    c=v.T@tar/len(x)
    if kind=="Pca":
        a,b=np.linalg.eigh(g)
        c=(b[:,-6:]*a[-6:])@b[:,-6:].T
        c*=np.mean(tar*tar)/max(np.trace(c)/len(g),1.e-20)
    sys=g+np.eye(len(g))*np.trace(g)/len(g)*lam
    r=np.linalg.cholesky(sys)
    h=np.linalg.solve(r,c)
    if rank:
        u,s,f=np.linalg.svd(h,full_matrices=False)
        h=(u[:,:rank]*s[:rank])@f[:rank]
    w=np.linalg.solve(r.T,h)
    return mu,w


def apply(v,law):
    return (v-law[0])@law[1]


def model(root,mode,seed,budget,k):
    f=R.outfile(root,mode,seed,k)
    ledger=root/"crossresponse"/"weights.json"
    if R.digest(ledger)!=A.WEIGHTS:
        raise ValueError("invalid ledger")
    digest,times={(m,j,arm):v for m,j,arm,*v in json.loads(ledger.read_bytes())}[mode,seed,k]
    if R.digest(f)!=digest:
        raise ValueError("digest")
    net,fee=R.load(f,mode,k,R.SEEDS[seed],budget)
    if fee!=times[R.STEP.index(budget)]:
        raise ValueError("cost")
    return net


def propagate(nets,x):
    w=np.empty((len(x),len(nets),16),float)
    for k in range(0,len(x),384):
        v=x[k:k+384].astype("f4")
        for i,net in enumerate(nets):
            w[k:k+384,i]=R.orbit(net,v).mean(1)
    return w


def replay(nets,law,x,p,strength=1.,central=False):
    a=strength*apply(x,law)
    minus=propagate(nets,x-a)
    if central:
        return .5*(propagate(nets,x+a)-minus)/strength
    return (p-minus)/strength


def evaluate(root,mode,seed,budget,arms,kinds):
    x,d,y=F.portion(root,"learn",mode,seed,budget)
    v,p,u=F.portion(root,"screen",mode,seed,budget)
    z=np.concatenate([x,v])
    r=[A.ARMS.index(k)for k in arms]
    b=np.concatenate([d[:,r],p[:,r]])
    nets=[model(root,mode,seed,budget,k)for k in arms]
    if not np.allclose(propagate(nets,z[:10]),b[:10],atol=2.e-6,rtol=1.e-4):
        raise ValueError("frozen model")
    def show(name,q,t):
        print(mode,seed,budget,name,*np.round(F.scores(u,t),4),
                      *np.round(F.scores(y,q),4),flush=True)
    center=np.concatenate([d.mean(1),p.mean(1)])
    show("Mean",center[:len(x)],center[len(x):])
    candidates=[]
    for kind in kinds:
        law=project(x,mode,kind)
        delta=replay(nets,law,z,b).swapaxes(1,2)
        candidates.append(delta)
        sig=delta.mean(2)
        effect=F.even_odd(sig)[1]
        prev=F.even_odd(center)[1]
        src=F.even_odd(np.concatenate([y,u]))[1]
        i=len(y)//2
        for lag in [0,1]:
            g=np.arange(len(effect))%4//2==lag
            for fold in ["learn","screen"]:
                a=g&(np.arange(len(effect))<i if fold=="learn" else np.arange(len(effect))>=i)
                est=effect[a]
                err=prev[a]-src[a]
                dot=(est*err).sum()
                norm=(est*est).sum()
                print("slope",mode,kind,fold,lag,*np.round([
                    dot/norm,100.*dot**2/norm/np.sum(src[a]**2),
                    np.sqrt(norm/np.sum(src[a]**2))],5),flush=True)
        for j in [0.,.08,.45]:
            a=np.concatenate([center[...,None],
                              -delta],2)
            law=F.fit(F.equations(a[:len(x)],y),.006,1.,.1,j)
            show(kind+str(j),a[:len(x)]@law,a[len(x):]@law)
    for i in [1,2,len(kinds)]:
        a=np.concatenate([center[...,None]]+[-v for v in candidates[:i]],2)
        for j in [.08,.4,1.]:
            law=F.fit(F.equations(a[:len(x)],y),.05,1.,.15,j)
            show("Combined"+str(i)+"-"+str(j),a[:len(x)]@law,a[len(x):]@law)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],READ,
                 sys.argv[5:] or FILTERS)
