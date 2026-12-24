"""Conditional error transport.

The empirical covariance is fitted to *training perturbations*. A
ridge regression predicts each fine-scale response error from its
earlier or shallower responses in the same signed channel. Penalize
unexplained innovations. An additional reverse map, an independently
whitened diagonal and a permuted scale map give negative controls.
At inference only one sparse history enters the trained predictor.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import age_broad as V
F,R,M,A,B=V.F,V.R,V.M,V.A,V.B
P,T,C=R.T.P,R.T,R.T.C
CORE=C
ARMS=("Balanced","Anchor","Flat","Front","Incoming","Outgoing","ReverseWidth",
      "Diagonal","Transform","Sample","Free","Joint")


def index():
    p=np.arange(160).reshape(4,4,10)
    # Travel proceeds from past to future, and from an outer face
    # into the hidden strip. Retain *both* faces in the same block.
    z=np.arange(10)
    return np.stack([p[j][:,[a,9-a]].ravel() for j in range(4)for a in range(5)])


def modes():
    # Orthogonal basis on the four parallel rays, even and odd
    # components across the faces, preserve all temporal components.
    matrix=np.eye(160)[:,index()].reshape(160,20,8)
    return (matrix@np.kron(M.cosine(4),M.cosine(2))).reshape(160,160)


def decompose(v):
    return T.group(v)[:,[1,3]].reshape(-1,320)


def adjoint(v):
    g=np.zeros((len(v),4,160),dtype=v.dtype)
    g[:,[1,3]]=v.reshape(-1,2,160)
    return T.transpose(g)


def operator(y,kind,reg=.15):
    b=np.kron(np.eye(2),modes())
    g=decompose(y.astype(float))
    v=g@b
    sd=np.sqrt(np.mean(v*v,axis=0)).clip(1.e-7)
    q=v/sd
    corr=q.T@q/len(q)
    out=np.eye(320)
    j=np.arange(320)
    a=j//160
    t=j//40%4
    h=j//8%5
    if kind=="Transform":
        # Destroy cross-block orientation but keep the marginal variances.
        rng=np.random.default_rng(401078)
        perm=(np.arange(320).reshape(40,8)[:,rng.permutation(8)]).ravel()
        corr=corr[np.ix_(perm,perm)]
    for right in range(0,320,8):
        dst=j[right:right+8]
        target=a[right]
        cross=a<target if kind!="ReverseWidth" else a>target
        direct=(t<t[right])|((t==t[right])&(h<h[right]))
        if kind=="Outgoing":
            direct=(t<t[right])|((t==t[right])&(h>h[right]))
        left=((a==target)&direct)|(cross&((t<=t[right])&(h<=h[right])))
        if kind=="Free":
            left=(t<t[right])&(a==target)&(h==h[right])
        if kind=="Joint":
            left=(a<target)|((a==target)&direct)
        if kind=="Diagonal":
            left[:]=False
        ix=np.flatnonzero(left)
        if len(ix):
            gram=corr[np.ix_(ix,ix)]
            coeff=np.linalg.solve(gram+reg*np.eye(len(ix)),corr[np.ix_(ix,dst)])
            out[np.ix_(ix,dst)]=-coeff
    v0=b@((1./sd)[:,None]*out)
    # Keep a floor for fine modes and balance both components after
    # accounting for the smaller interaction and high spatial frequencies.
    omega=(.06+.34*((t==3)&(h>=3))+.09*(h>=3))*(sd/np.median(sd)).clip(.05,10.)**1.5
    omega*=np.where(a==0,1.,.56)
    mat=(v0*omega)@v0.T
    power=np.mean(np.sum((g@mat)*g,axis=1))
    return (mat*(.88/power)).astype("f4")


def loss(a,y,m):
    h=decompose(a-y)
    df=(h@m)/len(h)
    return .5*np.sum(df*h),adjoint(df)


def risk(a,y,x,s,arm,norm):
    alpha,scale,mat=norm
    if arm in ("Balanced","Flat","Anchor","Front"):
        return T.objective(a,y,x,s,arm,alpha,scale)
    value,g,f=T.objective(a,y,x,s,"Anchor",alpha,scale)
    vec=a[:,:160]*s
    e,d=T.loss(vec,y,scale,"Balanced")
    l,r=loss(vec,y,mat)
    # Same nominal supervision power. Keep a shared primary term.
    frac=.38 if arm!="Sample"else .85
    g[:,:160]+=((1.-frac)*d+frac*r)*s
    return value+(1.-frac)*e+frac*l,g,f

def init(v,mode,arm,seed):
    rng=np.random.default_rng(seed+3387)
    x,y=V.draw(v,4096,rng,"Broad",mode)
    z,s=M.inputs(x,mode)
    mu,sd=T.N.statistics(z)
    sd=sd.clip(.17)
    alpha=P.power(y),R.Q.parameters(x,y)
    scale=T.factors(T.scale(y),"Front"if arm=="Front"else "Balanced")
    mat=operator(y,arm if arm not in ("Anchor","Balanced","Flat","Front")else "Incoming")
    net=T.N.Signal([len(mu),160,160,160,203],np.random.default_rng(seed))
    return (net,mode,arm,mu,sd,alpha),(alpha,scale,mat)


def fit(v,dev,mode,arm,seed,steps,seconds=None):
    st=time.process_time()
    model,norm=init(v,mode,arm,seed)
    net,_,_,mu,sd,alpha=model
    rng=np.random.default_rng(seed+9173)
    states=[None,None]
    top=np.full(2,-np.inf)
    rows=[]
    for i in range(1,65537):
        x,y=V.draw(v,96,rng,"Broad",mode)
        z,s=M.inputs(x,mode)
        p,buf=net.predict((z-mu)/sd)
        value,g,f=risk(p,y,x,s,arm,norm)
        net.update(buf,g,T.schedule(i,steps))
        if i%256 and i!=steps:
            continue
        h=P.predict(model,dev[0])
        a=F.scores(dev[1],h)
        k=a[0]+a[1]+.2*a[2]
        if not np.isfinite(k+value):
            raise ArithmeticError("nonfinite")
        w=[x.copy()for x in net.params]
        cpu=time.process_time()-st
        rows.append([i,*a,cpu])
        for j,allow in enumerate((i<=steps,seconds is not None and cpu<=seconds)):
            if allow and k>top[j]:
                top[j]=k
                states[j]=(i,w)
        if i>=steps and (seconds is None or cpu>=seconds):
            return model,states,rows
    raise TimeoutError("steps")


def screen(root,mode,n,steps,arms):
    v=np.load(root/V.U.LABEL/f"base{n}.npy",allow_pickle=False,mmap_mode="r")
    x,y=A.data(root,"screen",mode,True)
    val=A.data(root,"learn",mode,True)
    for arm in arms:
        model,w,logs=fit(v,val,mode,arm,89309,steps)
        i,model[0].params=w[0]
        p=R.orbit(model,x).mean(1)
        print(mode,n,steps,arm,i,round(logs[-1][-1],2),*np.round(F.scores(y,p),4),flush=True)


if __name__=="__main__":
    screen(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:]or ARMS)
