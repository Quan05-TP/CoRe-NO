"""Cross-fitted reachability of signed innovations from the outer trace.

Every basis vector is learned from complete training groups. The loss
reweights modes using only the out-of-fit exterior association. No query
is passed to this fitting procedure. The learned metric is constant for
each observation geometry.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import age_transport as H
T,M,F,V,A,B,P,R,C=H.T,H.M,H.F,H.V,H.A,H.B,H.P,H.R,H.C
ARMS=("Balanced","Front","Flat","Outgoing","Incoming","Diagonal","ReverseWidth",
      "NoTrace","Shuffle","Learn","Simple","NoWidth")
PRIMARY="Learn"
SECONDS=96.
STEPS=8192
SEEDS=[1290091+iq*97247 for iq in range(8)]
K=4096


def design(x,mode):
    z,s=M.inputs(x,mode)
    # Small quadratic dictionary. Retain strong modes of the pilots
    # and the four time points on incoming rays plus a DC readout.
    a=(x.astype("f4")-.5)
    b=a@M.change(mode,"Flow")
    h=b[:,:8]
    return np.column_stack([a,(a*s),(h[:,:4,None]*b[:,None,:16]).reshape(len(x),-1),
                            (b**2),s])


def projections(x,y,mode):
    # Normalize only with the training sample. The interaction has
    # its own exterior contrast, exactly the same transform as Y.
    u=design(x,mode)
    p=T.group(u)[:,[1,3]]
    b=np.kron(np.eye(2),H.modes())
    v=H.decompose(y.astype(float))@b
    return p,b,v


def identify(p,v):
    # Ridge prediction trained on one half and assessed on the other.
    # Use both directions. A score may be negative if observed at
    # insufficient power or with a distribution shift.
    skill=[]
    for j in range(2):
        g=p[:,j].astype(float)
        t=v[:,160*j:160*(j+1)].copy()
        pred=np.zeros_like(t)
        for fold in (0,1):
            train=(np.arange(len(t))%2)==fold
            tr=g[train]
            q=np.maximum(np.sqrt(np.mean(tr**2,0)),1.e-7)
            z=tr/q
            # Cross-products use the same gain at both widths. An
            # intercept cannot help in an exchangeable signed problem.
            coef=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(z)*4.,z.T@t[train])
            pred[~train]=(g[~train]/q)@coef
        risk=np.mean((pred-t)**2,0)
        power=np.mean(t*t,0).clip(1.e-16)
        pred_power=np.mean(pred**2,0)
        alignment=np.mean(t*pred,0)/np.sqrt(power*pred_power.clip(1.e-16))
        skill.append(np.stack([1.-risk/power,alignment],1))
    return np.concatenate(skill)


def metric(x,y,mode,kind):
    p,b,v=projections(x,y,mode)
    power=np.mean(v*v,0).clip(1.e-15)
    sd=np.sqrt(power)
    width=np.arange(320)//160
    block=np.arange(320)%160//8
    t=block//5
    depth=block%5
    if kind=="Shuffle":
        p=np.roll(p,len(p)//3,axis=0)
    r=identify(p,v)
    # Smooth only over the transverse channel and face parity within
    # a given time, width, and depth.
    s=.65*r[:,1]+.35*np.sign(r[:,0])*np.sqrt(np.abs(r[:,0]))
    avg=s.reshape(-1,8).mean(1).repeat(8)
    evidence=.5*(avg+s)
    # Preserve a nonzero weight even under negative measured skill.
    weight=1./(1.+np.exp(-np.clip((evidence-.09)/.052,-25.,25.)))
    if kind in ("NoTrace","Simple"):
        weight[:]=.5
    if kind=="NoWidth":
        weight[width==1]=weight[width==0]
    corr=(v/sd).T@(v/sd)/len(v)
    directions=[]
    targets=[]
    for delta in (-1,1):
        out=np.eye(320)
        for k in range(0,320,8):
            rhs=np.arange(k,k+8)
            same=width==width[k]
            past=(t<t[k])|((t==t[k])&((depth-depth[k])*delta<0))
            lower=(width<width[k])&(t<=t[k])&(depth<=depth[k])
            if kind=="NoWidth":
                lower[:]=False
            left=(same&past)|lower
            src=np.flatnonzero(left)
            if len(src):
                matrix=corr[np.ix_(src,src)]+np.diag(.09+.37*(1.-weight[src]))
                h=np.linalg.solve(matrix,corr[np.ix_(src,rhs)])
                out[np.ix_(src,rhs)]=-h
        # Cost of a dynamic residual, reduced for unobserved directions.
        amp=(.04+.42*((t==3)&(depth>=3))+.08*(depth>=3))
        amp*=np.where(width==0,1.,.6)*(sd/np.median(sd)).clip(.05,10.)**1.55
        out=(b/sd)@out
        directions.append(out)
        targets.append(amp)
    # A residual is more valuable when a response component is both
    # connected to its ancestors and visible at the receivers.
    loss=np.zeros((320,320))
    for out,amp in zip(directions,targets):
        re=H.decompose(y.astype(float))@out
        v0=np.mean(re*re,axis=0)
        w=(.36+1.28*weight)*amp/(.3+v0)
        loss+=(out*w)@out.T
    if kind=="Simple":
        loss=(b*(amp/power))@b.T
    g=H.decompose(y.astype(float))
    energy=np.mean(np.sum((g@loss)*g,axis=1))
    return (loss*(1.05/energy)).astype("f4"),r


def initialize(d,mode,kind,seed):
    rng=np.random.default_rng(seed+679817)
    sample=T.generate(rng,8192,len(d))
    ids=rng.permutation(len(d))[:2048]
    if len(ids)!=2048:
        raise ValueError("distinct starts")
    sample[:,0]=ids.repeat(2)
    x,y=R.Q.read(d,mode,sample)
    z,s=M.inputs(x,mode)
    mu,sd=T.N.statistics(z)
    sd=sd.clip(.17)
    alpha=P.power(y),R.Q.parameters(x,y)
    scale=T.factors(T.scale(y),"Front"if kind=="Front"else "Balanced")
    mat,r=metric(x,y,mode,kind)
    if kind in ("Incoming","Outgoing","Diagonal","ReverseWidth"):
        mat=H.operator(y,kind)*(1.05/.88)
    net=T.N.Signal([len(mu),160,160,160,203],np.random.default_rng(seed))
    return (net,mode,kind,mu,sd,alpha),(alpha,scale,mat),r


def fit(v,dev,mode,arm,seed,steps,seconds=None):
    st=time.process_time()
    model,norm,r=initialize(v,mode,arm,seed)
    net,_,_,mu,sd,alpha=model
    rng=np.random.default_rng(seed+9173)
    states=[None,None]
    top=np.full(2,-np.inf)
    rows=[]
    for i in range(1,65537):
        x,y=V.draw(v,96,rng,"Broad",mode)
        z,s=M.inputs(x,mode)
        p,buf=net.predict((z-mu)/sd)
        value,g,f=H.risk(p,y,x,s,arm,norm)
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
            if allow and (k>top[j] or (j==0 and i==steps)):
                top[j]=k
                states[j]=(i,w)
        if i>=steps and (seconds is None or cpu>=seconds):
            return model,states,rows,r
    raise TimeoutError("steps")
