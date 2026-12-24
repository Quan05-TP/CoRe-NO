"""A conditional propagation model on nested observations.

Learn the missing increment at each extension of the measured history.
At forecasting time evaluate the maps at the actual extension, removing
its fitted conditional mean. The innovation responds linearly at fixed
context, with a learned, context-dependent map. Use sign-matched and
scale-matched differences for fitting only.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import age_filter as F
R,A,B=F.R,F.A,F.B
Q,N=R.T.Q,R.T.N
T=R.T
C=Q.C
EPS=1.e-6


def groups(mode,order="Back"):
    i,j,t=np.asarray(B.geometry(mode)[0]).T
    # Contiguous in observation time, with a separate oldest packet.
    if order=="Near":
        g=np.select([t==0,(j==3)|(j==16)], [0,2],1)
    elif order=="Scramble":
        g=np.arange(len(t))%3
    else:
        g=np.where(t>=-1,0,np.where(t==t.min(),2 if t.min()==-12 else 1,1))
        if t.min()==-4:
            g=np.where(t>=-1,0,np.where(t>=-2,1,2))
        if order=="Forward":
            g=2-g
        if order=="Skip":
            g=(g>0).astype(int)
        if order=="Plain":
            g[:]=0
    return [np.flatnonzero(g==k)for k in np.unique(g)]


def inputs(x,parts):
    z=x.astype("f4")-.5
    a=z[:,parts[0]]
    s=np.sqrt(np.mean(a*a,1,keepdims=True)+np.float32(.0009))
    v=z/s
    out=[]
    for j,g in enumerate(parts):
        ix=np.concatenate(parts[:j+1])
        h=v[:,ix]
        e=np.mean(h,1,keepdims=True)
        r=np.sqrt(np.mean((h-e)**2,1,keepdims=True)+.01)
        out.append(np.ascontiguousarray(np.column_stack([h,(h-e)/r,e,np.log(r),np.log(s)]),dtype="f4"))
    return out,s,v


def synthetic(n,parts,seed,basis=20,width=128):
    rng=np.random.default_rng(seed)
    models=[]
    for j,g in enumerate(parts):
        # Each head sees only previous packets. It emits their unconditional
        # action, then the conditional exterior mean and a low rank update.
        h=n[0]if j==0 else n[j-1]
        out=16 if not j else len(g)*(1+basis)+basis*16
        models.append(N.Signal([h,width,width,width,out],rng))
    return models


def forward(nets,parts,x,quiet=False,drop_mean=False):
    z,s,v=inputs(x,parts)
    base,b=nets[0].predict(z[0])
    stages=[base]
    cache=[b]
    for j,g in enumerate(parts[1:],1):
        p,b=nets[j].predict(z[j-1])
        d=len(g)
        k=(p.shape[1]-d)//(16+d)
        a=p[:,:d]
        u=p[:,d:d+k*d].reshape(len(p),k,d)
        w=p[:,d+k*d:].reshape(len(p),k,16)
        e=v[:,g]-a
        t=v[:,g] if drop_mean else e
        if quiet:
            t=np.zeros_like(t)
        gain=np.sum(u*t[:,None],axis=2)
        y=np.sum(w*gain[:,:,None],axis=1)
        stages.append(stages[-1]+y)
        cache.append((b,e,t,u,w,gain))
    return np.stack(stages,1)*s[:,:,None],s,cache


def reverse(nets,cache,s,g,rate,mu=.12,drop_mean=False,stop=True):
    grad=g*s[:,:,None]
    size=len(nets)
    loss=0.
    ret=[]
    for k in reversed(range(1,size)):
        b,e,t,u,w,gain=cache[k]
        a=grad[:,k] if stop else grad[:,k:].sum(1)
        dw=gain[:,:,None]*a[:,None]
        dt=np.sum(w*a[:,None],axis=2,keepdims=True)
        du=t[:,None]*dt
        da=-mu*e/e.size
        loss+=.5*mu*np.mean(e**2)
        if not drop_mean:
            da-=np.sum(dt*u,1)
        h=np.column_stack([da,du.reshape(len(du),-1),dw.reshape(len(dw),-1)])
        if rate is None:
            ret.insert(0,h)
        else:
            nets[k].update(b,h,rate)
    gm=grad[:,0] if stop else grad.sum(1)
    if rate is None:
        return [gm,*ret],loss
    nets[0].update(cache[0],gm,rate)
    return loss


def objective(y,p,scale,impact=.72):
    # Final action, half contrasts at each width, then width interaction.
    n,steps=p.shape[:2]
    a,b,c=scale
    e=p-y[:,None]
    rms=np.sqrt(np.mean(e*e,2,keepdims=True)+1.e-8)
    den=n*16*a
    grad=e/(rms*den)
    loss=np.sum(rms)/(a*n)
    w=e.reshape(-1,2,2,steps,16)
    q=.5*(w[:,:,1]-w[:,:,0])
    h=.5*(q[:,0]-q[:,1])
    L=impact
    loss+=.5*L*np.sum(q*q)/(n*8*b*b)+.5*.18*L*np.sum(h*h)/(n*4*c*c)
    v=q*(L/(n*8*b*b))
    j=h*(.09*L/(n*4*c*c))
    v[:,0]+=j
    v[:,1]-=j
    z=grad.reshape(w.shape)
    z[:,:,1]+=.5*v
    z[:,:,0]-=.5*v
    return loss,grad


def scale(y):
    _,d=F.F.even_odd(y)
    norm=lambda a:np.float32(np.sqrt(np.mean(a**2)))
    return norm(y),norm(d),norm(.5*(d[::2]-d[1::2]))


def orbit(nets,parts,x,mode,drop=False):
    r,c,t=N.action(mode)
    out=[]
    for i,j,l in zip(r,c,t):
        q=x[:,i]
        v=forward(nets,parts,q if l>0 else 1.-q,drop_mean=drop)[0]
        out.append(l*v[:,:,j])
    return np.mean(out,axis=0)

def prepare(v,mode,n,gen):
    rng=np.random.default_rng(gen)
    tr=T.generate(rng,n,len(v))
    x,y=Q.read(v,mode,tr)
    return x,y[:,C]


def paths(x,y,parts,seed,kind,width=96,k=12):
    n=[h.shape[1]for h in inputs(x[:2],parts)[0]]
    nets=synthetic(n,parts,seed,k,width)
    return nets,scale(y)


def score(x,y,nets,parts,mode,kind,flip=False):
    drop=kind=="Raw"
    def pred(x):
        if flip:
            return orbit(nets,parts,x,mode,drop)
        return forward(nets,parts,x,drop_mean=drop)[0]
    p=np.concatenate([pred(x[k:k+256])for k in range(0,len(x),256)])
    return np.array([F.F.scores(y,v) for v in p.transpose(1,0,2)])


def advance(nets,parts,x,y,norm,kind,rate):
    drop=kind=="Raw"
    out,s,cache=forward(nets,parts,x,drop_mean=drop)
    a,g=objective(y,out,norm,0. if kind=="Ordinary"else .72)
    b=reverse(nets,cache,s,g,rate,mu=0. if kind in ("Raw","Latent")else .12,
              drop_mean=drop,stop=kind!="Joint")
    return a+b


def fit(v,dev,mode,kind,steps,seed,limit=None,width=96,rank=12,fast=0):
    start=time.process_time()
    sched=np.random.default_rng(seed+738791)
    parts=groups(mode,kind)
    x,y=prepare(v,mode,4096,seed+169)
    nets,norm=paths(x,y,parts,seed,kind,width,rank)
    best=np.full(2,-np.inf)
    states=[None,None]
    rows=[]
    if fast:
        prep=prepare(v,mode,fast,seed+5477)
    for i in range(1,65537):
        if fast:
            ix=(4*sched.integers(0,fast//4,24)[:,None]+np.arange(4)).ravel()
            x,y=[val[ix]for val in prep]
        else:
            x,z=Q.read(v,mode,T.generate(sched,96,len(v)))
            y=z[:,C]
        obj=advance(nets,parts,x,y,norm,kind,T.schedule(i,steps))
        if i%256 and i!=steps:
            continue
        devstats=score(*dev,nets,parts,mode,kind)
        k=devstats[-1,:2].sum()
        if not np.isfinite(k+obj):
            raise ArithmeticError(kind)
        state=[[w.copy()for w in net.params]for net in nets]
        used=time.process_time()-start
        for j,allowed in enumerate((i<=steps,limit is not None and used<=limit)):
            if allowed and k>best[j]:
                best[j],states[j]=k,(i,state)
        rows.append([i,*devstats[-1],used])
        if i>=steps and (limit is None or used>=limit):
            return nets,parts,states,rows
    raise TimeoutError("budget")


def restore(nets,a):
    for net,p in zip(nets,a):
        net.params=p


def screen(root,mode,steps,arms):
    v=R.cache(root,"fit")
    dev=Q.test_data(R.cache(root,"dev"),mode)
    x,y=A.data(root,"screen",mode,True)
    for arm in arms:
        nets,parts,states,rows=fit(v,dev,mode,arm,steps,738237)
        i,weights=states[0]
        restore(nets,weights)
        st=score(x,y,nets,parts,mode,arm,True)
        print(mode,arm,i,round(rows[-1][-1],3),np.round(st,3).tolist(),flush=True)


if __name__=="__main__":
    screen(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4:])
