"""Train on the full two-by-two intervention group.

A single output h for each history participates in the ordinary score,
the common signed intervention loss and the *difference of responses*
when the excitation length scale changes. The latter is independent of
an offset shared by both widths. No companion is used at prediction.
"""
from pathlib import Path
import numpy as np
import time,sys
from . import paired_field as P
Q,I,N,B,D,C = P.Q,P.I,P.N,P.B,P.D,P.C
ARMS = ("Widths","Balanced","Reach","Untied","Front","Flip",
        "NoPhases","NoBands","Sham")
SIGNS = np.array([[1.,1.,1.,1.],[-1.,1.,-1.,1.],
                  [1.,1.,-1.,-1.],[-1.,1.,1.,-1.]],"f4")*.5


def group(p):
    if len(p)%4:
        raise ValueError("quartets")
    return SIGNS@p.reshape(-1,4,p.shape[-1])


def transpose(z):
    return (SIGNS.T@z).reshape(-1,z.shape[-1])


def centers(y):
    return y.reshape(len(y),4,4,10)[:,:,:,3:7].reshape(len(y),4,16)


def half(y):
    # Temporal quadratures and secular response. The first statistic
    # is always the ordinary action at the deepest time.
    z = centers(y)
    a,b,c,d = z.transpose(1,0,2)
    return np.stack([d,.5*(a-c),.5*(d-b),.25*(a+b+c+d)],1)


def pull(w):
    a,b,c,d = w.transpose(1,0,2)
    u = np.stack([.5*b,-.5*c,-.5*b,a+.5*c],1)+.25*d[:,None]
    g = np.zeros((len(w),4,4,10),dtype=w.dtype)
    g[:,:,:,3:7] = u.reshape(len(w),4,4,4)
    return g.reshape(len(w),160)


def groups(y):
    z = group(y)
    p = P.modal(half(z.reshape(-1,160))).reshape(len(z),4,4,4,16)
    return p


def generate(rng,b,n):
    # Preserve geometry and history across signs and widths. The
    # starting state and measurement schedule are sampled independently.
    if b%4:
        raise ValueError("batch")
    q = Q.schedule(rng,b//2,n).repeat(2,0)
    q[:,1] = np.tile([0,1],b//4)
    return q


def scale(y):
    d = groups(y)
    # [symmetry,temporal,spatial] RMS contribution in physical units.
    return np.sqrt(np.mean(d*d,axis=(0,4))).clip(1.e-7).astype("f4")


def factors(power,arm):
    u = np.zeros_like(power)
    d = dict(Widths=1.,Balanced=.65,Reach=.42,Untied=.42,Front=.42,
             Flip=.42,NoPhases=.42,NoBands=.42,Sham=.42)
    u[[1,3],0] = 1.
    if arm not in ("Widths","NoPhases"):
        u[[1,3],1:3] = .25
        u[[1,3],3] = .12
    # Each symmetry component gets a fraction of the total budget.
    # Equalizing by expected power is substantially different from
    # minimizing unnormalized risk on all opposite-sign pairs.
    if arm not in ("NoBands","Widths"):
        z = power[:,:,:1]/power
        u *= z.clip(.2,5.)**.72
    if arm=="Front":
        u[:,1:3] *= 3.
    for j in (1,3):
        u[j] *= (d[arm] if j==3 else 1.)/max(float((u[j]*power[j]**2).sum()),1.e-14)
    # Four draws per group, compensated in the empirical normalization.
    u *= (1.05 if arm=="Balanced" else .65)/(1.+d[arm])
    return u


def loss(a,y,u,arm):
    if arm in ("Flip","Sham"):
        f = group(y)
        f[:,3] *= -1. if arm=="Flip" else 0.
        y = transpose(f)
    if arm=="Untied":
        # Offset broad/narrow in each *prediction* group and in its
        # training labels by one unrelated initial condition.
        def perm(v,k):
            z = v.reshape(-1,4,160).copy()
            z[:,2:] = np.roll(z[:,2:],k,axis=0)
            return z.reshape(-1,160)
        a,y = perm(a,1),perm(y,1)
    e = groups(a-y)
    df = e*u[None,:,:,:,None]/(len(e)*16)
    value = .5*np.sum(df*e)
    t = pull(df.sum(3).reshape(-1,4,16))
    g = transpose(t.reshape(-1,4,160))
    if arm=="Untied":
        g = perm(g,-1)
    return value,g


def objective(p,y,x,s,arm,alpha,u):
    if arm not in ARMS:
        return P.objective(p,y,x,s,arm,alpha)
    t,v,h = P.objective(p,y,x,s,"Anchor",alpha)
    a = p[:,:160]*s
    b,g = loss(a,y,u,arm)
    v[:,:160] += g*s
    return t+b,v,h

def schedule(i,steps):
    k = min(i/steps,1.)
    return .0021*(.09+.91*.5*(1.+np.cos(np.pi*k)))


def fit(v,dev,mode,arm,seed,fixed=4096,clock=0.,width=160,b=96):
    start = time.process_time()
    rng = np.random.default_rng(seed+881331)
    net,mu,sd,alpha = P.initialize(v,mode,seed,rng,width)
    x,y = Q.read(v,mode,generate(rng,4096,len(v)))
    u = factors(scale(y),arm) if arm in ARMS and arm!="Single" else None
    model = net,mode,arm,mu,sd,alpha
    top = [-np.inf,-np.inf]
    w = [None,None]
    logs = []
    for i in range(1,32769):
        x,y = Q.read(v,mode,generate(rng,b,len(v)))
        z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
        p,buf = net.predict((z-mu)/sd)
        value,g,h = objective(p,y,x,s,arm,alpha,u)
        net.update(buf,g,schedule(i,fixed))
        if i%256 and i!=fixed:
            continue
        q = P.predict(model,dev[0])
        skill,impact = Q.scores(dev[1],q)
        score = skill+impact
        if not np.isfinite(score+value):
            raise ArithmeticError(arm)
        a = [k.copy()for k in net.params]
        cpu = time.process_time()-start
        for j,test in enumerate((i<=fixed,cpu<=clock)):
            if test and score>top[j]:
                top[j],w[j] = score,(i,a)
        logs.append([i,skill,impact,cpu])
        if cpu>max(3.*clock,180.):
            raise TimeoutError((arm,i,cpu))
        if i>=fixed and cpu>=clock:
            if clock and w[1] is None:
                raise RuntimeError("empty timed")
            return model,w,logs
    raise TimeoutError("step limit")


def compare(root,mode,n,steps,arms):
    if n%8 or n>1536:
        raise ValueError(n)
    v = Q.make(root,range(n))
    if n<1536:
        count = min((1536-n)//2,96)
        dev = Q.test_data(Q.make(root,range(n,n+count)),mode)
        x,y = Q.test_data(Q.make(root,range(n+count,n+count*2)),mode)
    else:
        dev = Q.test_data(Q.make(root,range(*D.SPLITS["dev"])),mode)
        x,y = Q.test_data(Q.make(root,range(*D.SPLITS["check"])),mode)
    for arm in arms:
        model,w,logs = fit(v,dev,mode,arm,3849152,steps)
        i,model[0].params = w[0]
        z = P.predict(model,x)
        scores = Q.scores(y,z)
        def split(a,axis,j):
            return a.reshape(-1,2,2,2,16).take(j,axis).reshape(-1,16)
        cols = [Q.scores(split(y,axis,j),split(z,axis,j))[1]for axis in (1,2)for j in (0,1)]
        print(mode,n,arm,i,round(logs[-1][-1],2),*np.round([*scores,*cols],4),flush=True)


if __name__=="__main__":
    compare(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:] or ARMS)
