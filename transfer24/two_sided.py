"""Single-history prediction trained on two-sided interventions.

The pair center and the odd component of the target have different
scales. Both are training labels. No such projection, pulse location,
lag or companion observation can be passed to predict(). Train the
pair-center output with identical paired data even for the controls.
"""
from pathlib import Path
import numpy as np
import time,sys
from . import intervene as D, paired as P
B,I,S,N,C = P.B,P.I,P.S,P.N,P.C
# Flip the sign label when reflecting the vertical coordinate through
# the center. The ordering of signs inside a pair is then immaterial.
SYMMETRIES = ((0,0),(0,1),(1,0),(1,1))
LAGS = (3,7)


def make(root,indices):
    a = np.empty((len(indices),4,D.FRAMES,20,20),dtype="f4")
    for j,i in enumerate(indices):
        a[j] = D.open_one(root,i)[0]
    return a


def read(v,mode,idx):
    # Each row of idx determines one pair, not a single exposure.
    if idx.shape!=(len(idx),6):
        raise ValueError("coordinate schedule")
    y = np.repeat(idx[:,[0,2,3,4,5]],2,axis=0)
    y[:,0] = 4*y[:,0]+2*np.repeat(idx[:,1],2)+np.tile([0,1],len(idx))
    z = v.reshape(-1,D.FRAMES,20,20)
    x,h,b = S.read(z,y,mode,True)
    if not np.array_equal(h,b.reshape(len(x),160)[:,C]):
        raise ValueError("inconsistent center")
    return x,b.reshape(len(x),160)


def schedule(rng,b,n):
    if b%2:
        raise ValueError("paired inputs")
    k = b//2
    return np.column_stack([rng.integers(0,n,k),rng.integers(0,2,k),
             rng.choice(D.CUTS,k),rng.integers(-1,2,k),rng.integers(0,2,k),rng.integers(0,2,k)])


def identity(v,mode):
    n = len(v)
    idx = np.array([(j,w,D.INJECT+l,0,0,0) for j in range(n) for l in LAGS for w in range(2)])
    return read(v,mode,idx)


def effect(u):
    # Half of the signed contrast per sign. This orthogonal projection
    # is self-adjoint and is used only for computing training losses.
    if len(u)%2:
        raise ValueError("pairs")
    a = u.reshape(len(u)//2,2,-1)
    return (a-a.mean(1,keepdims=True)).reshape(u.shape)


def relative(y,p):
    a = np.mean((p-y)**2)
    return float(a/np.maximum(np.mean(y*y),1.e-22))


def scores(y,p):
    return 100.*(1.-np.sqrt(relative(y,p))),100.*(1.-relative(effect(y),effect(p)))


def test_data(d,mode):
    x,y = identity(d,mode)
    return x,y[:,C]


def directions(k=16):
    t = np.cos((np.arange(4)[:,None]+.5)*np.arange(4)*np.pi/4.)*np.sqrt(.5)
    t[:,0] /= np.sqrt(2.)
    return np.kron(t,t)[:,:k].astype("f4")


def objective(p,y,x,scale,arm,alpha):
    # Even and odd labels share physical units. Use fixed powers set
    # on simulation training draws, independent of the sign at test.
    n = len(y)
    w = np.zeros_like(p)
    h = y[:,C]
    odd = effect(h)
    center = h-odd
    a = p[:,:16]*scale
    b = p[:,16:32]*scale
    def mse(v,t,sd):
        r = (v-t)/sd
        return float(np.mean(r**2)),r/(r.size*sd)
    def ordinary(v):
        residual = v-h
        norm = np.sqrt(np.mean(residual**2,1,keepdims=True)+np.float32(1.e-9))
        return float(np.mean(norm)/alpha[0]),residual/(residual.size*alpha[0]*norm)
    def pair(v):
        e,g = mse(effect(v),odd,alpha[1])
        return e,effect(g)
    if arm in ("Direct","Contrast","Motion","Isolate"):
        v = a
        t,g = ordinary(v)
        if arm!="Direct":
            value,o = pair(v)
            boost = {"Contrast":.20,"Motion":1.2,"Isolate":5.}[arm]
            t += .5*boost*value
            g += boost*o
        w[:,:16] = g*scale
        return t,w,v
    # Returned b is in response units, distinct from background.
    m = np.float32(alpha[1]/alpha[0])
    b *= m
    if arm in ("Split","SplitPair","Separate","Odd","Matched"):
        r = b
        ctx = lambda g:g
    elif arm in ("Spectral","Damped","Cross"):
        # Infer the odd part of the outer reading at each sensor. The
        # output is built from its low-rank projections times a predicted
        # inner response tensor, diagonal in a transverse mode basis.
        u = p[:,32:107]
        z = p[:,107:107+16*6].reshape(n,16,6)
        if arm=="Cross":
            u = u[:,::-1]
        f = u@alpha[3]
        if arm=="Damped":
            f = np.tanh(f)
        t0 = (z*f[:,None,:]).sum(2)/np.float32(np.sqrt(6.))
        rho = np.float32(0. if arm=="Damped" else .45)
        r = b*rho+(t0@directions().T)*(scale*m)
        def ctx(g):
            c = (g@directions())*(scale*m/np.float32(np.sqrt(6.)))
            w[:,107:203] = (c[...,None]*f[:,None,:]).reshape(n,96)
            df = (c[...,None]*z).sum(1)
            if arm=="Damped":
                df *= (1.-f*f)
            du = df@alpha[3].T
            w[:,32:107] = du if arm!="Cross" else du[:,::-1]
            return g*rho
    else:
        raise ValueError(arm)
    v = a+r
    v0,d0 = mse(a,center,alpha[0])
    v1,d1 = mse(r,odd,alpha[1])
    v2,d2 = ordinary(v)
    v3,d3 = pair(v)
    fixed = {"Split":(1.,1.,0.,0.),"SplitPair":(1.,1.,.25,.2),
             "Separate":(1.,1.,.25,0.),"Odd":(.15,1.5,.1,1.),
             "Matched":(1.,1.,0.,.5)}.get(arm,(1.,1.,.25,.2))
    t = sum(u*h1 for u,h1 in zip(fixed,(.5*v0,.5*v1,v2,.5*v3)))
    common = fixed[2]*d2+fixed[3]*d3
    w[:,:16] = (fixed[0]*d0+common)*scale
    db = ctx(fixed[1]*d1+common)
    w[:,16:32] = db*(m*scale)
    # Paired contrast is supervised only during training.
    if arm in ("Spectral","Damped","Cross","SplitPair"):
        e,g = mse(p[:,32:107]*scale,effect(x),alpha[2])
        t += .14*e
        w[:,32:107] += .28*g*scale
    return t,w,v


def decode(p,scale,arm,alpha):
    a = p[:,:16]*scale
    if arm in ("Direct","Contrast","Motion","Isolate"):
        return a
    m = np.float32(alpha[1]/alpha[0])
    b = p[:,16:32]*scale*m
    if arm in ("Spectral","Damped","Cross"):
        u = p[:,32:107]
        f = (u if arm!="Cross" else u[:,::-1])@alpha[3]
        if arm=="Damped":
            f = np.tanh(f)
        t = p[:,107:203].reshape(len(p),16,6)
        q = (t*f[:,None,:]).sum(2)@directions().T
        b = b*np.float32(0. if arm=="Damped" else .45)+q*(scale*m/np.float32(np.sqrt(6.)))
    return a+b


ARMS = ("Direct","Contrast","Motion","Isolate","Split","SplitPair","Separate","Odd",
        "Matched","Spectral","Damped","Cross")


def parameters(x,y):
    odd = effect(x)
    basis = np.linalg.eigh(odd.T@odd)[1][:,-6:]
    axis = np.argmax(np.abs(basis),axis=0)
    basis *= np.sign(basis[axis,np.arange(6)])
    # Training priors for loss weights only. Amplification of the outer
    # modes is fixed before observing any development score.
    amp = lambda a:np.float32(max(1.e-6,np.mean(a*a)**.5))
    return amp(y[:,C]),amp(effect(y[:,C])),amp(odd),basis.astype("f4")*5.


def predict(model,x):
    net,mode,arm,mu,sd,alpha = model
    z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
    p = net.predict((z-mu)/sd)[0]
    return decode(p,s,arm,alpha)


def estimate(v,dev,mode,arm,seed,steps=3072,width=160,depth=3,b=96,rate=.0021):
    start = time.process_time()
    rng = np.random.default_rng(seed+881331)
    x,y = read(v,mode,schedule(rng,4096,len(v)))
    z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
    mu,sd = N.statistics(z)
    sd = sd.clip(.17)
    alpha = parameters(x,y)
    net = N.Signal([len(mu)]+[width]*depth+[203],np.random.default_rng(seed))
    model = net,mode,arm,mu,sd,alpha
    logs = []
    top = -np.inf
    for i in range(1,steps+1):
        x,y = read(v,mode,schedule(rng,b,len(v)))
        z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
        p,buf = net.predict((z-mu)/sd)
        value,g,h = objective(p,y,x,s,arm,alpha)
        lr = rate*(.09+.91*.5*(1.+np.cos(np.pi*i/steps)))
        net.update(buf,g,lr)
        if not i%256 or i==steps:
            q = predict(model,dev[0])
            skill,impact = scores(dev[1],q)
            if not np.isfinite(skill+impact+value):
                raise ArithmeticError(arm)
            # A response with a useless ordinary reconstruction does
            # not solve the problem. Balance a point of skill against
            # a point of contrast skill on the same dev trajectories.
            score = skill+impact
            if score>top:
                top,chosen,weights = score,i,[k.copy() for k in net.params]
            logs.append([i,skill,impact,time.process_time()-start])
    net.params = weights
    return model,chosen,logs


def screen(root,mode,count,arms,steps):
    # Development only, use disjoint ranges of complete simulated blocks.
    if count%8 or count>1280:
        raise ValueError("size")
    v = make(root,range(count))
    dev = test_data(make(root,range(count,count+32)),mode)
    x,y = test_data(make(root,range(count+32,count+64)),mode)
    for arm in arms:
        model,k,logs = estimate(v,dev,mode,arm,3849152,steps)
        yhat = predict(model,x)
        s,a = scores(y,yhat)
        rows = [scores(y.reshape(-1,2,4,16)[:,j].reshape(-1,16),
                       yhat.reshape(-1,2,4,16)[:,j].reshape(-1,16))[1]for j in (0,1)]
        print(mode,count,arm,k,round(logs[-1][-1],2),*np.round([s,a,*rows],4),flush=True)


if __name__=="__main__":
    screen(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[5:] or ARMS,int(sys.argv[4]))
