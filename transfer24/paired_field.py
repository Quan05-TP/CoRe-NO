"""Learn a response with paired training histories and a single test history.

Decompose the visible training pair into a low-frequency common evolution
and a change. The joint loss trains the local Jacobian, before summing
over physical scales. At deployment the evaluation is always f(x).
"""
from pathlib import Path
import numpy as np
import time,sys
from . import two_sided as Q
N,I,B,C,D = Q.N,Q.I,Q.B,Q.C,Q.D
ARMS = ("Direct","Contrast","Motion","Anchor","Coarse","Equal","Transfer",
        "Reverse","Flat","Silent","Asymmetric","Spatial","History","Bypass")


def modal(y):
    # Partition across the two spatial coordinates. Preserve the complete
    # norm, including high-frequency variation in both directions.
    x = y.reshape(*y.shape[:-1],4,4)
    m = x.mean((-2,-1),keepdims=True)
    s = x.mean(-1,keepdims=True)-m
    d = x.mean(-2,keepdims=True)-m
    return np.stack([np.broadcast_to(j,x.shape).reshape(y.shape) for j in
                     (m,s,d,x-m-s-d)],-2)


def curve(z):
    t = z.reshape(len(z),4,4,10)
    y = t[...,3:7].reshape(len(z),4,16)
    return np.stack([y[:,3],y[:,2]-y[:,0],y[:,3]-y[:,1],y.mean(1)],1)


def power(y):
    r = lambda a: np.sqrt(np.mean(a**2,0)).astype("f4")
    d = Q.effect(y)
    m = lambda a:r(modal(curve(a))).mean(-1)
    return float(r(y[:,C]).mean()),m(y),m(d)


def normalize(power):
    scale = power[:,0:1]
    return (scale/np.maximum(power,.14*scale)).clip(.3,5.)


def local(a,y,coeff):
    # Per spatial-group gradient of the error on the paired intervention.
    # Linear maps are self-adjoint. A projector is never estimated on test.
    n = len(a)
    e = Q.effect(a-y)
    q = modal(curve(e))
    u = q*coeff[None,:,:,None]/(n*16)
    loss = (q*u).sum()*.5
    g = u.sum(2)
    h = np.broadcast_to(g[:,3:4]*.25,(n,4,16)).copy()
    h[:,3] += g[:,0]+g[:,2]
    h[:,1] -= g[:,2]
    h[:,2] += g[:,1]
    h[:,0] -= g[:,1]
    out = np.zeros_like(y)
    out.reshape(n,4,4,10)[:,:,:,3:7] = h.reshape(n,4,4,4)
    return loss,Q.effect(out)


def supervision(a,y,sc,arm):
    # Learn the action itself and finite differences of the same action,
    # rather than regressing a second auxiliary response without a link.
    r0,p0,p1 = sc
    g = np.zeros_like(a)
    def robust(z,ratio):
        err = z-y
        sigma = np.sqrt((err*err).mean(1,keepdims=True)+1.e-8)
        df = err*(ratio/(err.size*r0))/sigma
        return sigma.mean()*ratio/r0,df
    res = a[:,C]-y[:,C]
    norm = np.sqrt((res**2).mean(1,keepdims=True)+1.e-9)
    val = norm.mean()/r0
    g[:,C] = res/(norm*res.size*r0)
    if arm=="Bypass":
        return val,g
    cost,grad = robust(a,.32)
    val += cost
    g += grad
    if arm=="Anchor":
        return val,g
    if arm=="Silent":
        # Penalize sensitivity to an observation pair even if the true
        # internal response is not zero.
        y = y-Q.effect(y)
    if arm=="Reverse":
        y = y-2.*Q.effect(y)
    coeff = np.zeros((4,4),"f4")
    c = 1./np.maximum(np.sum(p1**2,axis=1,keepdims=True),1.e-10)
    coeff[0] = 1.
    if arm in ("Coarse","Equal","Spatial"):
        coeff[0] = dict(Coarse=(1.,0.,0.,0.),Equal=(1.,1.,1.,1.),
                        Spatial=(1.,1.8,1.8,3.))[arm]
    else:
        coeff[1:3] = .16
        coeff[3] = .11
        if arm!="Flat":
            coeff *= normalize(p1)**.85
    # Keep the same expected gradient budget if the simulated
    # intervention has less power on the distant scales.
    coeff *= c
    amp = np.ones((4,4),"f4")
    if arm=="Asymmetric":
        amp[:,2] = .5
        amp[:,1] = 1.5
    if arm=="History":
        coeff[0] = 0.
    coeff *= amp
    coeff *= .58/max(float(np.sum(coeff*p1**2)),1.e-7)
    v,u = local(a,y,coeff)
    return val+v,g+u


def objective(p,y,x,s,arm,alpha):
    sc,par = alpha
    if arm in Q.ARMS:
        return Q.objective(p,y,x,s,arm,par)
    a = p[:,:160]*s
    v,g = supervision(a,y,sc,arm)
    out = np.zeros_like(p)
    out[:,:160] = g*s
    return v,out,a[:,C]


def decode(p,s,arm,alpha):
    if arm in Q.ARMS:
        return Q.decode(p,s,arm,alpha[1])
    return p[:,C]*s


def predict(model,x):
    net,mode,arm,mu,sd,alpha = model
    z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
    return decode(net.predict((z-mu)/sd)[0],s,arm,alpha)


def initialize(v,mode,seed,rng,width=160):
    x,y = Q.read(v,mode,Q.schedule(rng,4096,len(v)))
    z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
    mu,sd = N.statistics(z)
    sd = sd.clip(.17)
    alpha = power(y),Q.parameters(x,y)
    net = N.Signal([len(mu)]+[width]*3+[203],np.random.default_rng(seed))
    return net,mu,sd,alpha

def schedule(i,steps):
    k = min(i/steps,1.)
    return .0021*(.09+.91*.5*(1.+np.cos(np.pi*k)))


def fit(v,dev,mode,arm,seed,fixed=4096,clock=0.,width=160,b=96):
    start = time.process_time()
    rng = np.random.default_rng(seed+881331)
    net,mu,sd,alpha = initialize(v,mode,seed,rng,width)
    model = net,mode,arm,mu,sd,alpha
    top = [-np.inf,-np.inf]
    w = [None,None]
    logs = []
    for i in range(1,32769):
        x,y = Q.read(v,mode,Q.schedule(rng,b,len(v)))
        z,s,lev = I.design(x,np.zeros_like(x,bool),mode)
        p,buf = net.predict((z-mu)/sd)
        value,g,h = objective(p,y,x,s,arm,alpha)
        net.update(buf,g,schedule(i,fixed))
        if i%256 and i!=fixed:
            continue
        q = predict(model,dev[0])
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
        z = predict(model,x)
        scores = Q.scores(y,z)
        def split(a,axis,j):
            return a.reshape(-1,2,2,2,16).take(j,axis).reshape(-1,16)
        cols = [Q.scores(split(y,axis,j),split(z,axis,j))[1]for axis in (1,2)for j in (0,1)]
        print(mode,n,arm,i,round(logs[-1][-1],2),*np.round([*scores,*cols],4),flush=True)


if __name__=="__main__":
    compare(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:] or ARMS)
