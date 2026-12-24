"""One shared receiver conditioned on temporal differences and spatial fluxes.

A small NumPy reference. The observation vector and its discrete gradients
are always computed exclusively on the measured exterior. Supervision may
supply projected interior labels only during training.
"""
from functools import lru_cache
from pathlib import Path
import time
import numpy as np

from . import thermal as T, sets as S
B = T.B


@lru_cache(None)
def action(mode):
    a,b = [],[]
    for i,j,sgn in T.views(mode):
        # Use reflected readings. Fill the few absent oldest samples
        # using the closest measured time at the reflected position.
        i = i.copy()
        g = B.geometry(mode)[0]
        for u in np.flatnonzero(i<0):
            v = np.flatnonzero(np.all(g[:,:2]==g[u,:2],1)&(g[:,2]>g[u,2]))
            k = v[i[v]>=0]
            i[u] = i[k[g[k,2].argmin()]]
        a.append(i)
        b.append(j)
    return np.stack(a),np.stack(b),np.array([1,1,-1,-1],dtype="f4")[:,None]


def project(x,mode,kind):
    w,s = T.normalized(x,mode,kind)
    return np.ascontiguousarray(w),np.ascontiguousarray(s)


def data(x,y,mode,kind,fold=True):
    out = []
    for i,(row,col,sgn) in enumerate(zip(*action(mode))):
        if i and not fold:
            break
        z = x[:,row] if sgn>0 else 1.-x[:,row]
        a,t = project(z,mode,kind)
        v = sgn*y[:,col]/t if y is not None else None
        out.append((a,t,v))
    return out


class Signal:
    def __init__(self,dims,rng):
        self.params = []
        for i,(m,n) in enumerate(zip(dims,dims[1:])):
            last = (i==len(dims)-2)
            h = rng.normal(size=(m,n))*((.016 if last else 1.65)/m)**.5
            self.params.append(h.astype("f4"))
            self.params.append(np.zeros(n,dtype="f4"))
        self.n = len(self.params)
        self.m = [np.zeros_like(p)for p in self.params]
        self.v = [np.zeros_like(p)for p in self.params]
        self.time = 0

    def predict(self,x,weights=None):
        params = self.params if weights is None else weights
        buf = [x]
        for i in range(0,self.n,2):
            y = (x@params[i])+params[i+1]
            if i+2==self.n:
                return y,buf
            # Smooth activation with nonzero derivative near zero.
            q = 1./(1.+np.exp(-y.clip(-40.,40.)))
            x = y*q
            buf.extend([q+x*(1.-q),x])

    def update(self,buf,g,rate):
        self.time += 1
        lr = rate*np.sqrt(1.-.999**self.time)/(1.-.9**self.time)
        for i in range(self.n-2,-1,-2):
            dw = buf[i].T@g
            db = g.sum(0)
            if i:
                g = (g@self.params[i].T)*buf[i-1]
            for j,d in ((i,dw),(i+1,db)):
                self.m[j] *= .9
                self.m[j] += .1*d
                self.v[j] *= .999
                self.v[j] += .001*d*d
                self.params[j] *= 1.-rate*.001
                self.params[j] -= lr*self.m[j]/(np.sqrt(self.v[j])+1.e-8)


def flatten(dat):
    return tuple(np.concatenate([x[k] for x in dat]) for k in (0,1,2))


def statistics(z):
    f = z.mean(0)
    s = z.std(0).clip(.02)
    return f,s


def loss_and_grad(y,p,kind="l1"):
    v = p-y
    t = np.sqrt((y*y).mean(1,keepdims=True)+1.e-6)
    e = np.sqrt((v*v).mean(1,keepdims=True)+1.e-6)
    if kind=="mse":
        return (e**2).mean()*.5,v/v.size
    if kind=="l1":
        return e.mean(),v/(v.size*e)
    if kind=="relative":
        return (e/(.12+t)).mean(),v/(v.size*e*(.12+t))
    raise ValueError(kind)


def fit(x,y,mode,kind="balanced",steps=2048,seed=581,n=128,b=128,fold=True,
        loss="l1",depth=3,rate=.00225,dev=None):
    t = time.process_time()
    a,sd,u = flatten(data(x,y,mode,kind,fold))
    mu,s = statistics(a)
    a -= mu
    a /= s
    u = u.clip(-2.,2.)
    net = Signal([a.shape[1]]+[n]*depth+[16],np.random.default_rng(seed))
    get = np.random.default_rng(seed+3105997)
    logs = []
    best = None
    value = np.inf
    if dev is not None:
        valid = data(dev[0],None,mode,kind,fold)
    for step in range(1,steps+1):
        which = get.integers(0,len(a),b)
        target = u[which]
        p,cache = net.predict(a[which])
        cost,g = loss_and_grad(target,p,loss)
        lr = rate*(.1+.9*.5*(1.+np.cos(np.pi*step/steps)))
        net.update(cache,g,lr)
        if step in (64,128,256,512,1024,1536,2048,3072,4096,steps) or not step%1024:
            if not np.isfinite(cost):
                raise ValueError("numerical failure")
            if dev is not None:
                v = infer((mu,s,net,mode,kind,fold),valid,prepared=True)
                err = B.rms(v-dev[1]).mean()
                if err<value:
                    best = [p.copy()for p in net.params]
                    value = err
                logs.append([step,float(100*(1.-err/B.rms(dev[1]).mean()))])
    if best is not None:
        net.params = best
    return (mu,s,net,mode,kind,fold),logs,time.process_time()-t


def infer(model,x,prepared=False):
    mu,s,net,mode,kind,fold = model
    views = x if prepared else data(x,None,mode,kind,fold)
    y = []
    for (_,col,sgn),(a,t,_) in zip(zip(*action(mode)),views):
        v = net.predict((a-mu)/s)[0]*t
        y.append(v[:,col]*sgn)
    return np.mean(y,axis=0)


def run(path,mode,steps):
    x = B.select(S.new(path,"plate"),mode)
    d = B.select(S.new(path,"plate","dev"),mode)
    print(mode,x.shape,d.shape,flush=True)
    for kind,loss in (("contrast","l1"),("scaled","l1"),("balanced","l1"),
                      ("balanced","relative"),("balanced","mse"),("joint","l1")):
        net,trace,cpu = fit(x[:,:75],x[:,75:],mode,kind=kind,steps=steps,loss=loss,
                            dev=(d[:,:75],d[:,75:]))
        print(kind,loss,round(cpu,2),np.round(np.array(trace)[:,1],3),flush=True)


if __name__=="__main__":
    import sys
    for mode in sys.argv[3:]:
        run(Path(sys.argv[1]),mode,int(sys.argv[2]))
