"""Learning conditional responses without using a companion query.

A signed perturbation affects both the current prediction and its
sensitivity. A scalar shrinker of each history can make their difference
larger by changing the coefficient at two nearby points. Regress on
paired changes of **the entire product** and hence price this effect.
"""
from pathlib import Path
import sys,time,json
import numpy as np
from . import age_bank as A, pathlaw as L
B,R = A.B,A.R
RMS = L.rms
FRONT = A.ARMS.index("Front")
BALANCED = A.ARMS.index("Balanced")


def even_odd(x):
    a = x.reshape(-1,2,*x.shape[1:])
    return .5*(a[:,0]+a[:,1]),.5*(a[:,1]-a[:,0])


def sectors(y):
    m = L.scales(y)
    return np.stack([m[:,0],m[:,1]+m[:,2],m[:,3]],-1)


def slice_history(x,mode):
    # Orient the two vertical faces. Level 0 at the boundary of the
    # hole, level 1 a further pixel out. No imputation using future data.
    plan = B.geometry(mode)[0]
    ix = {tuple(pt):i for i,pt in enumerate(plan)}
    grid = np.array([[[ix[i,k,t]for i in range(8,12)]for k in (4,15)] for t in
                 ((0,-1,-4,-8) if mode==B.MODES[0] else (0,-1,-2,-3))])
    v = x[:,grid]
    # The same coarse and fine sectors as in the output. Take differences
    # before pooling opposite faces to remove common offsets.
    if mode==B.MODES[1]:
        idx = np.array([[[ix[i,k,t]for i in range(8,12)]for k in (3,16)] for t in (0,-1,-2,-3)])
        w = x[:,idx]
    else:
        idx = np.array([[[ix[k,i,t]for i in (7,9,10,12)]for k in (4,15)] for t in (0,-1,-4,-8)])
        w = x[:,idx]
    return v,w


def history(x,mode):
    z = x.astype(float)
    r = z.std(1).clip(1.e-7)
    a,b = slice_history(z,mode)
    def norm(q):
        return RMS(q.reshape(len(z),-1))
    le = lambda q: L.ratio(norm(q),r)
    dot = lambda u,v: np.sum(u*v,axis=(1,2,3))/(
                norm(u)*norm(v)*u.shape[1]*u.shape[2]*u.shape[3]).clip(1.e-12)
    def parts(q):
        q0 = q.mean(-1,keepdims=True)
        return q,q0,q-q0
    basic = [np.log(r),np.abs(z.mean(1)-.5)]
    d = []
    for g in (a,b):
        e = g[:,:-1]-g[:,1:]
        basic.extend([le(e),le(g-g.mean((1,2,3),keepdims=True))])
        for v in parts(e):
            d.extend([le(v[:,:1]),le(v[:,1:2]),le(v[:,2:]),le(v[:,:1]-v[:,1:2]),
                      dot(v[:,:1],v[:,1:2]),dot(v[:,1:2],v[:,2:])])
    coupling = []
    for h,g in zip(parts(a),parts(b)):
        # Three histories can distinguish inward vs outward increments
        # on the short two-depth stencil. On the long array this measures
        # coupling to the lateral faces, not a known travel distance.
        s,t = h[:,1:]-h[:,:-1],g[:,1:]-g[:,:-1]
        coupling.extend([dot(s,t),dot(s[:,1:],t[:,:2]),dot(t[:,1:],s[:,:2]),
                         le(s-t),le(s+t)])
    return np.array(basic).T,np.array(d).T,np.array(coupling).T


def features(x,d,mode,kind,stats=None):
    # All nonlinearities act on the individual input, before coupling.
    h = d[:,FRONT]
    m = d.mean(1)
    def normal(z):
        return L.normalize(z,stats)
    loc = np.std(x.astype(float),axis=1).clip(1.e-8)
    spread = RMS(d-m[:,None]).mean(1)
    p = RMS(m)
    u = np.column_stack([L.ratio(RMS(h),loc),L.ratio(RMS(h),p),
                         L.ratio(spread,loc),L.ratio(spread,p),
                         L.ratio(RMS(h-m),p)])
    if kind=="Disagreement":
        return normal(u)
    if kind=="Trace":
        return normal((x.astype(float)-.5)/loc[:,None])
    b,g,t = history(x,mode)
    if kind=="Static":
        return normal(b)
    if kind=="Temporal":
        return normal(np.column_stack([b,g]))
    if kind in ("Motion","Signals"):
        return normal(np.column_stack([b,g,t]))
    return normal(np.column_stack([b,g,t,u]))


def design(x,d,mode,arm,stats=None):
    h = d[:,FRONT]
    m = d.mean(1)
    others = (d-m[:,None]).swapaxes(1,2)
    def const(g):
        return g[...,None]
    if arm=="Scalar":
        return const(h),None
    if arm=="Stack":
        return np.concatenate([const(m),others],2),None
    if arm=="Multiscale":
        return L.scales(d).transpose(0,3,1,2).reshape(len(x),16,-1),None
    z,s = features(x,d,mode,arm,stats)
    terms = [const(m),others,m[...,None]*z[:,None]]
    if arm in ("Bands","Modes"):
        terms[-1] = (sectors(m)[:,:,:,None]*z[:,None,None,:]).reshape(len(x),16,-1)
    if arm in ("Modes","Residual","Signals"):
        for a in (d[:,BALANCED]-m,d[:,FRONT]-m):
            terms.append(a[...,None]*z[:,None])
    return np.concatenate(terms,2),s


def moments(x,d,y,mode,arm):
    q,s = design(x,d,mode,arm)
    return equations(q,y),s


def equations(q,y):
    # Each block includes two widths with identical incident energy.
    def eq(w,z):
        x = w.reshape(-1,w.shape[-1])
        t = z.ravel()
        p = max(t@t,1.e-24)
        return x.T@x/p,x.T@t/p
    b,t = even_odd(q)
    h,z = even_odd(y)
    c = t[::2]-t[1::2]
    j = z[::2]-z[1::2]
    return eq(q,y),eq(t,z),eq(c,j),eq(b,h)


def fit(rows,reg=.01,odd=1.,interaction=.15,ordinary=.35):
    w = (ordinary,odd,interaction,0.)
    a,b = [sum(m[j]*v for m,v in zip(rows,w))for j in range(2)]
    shift = np.diag(a).clip(1.e-4)
    return np.linalg.solve(a+reg*np.diag(shift),b)


def scores(y,a):
    # Return pooled point skill, signed skill, and interaction skill.
    def f(v,t,degree=1.):
        return 100.*(1.-(np.sum((v-t)**2)/max(np.sum(v**2),1.e-30))**degree)
    _,v = even_odd(y)
    _,t = even_odd(a)
    return np.array([f(y,a,.5),f(v,t),f(v[::2]-v[1::2],t[::2]-t[1::2])])


def portion(root,fold,m,i,b):
    x,y = A.data(root,fold,m,True)
    return x,A.read(root,fold,m,i,b,A.digest(x))[0],y


def dev(root,mode,i,b):
    fitset = portion(root,"learn",mode,i,b)
    x,d,y = portion(root,"screen",mode,i,b)
    bench = {k:scores(y,d[:,j])for j,k in enumerate(A.ARMS)}
    show = lambda name,s:print(mode,i,b,name,*np.round(s,4),flush=True)
    for k,v in bench.items():
        show(k,v)
    show("Mean",scores(y,d.mean(1)))
    for arm in ("Scalar","Stack","Multiscale","Disagreement","Static","Temporal","Motion","Full",
                 "Signals","Residual","Bands","Modes","Trace"):
        rows,s = moments(*fitset,mode,arm)
        q,_ = design(x,d,mode,arm,s)
        for j,(reg,u,c,e)in enumerate(((.004,1.,.15,.35),(.06,1.,.15,.35),
                   (.3,1.,.15,.35),(.04,1.,0.,.0),(.04,1.,0.,.85),(.04,0.,0.,1.))):
            v = fit(rows,reg,u,c,e)
            show(arm+"."+str(j),scores(y,q@v))
        del q


if __name__=="__main__":
    for m in B.MODES:
        dev(Path(sys.argv[1]),m,int(sys.argv[2]),sys.argv[3])
