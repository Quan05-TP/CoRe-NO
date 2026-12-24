"""Innovation transport via Schur complements of measured paths.

A finite collection of plausible internal evolutions does not determine
unique travel times. Orthogonalize the changes at the origin, through
the intermediate depth, and at the destination. This gives conditional
channels and a test of incremental response *after* the middle is known.
All calculations use inferred trajectories only, within one observation.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import pairedpaths as Q, pathlaw as L, paired as P
R,H,V,C,B = Q.A,L.H,Q.V,L.C,L.B
EPS = 1.e-18


def transpose(x):
    return x.swapaxes(-2,-1).conj()


def conditional(mass,v,alpha=.12,misalign=False):
    """Predict far variation using paired shallow and midpath changes.

    Each case has many coordinates (2 faces x 4 receivers, K paths).
    Block states contain quadrature or time components. Condition on the
    middle before attempting to transport the remaining near signal.
    """
    # v [n,k,levels,8,t]. Third and fourth index select 8 rays and
    # time channels. One regression per case, *pooled across rays*.
    n,k,r,dim = v.shape[0],v.shape[1],v.shape[-2],v.shape[-1]
    def flatten(a):
        return a.reshape(n,k*r,dim)
    a,b = flatten(v[:,:,0]),flatten(v[:,:,2])
    if misalign:
        a = a.reshape(n,k,r,dim)[:,:,::-1].reshape(n,k*r,dim)
    c = np.concatenate([flatten(v[:,:,j])for j in (3,4)],-1)
    w = np.broadcast_to(mass[:,:,None],(n,k,r)).reshape(n,k*r)/r
    w = w[...,None]
    inner = lambda x,y:transpose(x)@(w*y)
    aa,bb,cc = inner(a,a),inner(b,b),inner(c,c)
    ab,ac,bc = inner(a,b),inner(a,c),inner(b,c)
    tr = lambda x:np.trace(x,axis1=-1,axis2=-2).real
    power = (tr(aa)+tr(bb)+.5*tr(cc))/(3.*dim)
    floor = (alpha*power+EPS)[:,None,None]*np.eye(dim)
    ga,gb = aa+floor,bb+floor
    ba = transpose(ab)
    # Regression of near and far against mid. Schur complement
    # eliminates mid without requiring an invertible temporal Gram.
    ar = np.linalg.solve(ga,np.concatenate([ab,ac],-1))
    br = np.linalg.solve(gb,np.concatenate([ba,bc],-1))
    tf = ar[...,dim:]
    tm = ar[...,:dim]@br[...,dim:]
    back = br[...,:dim]
    end = br[...,dim:]
    da = ga-ab@back
    dc = ac-ab@end
    kernel = np.linalg.solve(da,dc)
    reduction = transpose(dc)@kernel
    reduced = cc-transpose(bc)@end
    intensity = (tr(reduction)/(tr(reduced)+EPS)).clip(0.,1.)
    def avg(x):
        h = x.reshape(n,k,r,dim)
        return np.sum(mass[...,None,None]*h,1)
    s,m = avg(a),avg(b)
    y = (mass[...,None,None]*c.reshape(n,k,r,2*dim)).sum(1)
    near = s@tf
    motion = s@tm
    late = m@end
    update = (s-m@back)@kernel
    resid = y-late-update
    def track(z):
        return z.reshape(n,r,2,dim).swapaxes(1,2)
    directions = [track(t)for t in (near,motion,late,update,resid)]
    side = [intensity,tr(reduced)/(tr(cc)+EPS),tr(da-floor)/(tr(aa)+EPS)]
    def size(z):
        return np.sqrt(np.mean(np.abs(z)**2,axis=(1,2)))
    for t in (late,update,near-motion,resid):
        side.append(L.ratio(size(t),size(y)))
    return directions,np.column_stack(side)


def phases(p,kind="Joint"):
    """Origin-conditioned continuation at horizontal low and high scales."""
    v = L.shape(p.paths)
    u,q,z = L.moments(v)
    mode = {"Joint":"real","Reversed":"real","Complex":"complex","Intensity":"amp",
            "Previous":"real","Center":"real","Standing":"real"}[kind]
    # Joint uses real 4-dimensional state, Complex uses a single
    # complex channel and tests phase-covariance of the propagator.
    if mode=="real":
        x = np.stack([u,q.real,q.imag,z],axis=-1)
    elif mode=="complex":
        x = q[...,None]
    else:
        x = abs(q)[...,None]
    if kind=="Previous":
        x = x.copy()
        x[:,:,[0,2]] = x[:,:,[1,2]]
    if kind=="Center":
        x = x.copy()
        x[:,:,[0,2]] = x[:,:,[3,4]]
    if kind=="Standing":
        x = x.copy()
        x[:,:,[0,2]] = x[:,:,[2,2]]
    cols,aux = [],[]
    for band in ("all","low","high"):
        f = x.reshape(*x.shape[:-2],2,4,x.shape[-1])
        slow = f.mean(-2,keepdims=True)
        if band=="low":
            f = np.broadcast_to(slow,f.shape)
        elif band=="high":
            f = f-slow
        vals,side = conditional(p.mass,f.reshape(x.shape),misalign=kind=="Reversed")
        aux.append(side)
        for g in vals:
            if mode=="real":
                d,c,s,h = np.moveaxis(g,-1,0)
                cols.extend([L.combine(d+s+h),L.combine(s),L.combine(c)])
            else:
                cols.extend([L.combine(g[...,0].real),L.combine(g[...,0].imag)])
    return np.stack(cols,-1),np.column_stack(aux)


def heatnet(root,mode,index):
    models = P.T.network(root,mode,index)
    more,fees = {},{}
    for arm in P.ARMS:
        f = P.location(root,mode,index,arm)
        more[arm],fees[arm] = P.load(f,mode,arm,P.SEEDS[index],"timed")
    return models,more,fees


def heater(bundle,mode,x):
    models,more,_ = bundle
    x = x.astype("f4")
    h = P.T.predict(models,x)
    extra = {k:P.G.orbit(m,x).mean(1).astype(float) for k,m in more.items()}
    return Q.heat(mode,x,h,extra)


def split(ids=(96,128),offsets=4):
    # Never separate the four perturbed members of one fine-solver draw.
    seq = []
    for n in ids:
        b = np.repeat(np.arange(n)//4,4)
        seq.extend(np.tile(b%2==0,offsets))
    return np.array(seq)


def heatdata(root,mode,index=0,fold="fit",bundle=None):
    if bundle is None:
        bundle = heatnet(root,mode,index)
    offsets = (0,5,10,15) if fold in ("fit","cal") else (0,)
    name = "cal" if fold=="fit"else fold
    x,z,ids = R.heatset(root,mode,name,offsets)
    if name=="cal":
        a = split()
        i = a if fold=="fit"else ~a
        x,z = x[i],z[i]
    return heater(bundle,mode,x),z.astype(float)


def wave(root,mode,fold,n=None):
    x,r,y,w,cost = V.J.read(root,mode,fold,n)
    return Q.wave(mode,x,r,w),y.astype(float)

def inputs(p,kind):
    a = p.point["Anchor"]
    z,r,e = L.summary(p)
    u = L.basics(p)
    b = p.weighted(p.paths[...,C])
    side = np.stack([a,b,b-a],-1)
    z0 = np.log(p.trace.std(1).clip(1.e-8))
    if kind=="Simple":
        return a,side,z[:,:5]
    if kind=="Fixed":
        return a,np.concatenate([side,u],-1),z
    v,m = phases(p,kind)
    return a,np.concatenate([side,u,v],-1),np.column_stack([z,m])


def design(features,stats=None):
    a,raw,z = features
    h,s = L.normalize(z,stats)
    terms = V.compress(raw)
    return a,np.concatenate([terms,a[...,None]*h[:,None,:]],-1),s


def test(root,mode,index=0,n=896,arms=None):
    arms = arms or ("Simple","Fixed","Joint","Complex","Reversed","Center")
    data = [[wave(root,mode,k,l)for k,l in (("fit",n),("check",None))],
            [heatdata(root,mode,index,k) for k in ("fit","check")]]
    for tag in arms:
        h = []
        for i,((p,y),(q,t)) in enumerate(data):
            base,r,stats = design(inputs(p,tag))
            u = L.weighted(base,r,y[:,C],.001,relative=.5)
            row = []
            for j,samples in enumerate(data):
                (d,w) = samples[1]
                a,b,_ = design(inputs(d,tag),stats)
                for val in (a,a+b@u):
                    row.append(B.status(w[:,C],val)["gain"])
            print(mode,i,tag,*np.round(row,4),flush=True)


if __name__=="__main__":
    for m in B.MODES:
        test(Path(sys.argv[1]),m,0,int(sys.argv[2]),sys.argv[3:])
