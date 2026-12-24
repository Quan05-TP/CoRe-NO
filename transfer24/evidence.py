"""Test transfer of *evidence* without transferring response coefficients.

For a proposed action h and orthogonal group, the exact event of a win
over persistence depends only on y projected on h. Build dimensionless
cross moments in those directions. Exclude all absolute clock, family,
candidate identity, raw signal level and fitted nuisance parameters.
"""
import sys,time
import numpy as np
from pathlib import Path
from . import path_state as S, believe as J
P,V,L,B,C,H = S.P,S.V,S.L,S.B,S.C,S.H
r = L.rms
ARMS = ("Size","Agreement","Projection","Last","Lag","Dynamic","Break","Shortcut")
FAMILIES = ("wave","heat")


def representations(p,h):
    # All directional scores use a single proposed forecast h.
    t = J.parts(h)
    k = J.parts(p.paths[...,C])
    a = p.weighted(k)
    sigma = np.sqrt(p.weighted(r(k-a[:,None])**2))
    z = r(t)
    scale = z[:,:1].clip(1.e-15)
    floor = .025*scale+1.e-12
    scale = z+floor
    return t,k,a,z,scale,floor,sigma


def features(p,h,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    t,k,a,z,scale,floor,sigma = representations(p,h)
    signal = z/scale
    denom = np.sqrt(z*z+sigma*sigma)+floor
    def f(x):
        return np.broadcast_to(x,z.shape)
    # The variance of a path can vanish. No division by zero can
    # be allowed to turn a zero path into evidence of its recovery.
    weight = signal
    pt = (k*t[:,None]).mean(-1)/(scale*scale)[:,None]
    mean = p.weighted(pt)
    spread = np.sqrt(p.weighted((pt-mean[:,None])**2))
    agree = p.weighted((pt>.5).astype(float))
    consistent = p.weighted(H.direction(k,t[:,None]))
    scale_position = L.ratio(z,z[:,:1])
    basic = [scale_position,L.ratio(z,p.trace.std(1,keepdims=True))]
    public = [L.ratio(z,sigma+floor),H.direction(a,t),mean.clip(-2.,3.),agree,
              consistent,L.ratio(z,r(t-a)+floor),L.ratio(r(a),sigma+floor)]
    if arm=="Size":
        vals = basic
    elif arm=="Agreement":
        vals = public
    else:
        # Normalize *per ray of interest* before aggregating proposals
        # to avoid treating energy in orthogonal directions as agreement.
        ratio = (mean-.5)/(spread+.2)
        vals = public+[spread.clip(0.,4.),ratio.clip(-3.,3.),scale_position,
                       signal,spread/(sigma/scale+.15),
                       p.weighted(((pt-.5)/(.30+spread[:,None])).clip(-2.,2.)),
                       p.weighted((pt-mean[:,None]).clip(-2.,2.)**2)]
    if arm in ("Size","Agreement","Projection"):
        return np.stack(vals,-1)
    v = L.shape(p.paths)
    x = p.weighted(v)
    end = J.parts(L.combine(x[:,:,3:5]))
    # Estimate recent kinematics, also used by the terminal-only rival.
    def add(q):
        vals.extend([H.direction(t,q),L.ratio(r(q)+floor,scale),
                     np.clip((t*q).mean(-1)/(scale**2),-2.,2.)])
    add(end[:,3]-end[:,2])
    add((end[:,3]-end[:,1])*.5)
    add((end[:,0]-end[:,2])*.5)
    add(end.mean(1))
    if arm=="Last":
        return np.stack(vals,-1)
    lag = J.parts(L.combine(x[:,:,2:4]))
    add(lag[:,2])
    add(lag[:,3]-lag[:,1])
    add(lag.mean(1))
    if arm=="Lag":
        return np.stack(vals,-1)
    kind = {"Dynamic":"Joint","Break":"Reversed","Shortcut":"Center"}[arm]
    h,m = S.phases(p,kind)
    for i in (0,15,30):
        direct = J.parts(h[...,i])
        through = J.parts(h[...,i+3])
        update = J.parts(h[...,i+9])
        add(direct)
        add(direct-through)
        add(update)
        vals.append(H.direction(update,direct-through))
    vals.extend(f(a[:,None])for a in m.T)
    return np.stack(vals,-1)


def fit(z,y,ridge=.15,shared=False):
    # Fixed regularization and feature support are portable across domains.
    n,p,k = z.shape
    if shared:
        v,stat = L.normalize(z.reshape(n*p,k))
        theta = J.logistic(v,y.reshape(-1),ridge)
        return True,stat,theta
    v,stat = L.normalize(z)
    theta = np.stack([J.logistic(v[:,i],t,ridge)for i,t in enumerate(y.T)])
    return False,stat,theta


def predict(model,z):
    shared,stat,theta = model
    v = L.normalize(z,stat)[0]
    if shared:
        return J.sigmoid(theta[0]+v@theta[1:])
    return J.sigmoid(theta[:,0]+(theta[None,:,1:]*v).sum(2))


def factors(p,h,y,arm):
    return features(p,h,arm),J.labels(y[:,C],h)


def trial(root,mode,index=0,n=1344,arms=ARMS):
    fitsets = [S.wave(root,mode,"fit",n),S.heatdata(root,mode,index,"fit")]
    checks = [S.wave(root,mode,"check"),S.heatdata(root,mode,index,"check")]
    for arm in arms:
        def get(q):
            return [factors(p,p.point["Anchor"],y,arm)for p,y in q]
        train = get(fitsets)
        test = get(checks)
        for i,tag in enumerate(FAMILIES):
            for share in (True,False):
                model = fit(*train[i],shared=share)
                row = []
                for z,y in test:
                    s = predict(model,z)
                    v = np.array([J.measure(a,b)for a,b in zip(y.T,s.T)])
                    row.extend([*v[0,[3,2]],*v[1:,[3,2]].mean(0)])
                print(mode,arm,tag,int(share),*np.round(row,4),flush=True)


if __name__=="__main__":
    for m in B.MODES:
        trial(Path(sys.argv[1]),m,0,int(sys.argv[2]),sys.argv[3:] or ARMS)
