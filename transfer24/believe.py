"""Recoverability forecasts for each signed spatial component.

Calibration is on predictions of a frozen law on unseen simulated
trajectories. No calibration error on a historical or public archive
is used. A positive label is a prediction improving on persistence.
Scoring the event and controlling its rate are separate problems.
"""
from pathlib import Path
import numpy as np
from . import pathlaw as L
B = L.B
GROUPS = ("All","Mean","Depth","Across","Interaction")
ARMS = ("Rate","Energy","Defect","Disagree","Static","Evolve","Relation")


def parts(a):
    return np.concatenate([a[...,None,:],L.scales(a)],-2)


def errors(y,h):
    f = L.rms(parts(y-h))
    z = L.rms(parts(y))
    return f,z


def labels(y,h):
    # Two independent reductions can round equal norms differently on
    # strided inputs. Use the exact directional test, always zero on ties.
    a,b = parts(y),parts(h)
    return (((2.*a-b)*b).sum(-1)>0.).astype(float)


def stats(p,h,arm):
    # Output [sample,5,features]. The entire action is separate from
    # its four orthogonal pieces. Information about the absolute scale
    # of an individual part is available to every nonlinear model.
    r = L.rms
    y = p.paths[...,L.C]
    t = parts(h)
    f = parts(y)
    m = p.weighted(f)
    signal = r(t)
    s = p.trace.std(1,keepdims=True).clip(1.e-7)
    uncertainty = np.sqrt(p.weighted(r(f-m[:,None])**2))
    defect = p.weighted(p.error)
    energy = L.ratio(signal,s)
    obs = L.ratio(signal,uncertainty)
    def build(a):
        return np.broadcast_to(a[:,None],signal.shape)
    e = build(-np.log(1.e-7+defect))
    if arm=="Rate":
        return np.empty((*signal.shape,0))
    if arm in ("Energy","Defect","Disagree"):
        return {"Energy":energy,"Defect":e,"Disagree":obs}[arm][...,None]
    center = r(m)
    others = parts(np.stack(list(p.point.values()),1))
    spread = r(others-t[:,None])
    vals = [energy,obs,e,L.ratio(center,s),L.ratio(signal,r(t-m)),
            L.ratio(r(t-m),s),L.ratio(spread.mean(1),s),
            L.ratio(spread.max(1),s),L.H.direction(m,t),
            L.ratio(signal,signal[:,:1])]
    # A strong static comparator sees all candidate uncertainty and
    # fit evidence but no path away from the destination.
    core = p.paths[...,L.C]
    raw = [build(z) for z in p.features.T]
    raw += [build(z) for z in (np.log(1.e-7+p.error.min(1)),
                              np.log(1.e-7+p.error.std(1)),
                              np.log(np.sum(p.mass**2,axis=1)),
                              np.log(s[:,0]))]
    values = np.stack(vals+raw,-1)
    if arm=="Static":
        return values
    traj = L.shape(p.paths)
    end = L.combine(traj[:,:,:,3:5])
    u = p.weighted(end)
    # Dynamics, short complement and secular component.
    for q in (u[:,2],u[:,1],u[:,3]-u[:,2],u[:,2]-u[:,1],u.mean(1)):
        g = parts(q)
        vals.extend([L.H.direction(t,g),L.ratio(r(g),signal)])
    dyn = np.stack(vals+raw,-1)
    if arm=="Evolve":
        return dyn
    if arm!="Relation":
        raise ValueError(arm)
    # Break the arrival down by directional scale. Compare with the
    # received signal after following the mean coherent transfer,
    # segment by segment, and after taking the direct path.
    v,u = L.bridge(p)
    b,c = L.segmented(p)
    rel = []
    for i in (0,12):
        near = parts(v[...,i+1])
        via = parts(v[...,i+3])
        relative = parts(v[...,i+7])
        for z in (near,via,relative):
            rel.extend([L.ratio(r(z),signal),L.H.direction(z,t)])
        rel += [L.ratio(r(near-via),signal),L.H.direction(near,via)]
    rel += [build(x)for x in np.column_stack([u,c]).T]
    return np.concatenate([dyn,np.stack(rel,-1)],-1)


def sigmoid(z):
    return 1./(1.+np.exp(-np.clip(z,-35.,35.)))


def logistic(z,y,reg):
    # One model per action type. Add one symmetric pseudo-observation
    # at the feature origin to ensure finite intercepts.
    x = np.column_stack([np.ones(len(y)),z])
    t = np.zeros(x.shape[1])
    t[0] = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    penalty = np.diag(np.r_[0.,np.full(x.shape[1]-1,reg*len(y))])
    for _ in range(16):
        p = sigmoid(x@t)
        a = x.T@(x*(p*(1.-p))[:,None])+penalty
        b = x.T@(p-y)+penalty@t
        extra = sigmoid(t[0])
        a[0,0] += extra*(1.-extra)+1.e-10
        b[0] += extra-.5
        step = np.linalg.solve(a,b)
        t -= step/max(1.,float(np.max(abs(step)))/3.)
        if np.linalg.norm(step)<1.e-8:
            break
    return t


def fit(p,h,y,arm,reg=.13):
    u = stats(p,h,arm)
    z,t = L.normalize(u)
    label = labels(y,h)
    if label.shape!=u.shape[:2]:
        raise ArithmeticError("groups")
    return arm,t,np.stack([logistic(z[:,k],a,reg) for k,a in enumerate(label.T)])


def predict(model,p,h):
    arm,t,w = model
    z,_ = L.normalize(stats(p,h,arm),t)
    return sigmoid(w[:,0]+np.sum(z*w[None,:,1:],2))


def auc(y,s):
    from scipy.stats import rankdata
    yes = y.astype(bool)
    a,b = int(yes.sum()),int((~yes).sum())
    if not a*b:
        return np.nan
    return float((rankdata(s)[yes].sum()-.5*a*(a+1))/(a*b))


def reliability(y,prob):
    # Return counts and successes, not just populated bin means.
    ix = np.minimum((prob*10).astype(int),9)
    m = np.bincount(ix,minlength=10)
    k = np.bincount(ix,weights=y,minlength=10)
    h = np.bincount(ix,weights=prob,minlength=10)
    return np.stack([m,k,h],-1)


def measure(y,prob):
    if np.any((prob<0.)|(prob>1.)) or not np.isfinite(prob).all():
        raise ValueError("probabilities")
    bins = reliability(y,prob)
    ece = abs(bins[:,1]-bins[:,2]).sum()/len(y)
    return np.array([y.mean(),prob.mean(),np.mean((prob-y)**2),auc(y,prob),ece])


def check(root,mode,domain,index=0,n=1280):
    from . import pairedpaths as P
    # Use two halves of the calibration simulations for a quick
    # diagnosis. Never select probabilities by the check split.
    if domain=="heat":
        x,r,z,ids = P.A.data(root,mode,domain,"fit",index)
        raw = P.heat(mode,x,r)
        y = z[:,P.C].astype(float)
        # sample concatenates coarse and fine windows, each by
        # spatial offset. The four members of a draw stay together.
        first = np.zeros(len(y),bool)
        start = 0
        for count in (96,128):
            keep = (np.arange(count)//4)%2==0
            k = np.tile(np.repeat(keep,4),4)
            first[start:start+len(k)] = k
            start += len(k)
        if start!=len(y):
            raise ValueError("simulation sizes")
        p,y0 = raw.take(first),y[first]
        d,z = raw.take(~first),y[~first]
    else:
        p,y0 = P.data(root,mode,domain,"fit",n)
        d,z = P.data(root,mode,domain,"cal")
    test,t = P.data(root,mode,domain,"check",None,index)
    arm = "Pool" if domain=="heat" else "Directed"
    a,b,s = L.design(p,arm=arm)
    u = L.weighted(a,b,y0,.0005 if domain=="heat" else .004,relative=.5)
    del b
    def read(v):
        q,r,_ = L.design(v,s,arm)
        return q+r@u
    cal,pred = read(d),read(test)
    target = labels(t,pred)
    for k in ARMS:
        m = fit(d,cal,z,k)
        v = predict(m,test,pred)
        result = np.stack([measure(yt,pr)for yt,pr in zip(target.T,v.T)])
        print(mode,domain,k,*np.round(np.r_[result[0],result[1:,2:].mean(0)],4),flush=True)


if __name__=="__main__":
    import sys
    for d in ("varying","heat"):
        for m in B.MODES:
            check(Path(sys.argv[1]),m,d)
