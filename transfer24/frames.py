"""Observable action frames for finite, noisy candidate libraries.

Construct trial directions for predicted increments *on a single query*.
Learn conditional moments of signed residuals along these directions
using independent source simulations. Individual path coefficients or
labels are not aligned between domains. Only the common frame is aligned.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import snapshots as G
R = G.R
E,S,J,L,B,C = R.E,R.S,R.J,R.L,R.B,R.C
r = L.rms


def anchor(d,system):
    return d[("Resolved","Pool")[system]]


def adj(k):
    return k.swapaxes(-1,-2)


def diagonalize(p,h):
    """Four orthogonal sectors with paths on the destination.

    Learned projections use first moments and shrinkage covariance.
    A poorly sampled covariance alone is not an identifiability test.
    """
    t = L.scales(h)
    k = L.scales(p.paths[...,C])
    k0 = p.weighted(k)
    f = k-k0[:,None]
    x = f.swapaxes(1,2)
    q = adj(x* p.mass[:,None,:,None])@x
    # Project t along modes of candidate variance. Keep a fixed floor
    # relative to *both* signal and disagreement, including rank 1 sectors.
    signal = (t*t).sum(-1)
    noise = np.trace(q,axis1=-2,axis2=-1)
    floor = .003*signal.sum(1,keepdims=True)+1.e-24
    tot = signal+noise+floor
    q = q/tot[...,None,None]
    v = t-k0
    qs = np.stack([t,v],-1)
    eye = np.eye(16)
    vars = []
    for kappa in (.045,.45):
        op = q+kappa*eye
        vars.append(np.linalg.solve(op,q@qs))
    return t,k0,noise,tot,vars


def trial(p,h,arm):
    # Only the incumbent and its matched trajectories, no privileged
    # field or candidate identifiers. No statistics from other queries.
    if arm not in ("Rigid","Local","End","Change","Direct","Reversed","Travel","Middle"):
        raise ValueError(arm)
    t,m,n,e,s = diagonalize(p,h)
    dest = E.features(p,h,"Projection")[:,1:]
    f = []
    def add(g):
        if g.ndim!=3 or g.shape[1:]!=(4,16):
            raise ValueError(g.shape)
        f.append(g[...,None])
    # All four sectors of one case have a common alignment, but sectors
    # can receive different amplitudes, including sign reversal.
    add(t)
    add(t-m)
    if arm=="Rigid":
        return f[0]
    d = (n/e)[...,None]
    add(t*d)
    f.extend(s)
    if arm=="Local":
        return np.concatenate(f,-1)
    # Nonlinear controls use the reliability of signed excursions.
    scale = np.sqrt(e)[...,None]
    f.append(t[...,None]*dest[:,:,None,:])
    f.append((t-m)[...,None]*dest[:,:,None,:])
    if arm=="End":
        return np.concatenate(f,-1)
    v = L.combine(L.shape(p.weighted(p.paths))[:,:,3:5])
    a,b,c,u = [L.scales(v[:,j])for j in range(4)]
    increments = [u-c,(u-b)*.5,(b-a),2.*c-b-u]
    def act(y):
        # Smooth trust length relative to current action and ensemble.
        power = (y*y).sum(-1,keepdims=True)
        adjoint = (t*y).sum(-1,keepdims=True)
        gain = adjoint/(e[...,None]+power)
        stable = y*(scale/np.sqrt(power+e[...,None]))
        add(stable)
        add(gain*t)
        add(gain*stable)
        add(stable*d)
    for dy in increments:
        act(dy)
    if arm=="Change":
        return np.concatenate(f,-1)
    variant = {"Reversed":"Reversed","Middle":"Center"}.get(arm,"Joint")
    trans,stats = S.phases(p,variant)
    y = L.scales(trans.swapaxes(-1,-2))
    for i in (0,15,30):
        # Destination projection through measured-side, via-middle and
        # partial information blocks. Separate low and high spatial bands.
        direct,via,late,update,rest = [y[:,i+j]for j in (0,3,6,9,12)]
        if arm=="Direct":
            choices = (direct,via,late,rest)
        else:
            choices = (direct-via,late-via,update,rest)
        for value in choices:
            act(value)
    f.append(t[...,None]*stats[:,None,None,:])
    return np.concatenate(f,-1)


def features(p,h,arm,cut=288):
    # Avoid a dense [all observations, sectors, pixels, feature] cache.
    # Map back with fixed projections to keep the empirical operator small.
    for i in range(0,len(h),cut):
        idx = slice(i,i+cut)
        z = trial(p.take(idx),h[idx],arm)
        yield idx,z.sum(1)


def matrix(p,h,arm):
    return np.concatenate([z for _,z in features(p,h,arm)])


def data(a,system):
    p,v,y = a
    return p,anchor(v,system),y[:,C]


def train(plans,arm,penalty=.08,rounds=7,share=1.,rho=.4):
    """Joint effect and system-specific deviation with shared shrinkage.

    Normalize all actions and references by a single constant computed
    within each simulated training set, never within the evaluation set.
    """
    cells = []
    for sys_,(p,a,y) in enumerate(plans):
        g = matrix(p,a,arm)
        scale = max(1.e-10,r(y).mean())
        b = (y-a)/scale
        s = r(y)/scale
        # Balance by cases, not by the number of sensors or trajectories
        # in a given simulation generator.
        cells.append((g/scale,b,s))
    size = cells[0][0].shape[-1]
    theta = np.zeros((len(cells),size))
    # theta[0]=common+contrast, theta[1]=common-contrast.
    # Diagonalize the prior through the sum and difference of branches.
    if len(cells)not in (1,2):
        raise ValueError("source count")
    contrast = 0. if len(cells)==1 else (1.-share)/(share+1.)
    for _ in range(rounds):
        gram = np.eye(size*len(cells))*penalty
        if len(cells)==2:
            gram[:size,size:] = gram[size:,:size] = np.eye(size)*penalty*contrast
        rhs = np.zeros(len(gram))
        for j,(q,y,s) in enumerate(cells):
            d = slice(j*size,(j+1)*size)
            e = y-q@theta[j]
            w = s.clip(.10,10.)**(-rho)/np.sqrt(r(e)**2+.03**2*(s+.25)**2)
            w = np.sqrt(w/w.sum()/16.)
            x = (q*w[:,None,None]).reshape(-1,size)
            z = (y*w[:,None]).ravel()
            gram[d,d] += x.T@x
            rhs[d] = x.T@z
        theta = np.linalg.solve(gram,rhs).reshape(len(cells),size)
    return theta


def apply(p,a,arm,w):
    out = np.empty_like(a,dtype=float)
    for sl,v in features(p,a,arm):
        out[sl] = a[sl]+v@w
    return out


def packets(root,mode,index,folds=("cal","check")):
    wave = root/"comparators"/mode
    hdir = root/"comparators"/mode/("heat"+str(index))
    if not (hdir/"model.npz").exists():
        tick = time.process_time()
        bundle = S.heatnet(root,mode,index)
        p,y = S.heatdata(root,mode,index,"fit",bundle)
        model = R.heat_fit(p,y)
        G.save(hdir/"model.npz",(model,time.process_time()-tick))
        del p,y
    else:
        bundle = S.heatnet(root,mode,index)
        model,_ = G.load(hdir/"model.npz")
    for fold in folds:
        f = hdir/(fold+".npz")
        if not f.exists():
            tick = time.process_time()
            q = R.sim_heat(root,mode,fold,model,bundle)
            G.save(f,(q,time.process_time()-tick))
        yield (G.load(wave/f.name)[0],G.load(f)[0])


def demo(root,mode,index):
    fit,check = list(packets(root,mode,index))
    tr = [data(x,i)for i,x in enumerate(fit)]
    va = [data(x,i)for i,x in enumerate(check)]
    def g(y,a):
        return B.status(y,a)["gain"]
    print(mode,index,"Center",*[g(y,a)for p,a,y in va],flush=True)
    for arm in ("Local","End","Change","Direct","Middle","Reversed","Travel"):
        cum = []
        for penalty in (.008,.08,.8):
            w = train(tr,arm,penalty,share=6.)
            scores = []
            for j,(p,a,y)in enumerate(va):
                b = apply(p,a,arm,w[j])
                scores.append(g(y,b))
            cum.extend(scores)
        print(mode,index,arm,*np.round(cum,4),flush=True)


if __name__=="__main__":
    for m in B.MODES:
        demo(Path(sys.argv[1]),m,int(sys.argv[2]))
