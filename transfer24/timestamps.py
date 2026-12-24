"""An orthogonal test of a sampling-clock hypothesis on archived development.

Nominal time units are an explicit prior. The blind estimator receives
no clock metadata, exact physical parameters, speed or initial condition.
Search and fit the continuous phase error after removing reconstruction
nuisance directions (upper envelope in the assumed family only).
"""
from pathlib import Path
import numpy as np
import sys
from . import dispersion as D
B,R,E = D.B,D.R,D.E


def effective(t,action):
    # Nominal time interval .005, in 29 frame distances.
    if action=="regular":
        return np.asarray(t,dtype=float)
    t = np.asarray(t,dtype=float)
    end = float(np.float32(.005))
    dt = float(np.float32(end/29.))
    if action=="rounded":
        x = t*.005/29.
    elif action=="mirror":
        x = np.where(t<15,t*dt,end-(29.-t)*dt)
    elif action=="product":
        x = t*dt
    else:
        raise ValueError(action)
    return x.astype("f4").astype(float)*5800.


def wave(c,k,t):
    r = R.spectrum()[0].reshape(-1)
    f = np.asarray(t)[None,:,None]
    a = (c[:,None,None]*R.N*R.H)**2*r
    b = (.5*R.H)*k[:,None,None]
    w = np.sqrt(np.maximum(a-b*b,1.e-26))
    s = -b+1j*w
    step = 29./2000.
    u = step*s
    rt = np.log1p(u*(1.+u*(.5+u*(1./6.+u/24.))))
    j = np.floor(f/step)
    f0 = f/step-j
    delta = (j*rt-f*s)+np.log1p(f0*np.expm1(rt))
    y = np.exp(s*f)
    change = y*np.expm1(delta)
    def val(h):
        v = np.where(a>0,h.real+b/w*h.imag,0.)
        return v.reshape(len(c),len(t),R.N,R.N)
    # To first order, shifting a frame adds velocity times the shift.
    return val(change),val(y*s)


def derivative(rows,mode,k):
    pos = rows[:,3:3+3*k].reshape(len(rows),k,3)
    c,b = rows[:,12],rows[:,13]
    y,j = E.fast(pos,c,mode,damping=b,get_jac=True,fit_drag=True)
    _,p,q = R.spectrum()
    grid = R.plan(mode)
    times,ix = np.unique(grid[:,2],return_inverse=True)
    nominal = np.r_[27+times,28]
    h,d = wave(c,b,nominal)
    init = q@R.initial(pos,np.ones(pos.shape[:2]))@q.T
    a = R.pixel()@p
    val = a@(init[:,None]*h)@a.T
    dv = a@(init[:,None]*d)@a.T
    def extract(u):
        r = u.copy()
        r[:,-2] -= r[:,-1]
        return r[:,ix,grid[:,0],grid[:,1]]
    cols = [extract(val)]
    for tag in ("rounded","product","mirror"):
        cols.append(extract(dv*(effective(nominal,tag)-nominal)[None,:,None,None]))
    return y,j,np.stack(cols,-1)


def correct(x,rows,mode,k):
    y,j,cols = derivative(rows,mode,k)
    m = j[:,:,:75].swapaxes(1,2)
    n = j[:,:,75:].swapaxes(1,2)
    inv = np.linalg.pinv(m,rcond=1.e-8)
    arg = np.concatenate([(x-y[:,:75])[...,None],cols[:,:75]],2)
    fit = inv@arg
    residual = arg-m@fit
    u = n@fit
    paths = cols[:,75:]-u[:,:,1:]
    y0 = y[:,75:]+u[:,:,0]
    r = residual[...,0]-residual[...,1]
    target = paths[...,0]+y0
    # Compare all three sampling perturbations by exterior residual only.
    dx = residual[...,2:]
    dy = paths[...,1:]
    d = np.concatenate([np.zeros_like(dx[...,:1]),dx],-1)
    a = np.concatenate([np.zeros_like(dy[...,:1]),dy],-1)
    z = np.sum((r[...,None]-d)**2,1)
    index = z.argmin(1)
    best = a[np.arange(len(x)),:,index]
    energy = np.sum(x*x,1).clip(1.e-16)
    sigma2 = energy*1.e-14/75.
    s = -.5*z/sigma2[:,None]
    w = np.exp(np.maximum(s-s.max(1,keepdims=True),-100))
    w /= w.sum(1,keepdims=True)
    ell = dx[...,2]
    eta = np.sum(r*ell,1)/(np.sum(ell**2,1)+sigma2)
    beta = eta.clip(0.,1.25)
    log_gain = np.log((z[:,0]+sigma2)/(z[:,3]+sigma2))
    gaps = np.stack([np.sqrt(z.min(1)/energy),log_gain,index,w[:,3],eta],-1)
    return dict(Uniform=target,Round=target+dy[...,0],Product=target+dy[...,1],
                Mirror=target+dy[...,2],Infer=target+best,Average=target+(a*w[:,None]).sum(2),
                Scale=target+beta[:,None]*dy[...,2],Evidence=gaps)


def fit(x,rows,mode):
    if rows.shape!=(len(x),30) or x.shape!=(len(x),75) or not np.isin(rows[:,2],[2,3]).all():
        raise ValueError("data")
    out = {}
    for k in (2,3):
        idx = np.flatnonzero(rows[:,2]==k)
        for l in range(0,len(idx),8):
            i = idx[l:l+8]
            h = correct(x[i].astype(float),rows[i],mode,k)
            for name,p in h.items():
                if name not in out:
                    out[name] = np.empty((len(x),p.shape[1]))
                out[name][i] = p
    return out


def history(root,work,n):
    from . import legacy
    x,d = legacy.history(work)
    z = d[:n,-1,3:7,3:7].reshape(-1,16).astype(float)
    for m in B.MODES:
        name = "beam_Twelve" if m=="Twelve" else "branch3"
        with np.load(root/(name+".npz"),allow_pickle=False)as p:
            rows = p["rows"][:n]
        y = fit(x[:n,B.geometry(m)[1]],rows,m)
        h = y.pop("Evidence")
        print(m,"selected",np.bincount(h[:,2].astype(int)),"median",np.median(h,0),flush=True)
        for k,v in y.items():
            r = B.rms(v-z)
            q = r/B.rms(z).clip(1.e-12)
            print(m,k,round(1.e6*r.mean()/B.rms(z).mean(),6),
                  *np.round(np.percentile(q,[50,99,100])*1.e6,4),flush=True)


if __name__=="__main__":
    history(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
