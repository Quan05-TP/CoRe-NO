"""Signed propagation discrepancy after removing the effect of refitting.

Probe a one-step numerical phase perturbation in a separable wave law.
Each trajectory can use only its observed 75 numbers. Historical data
in the diagnostic below have already been consumed for development.
"""
from pathlib import Path
import numpy as np
from . import resonance as R, excitation as E
B = R.B


def evolution(c,k,t,steps=800,interpolate=False):
    # Stability polynomial evaluated on each modal exponent. Include
    # the zero mode by its limiting constant value. Damping is in frame units.
    c,k = np.broadcast_arrays(c,k)
    a = (c[...,None,None]*R.N*R.H)**2*R.spectrum()[0]
    b = (.5*R.H)*k[...,None,None]
    w = np.sqrt(np.maximum(a-b*b,1.e-26))
    if np.any((a>0)&(a<=b*b)):
        raise ValueError("oscillatory approximation")
    root = -b+1j*w
    dt = 29./steps
    u = dt*root
    r = np.log1p(u*(1.+u*(.5+u*(1./6.+u/24.))))
    f = np.asarray(t)[...,None,None]/dt
    if interpolate:
        j = np.floor(f)
        v = np.exp(j*r)*(1.+(f-j)*np.expm1(r))
    else:
        v = np.exp(f*r)
    return np.where(a>0,v.real+b/w*v.imag,1.)


def comparison(work,root,indices):
    import h5py
    from . import legacy
    t = np.arange(30)
    rows = []
    with h5py.File(root/"legacy-cache"/"h21"/"raw"/"damped.h5","r")as f:
        g = f["test"]
        _,p,q = R.spectrum()
        for j in indices:
            c,k = float(g["c"][j]),float(g["k"][j])
            v = g["states"][j,0].transpose(2,0,1).astype(float)
            u = q@v[0]@q.T
            def err(mat):
                return np.linalg.norm(p@(u*mat)@p.T-v)/np.linalg.norm(v)
            line = [err(R.oscillator(c,k,t))]
            for interp in (False,True):
                line += [err(evolution(c,k,t,s,interp))for s in (400,799,800,801,1600,1973,2000,2001,2029,2400)]
            rows.append(line)
    a = np.array(rows)
    print("mean",np.mean(a,0))
    print("median",np.median(a,0))
    print("worst",np.max(a,0))
    print("wins",np.bincount(a.argmin(1),minlength=a.shape[1]),flush=True)


def position(u):
    # Archive hypothesis. A 2000-step uniform grid is resampled to 30
    # outputs. Time stamps can be float32 even when states are doubles.
    return np.asarray(u,dtype=float)*2000./29.


def table(c,k,frames):
    # An exact continuously propagated solution at retained substeps
    # would still have interpolation distortion, even with no RK error.
    # This method evaluates only the *difference* from ideal propagation.
    r = R.spectrum()[0].reshape(-1)
    t = np.asarray(frames)[None,:,None]
    a = (c[:,None,None]*R.N*R.H)**2*r
    b = (.5*R.H)*k[:,None,None]
    w = np.sqrt(np.maximum(a-b*b,1.e-26))
    s = -b+1j*w
    dt = 29./2000.
    u = dt*s
    f = position(t)
    j = np.floor(f)
    r0 = np.log1p(u*(1.+u*(.5+u*(1./6.+u/24.))))
    # Subtract solutions using expm1 to retain small phase differences.
    h = np.exp(s*t)*np.expm1(j*r0-t*s+np.log1p((f-j)*np.expm1(r0)))
    v = np.where(a>0,h.real+b/w*h.imag,0.)
    return v.reshape(len(c),len(frames),R.N,R.N)


def signal(rows,mode,k):
    pos = rows[:,3:3+3*k].reshape(len(rows),k,3)
    c,b = rows[:,12],rows[:,13]
    y,j = E.fast(pos,c,mode,damping=b,get_jac=True,fit_drag=True)
    _,p,q = R.spectrum()
    grid = R.plan(mode)
    times,ix = np.unique(grid[:,2],return_inverse=True)
    h = table(c,b,np.r_[27+times,28])
    h[:,-2] -= h[:,-1]
    init = q@R.initial(pos,np.ones(pos.shape[:2]))@q.T
    A = R.pixel()@p
    u = A@(init[:,None]*h[:,:-1])@A.T
    w = u[:,ix,grid[:,0],grid[:,1]]
    return y,j,w


def partial(rows,x,mode,k):
    # Project the sampled-clock difference away from fitted nuisance
    # directions. The remainder is distinguishable from a source refit.
    y,j,q = signal(rows,mode,k)
    u,v = j[:,:,:75],j[:,:,75:]
    d = x-y[:,:75]
    fit = np.linalg.pinv(u.swapaxes(1,2),rcond=1.e-8)
    # Nuisance projection for both the data defect and clock perturbation.
    b = np.stack([d,q[:,:75]],axis=2)
    z = fit@b
    residual = b-u.swapaxes(1,2)@z
    hidden = v.swapaxes(1,2)@z
    orth = q[:,75:]-hidden[...,1]
    initial = y[:,75:]+hidden[...,0]
    a,h = residual[...,0],residual[...,1]
    u0 = np.linalg.norm(x,axis=1)
    theta = (a*h).sum(1)/((h*h).sum(1)+(u0*2.e-7)**2+1.e-28)
    return dict(initial=initial,orth=orth,naive=q[:,75:],theta=theta,
                fraction=(h*h).sum(1)/(q[:,:75]**2).sum(1).clip(1.e-30),
                agreement=(h*a).sum(1)/(np.linalg.norm(h,axis=1)*np.linalg.norm(a,axis=1)).clip(1.e-30))


def orthogonal(x,mode,rows):
    out = {}
    if x.shape!=(len(rows),75)or not np.isin(rows[:,2],[2,3]).all():
        raise ValueError("input")
    for k in (2,3):
        idx = np.flatnonzero(rows[:,2]==k)
        for l in range(0,len(idx),8):
            i = idx[l:l+8]
            w = partial(rows[i],x[i].astype(float),mode,k)
            for key,v in w.items():
                if key not in out:
                    out[key] = np.empty((len(x),*v.shape[1:]))
                out[key][i] = v
    return out


def results(x,mode,rows):
    a = orthogonal(x,mode,rows)
    y = a["initial"]
    d = a["orth"]
    s = a["theta"]
    return dict(Original=rows[:,14:],Refit=y,Raw=y+a["naive"],Clock=y+d,
                Learned=y+s[:,None].clip(0.,1.3)*d),a


def history(root,work):
    from . import legacy
    x,d = legacy.history(work)
    z = d[:,-1,3:7,3:7].reshape(len(x),16).astype(float)
    for m in B.MODES:
        name = "beam_Twelve" if m=="Twelve" else "branch3"
        with np.load(root/(name+".npz"),allow_pickle=False)as p:
            rows = p["rows"]
        answers,a = results(x[:,B.geometry(m)[1]],m,rows)
        print(m,{k:np.round(np.percentile(a[k],[5,50,95]),4).tolist()for k in ("theta","agreement","fraction")})
        for k,v in answers.items():
            r = B.rms(v-z)
            q = r/B.rms(z).clip(1.e-12)
            print(m,k,round(r.mean()/B.rms(z).mean(),9),*np.round(np.percentile(q,[50,99,100]),8),flush=True)


if __name__=="__main__":
    import sys
    if len(sys.argv)==3:
        history(Path(sys.argv[2]),Path(sys.argv[1]))
    else:
        comparison(Path(sys.argv[1]),Path(sys.argv[2]),range(0,1200,int(sys.argv[3])))
