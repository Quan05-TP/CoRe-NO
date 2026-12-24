"""Clock and measurement quantization in very well specified systems.

For float archive data, rounding happens at individual pixels and again
on cell averages. Use feasible GLS with an estimated variance for each
measurement. This is not an estimate of unknown physical noise.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import timestamps as T
D,E,R,B = T.D,T.E,T.R,T.B


def quantization(initial,mode,frames):
    g = R.plan(mode)
    _,p,q = R.spectrum()
    u = p@((q@initial@q.T)[:,None]*frames)@p.T
    mat = R.pixel()
    signal = mat@u@mat.T
    def ulp(z):
        return np.ldexp(1.,np.frexp(np.abs(z).clip(1.e-22))[1]-24)
    var = (mat*mat)@(ulp(u)**2)@(mat*mat).T+ulp(signal)**2
    return signal,var/12.


def fitgrid(x,z,j,noise=None):
    mx = j[:,:,:75].swapaxes(1,2)
    my = j[:,:,75:].swapaxes(1,2)
    if noise is None:
        noise = np.ones_like(x)
    r = (x-z[:,:75])/noise
    fit = np.linalg.pinv(mx/noise[...,None],rcond=1.e-9)@r[...,None]
    dx = mx@fit
    score = ((r-dx[...,0]/noise)**2).sum(1)
    y = z[:,75:]+(my@fit)[...,0]
    return y,score,fit[...,0]


def solve(x,rows,mode,k,which="mirror"):
    g = R.plan(mode)
    times,ix = np.unique(g[:,2],return_inverse=True)
    nominal = np.r_[27+times,28]
    frames = T.effective(nominal,which)
    c,b = rows[:,12],rows[:,13]
    pos = rows[:,3:3+3*k].reshape(len(rows),k,3)
    _,j = E.fast(pos,c,mode,damping=b,get_jac=True,fit_drag=True)
    grid = D.evolution(c[:,None],b[:,None],frames[None],2000,True)
    y,var = quantization(R.initial(pos,np.ones(pos.shape[:2])),mode,grid)
    y[:,-2] -= y[:,-1]
    z = y[:,ix,g[:,0],g[:,1]]
    v = var[:,ix[:75],g[:75,0],g[:75,1]]
    amp = np.sqrt(np.mean(x*x,axis=1,keepdims=True))
    out = {}
    for name,level in (("Fine",None),("Noise0",0.),("Noise1",1.e-8),
                       ("Noise4",4.e-8),("Noise8",8.e-8),("Noise20",2.e-7)):
        sig = None if level is None else np.sqrt(v+(amp*level)**2+1.e-30)
        p,r,h = fitgrid(x,z,j,sig)
        out[name] = p
        if name=="Noise4":
            out["Defect"] = r[:,None]
    return out


def batch(x,rows,mode):
    out = {}
    for k in (2,3):
        idx = np.flatnonzero(rows[:,2]==k)
        for l in range(0,len(idx),8):
            i = idx[l:l+8]
            for name,val in solve(x[i].astype(float),rows[i],mode,k).items():
                if name not in out:
                    out[name] = np.full((len(x),val.shape[1]),np.nan)
                out[name][i] = val
    if not out or not all(np.isfinite(v).all()for v in out.values()):
        raise FloatingPointError("grid")
    return out


def history(root,work,n):
    from . import legacy
    x,d = legacy.history(work)
    truth = d[:n,-1,3:7,3:7].reshape(n,16).astype(float)
    for m,name in zip(B.MODES,("beam_Twelve","branch3")):
        with np.load(root/(name+".npz"),allow_pickle=False)as z:
            rows = z["rows"][:n]
        value = x[:n,B.geometry(m)[1]]
        base = T.fit(value,rows,m)
        t = time.process_time()
        q = batch(value,rows,m)
        defect = q.pop("Defect")
        print(m,"defect",np.percentile(defect,[50,95,100]),time.process_time()-t,flush=True)
        for tag,v in {"Infer":base["Infer"],**q}.items():
            score = 1.e6*B.rms(v-truth)/B.rms(truth).mean()
            print(m,tag,round(score.mean(),6),*np.round(np.percentile(score,[50,90,99,100]),4),flush=True)


if __name__=="__main__":
    history(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
