"""Refine an unresolved excitation while preserving well-supported pulses.

Use known analytic derivatives of each exterior prediction to propose
replacements. A candidate may also add or remove one initial disturbance.
Only the outer residual determines acceptance.
"""
import sys,time
from pathlib import Path
import numpy as np
from . import clocks as C
E,R,B = C.E,C.R,C.B


def consolidated(x,record):
    fits = record["fits"]
    j = np.where(record["valid"],fits[:,:,0],np.inf).argmin(1)
    p = fits[np.arange(len(j)),j].copy()
    # The point estimate and all latent coordinates needed for repair.
    if not (np.isfinite(p).all() and np.all((p[:,2]==2)|(p[:,2]==3))):
        raise ValueError("invalid candidate")
    return p


def replace(x,p,mode,step=2.,widths=(1.8,2.65,3.75,5.,6.1),unseen=False):
    """Propose using the measured direction missing from the active span."""
    k = int(p[2])
    seed = p[3:3+3*k].reshape(k,3)
    c,b = p[12:14]
    z = R.kernels(c,b,R.plan(mode)[:75])
    h = R.gaussian(seed)
    atom = np.einsum("ki,pij,kj->kp",h[:,0],z,h[:,1],optimize=True)
    n = int(round(63./step))+1
    arr = E.dictionary(n,widths)
    obs = E.sample(z,n,widths)
    scale = np.sum(obs**2,axis=1)
    a = obs.T@obs/len(obs)
    w = np.linalg.inv(np.linalg.cholesky(a+np.eye(75)*np.trace(a)*.001/75.)).T
    t = obs@w
    norm = (t*t).sum(1)
    # Refit all other sources afterwards. Use the best replacement
    # for each removed pulse and both latent dimensionalities.
    loss = x-atom.sum(0)
    out = {2:[],3:[]}
    for i in range(k+int(k==2)):
        r = loss+atom[i] if i<k else loss
        keep = np.delete(seed,i,axis=0) if i<k else seed
        score = 2.*(t@(r@w))-norm
        if unseen:
            score = (obs@r)*2.-scale
        j = np.argmax(score)
        proposal = np.concatenate([keep,arr[j:j+1]])
        out[len(proposal)].append(proposal)
        if len(keep)==2 and k>2:
            out[2].append(keep)
    return out


def repair(x,old,mode,steps=17,chunk=6,step=2.,unseen=False):
    table = [replace(a,p,mode,step=step,unseen=unseen)for a,p in zip(x,old)]
    new = old.copy()
    allrows = []
    for k in (2,3):
        idx = np.repeat(np.arange(len(x)),[len(q[k]) for q in table])
        q = np.concatenate([j[k]for j in table])
        results = []
        for i in range(0,len(idx),chunk):
            u = slice(i,i+chunk)
            j = idx[u]
            results.append(E.joint(x[j],q[u],old[j,12],mode,steps=steps,damping=old[j,13],fit_drag=True))
        v,p,e,a = map(np.concatenate,zip(*results))
        e = e/np.sum(x[idx]**2,axis=-1).clip(1.e-12)
        coords = np.zeros((len(p),11))
        coords[:,:3*k] = p[:,:3*k]
        coords[:,9:] = p[:,-2:]
        case = np.column_stack([e,a,np.full(len(p),k),coords,v[:,75:]])
        for j,r in zip(idx,case):
            allrows.append(np.r_[j,r])
            if r[0]<new[j,0]:
                new[j] = r
    return new,np.stack(allrows)


def old_subset(root,mode):
    with np.load(root/f"historical_{mode}.npz",allow_pickle=False)as z:
        p = np.zeros((len(z["vector"]),30))
        p[:,0] = z["mismatch"]
        p[:,2] = z["atoms"]
        p[:,14:] = z["vector"]
        for k in (2,3):
            ii = p[:,2]==k
            p[ii,3:3+3*k] = z[f"params{k}"][ii,:3*k]
            p[ii,12:14] = z[f"params{k}"][ii,-2:]
    with np.load(root/f"clocks_{mode}.npz",allow_pickle=False)as z:
        h = consolidated(None,z)
        j = z["index"]
        w = h[:,0]<p[j,0]
        p[j[w]] = h[w]
    return p


def check(work,root):
    from . import legacy as L
    x,d = L.history(work)
    y = d[:,-1,3:7,3:7].reshape(len(d),16).astype(float)
    for mode in B.MODES:
        z = x[:,B.geometry(mode)[1]].astype(float)
        rows = old_subset(root,mode)
        for i in range(2):
            j = np.flatnonzero(rows[:,0]>1.e-6)
            t = time.perf_counter()
            a,choices = repair(z[j],rows[j],mode,step=2. if i==0 else 1.5,unseen=(i==1))
            rows[j] = a
            print(mode,i,len(j),np.sum(rows[:,0]>1.e-6),
                  B.status(y,rows[:,14:])["gain"],time.perf_counter()-t,flush=True)
            np.savez(root/f"repair_{mode}_{i}.npz",ids=j,rows=rows,fits=choices)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
