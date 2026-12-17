"""Object and contiguous-region cross-validation of sparse field extensions."""
from time import perf_counter
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .driver_basis import basis
from .continuation import optimize


def atoms(x):
    """A fixed finite feature bank of trend, driver and interaction kernels."""
    p=x[...,1:3]
    axes=np.array([[1,0],[0,1],[1,1],[1,-1]],float)
    f=np.concatenate([p@axes.T*(np.pi*v) for v in (.5,1.,2.,4.)],axis=-1)
    wave=np.concatenate([np.sin(f),np.cos(f)],axis=-1)
    wall=np.exp(-4*(1-np.abs(p)))
    d=x[...,10:16]
    m=x[...,24:]
    coarse=np.concatenate((p,wave[...,:4],wave[...,16:20],wall),axis=-1)
    prod=(coarse[...,None]*d[...,None,:3]).reshape(*p.shape[:-1],-1)
    return (x[...,:1],x[...,:10],x,
            np.concatenate((x[...,:16],wave,wall),axis=-1),
            np.concatenate((x,prod,.5*wave),axis=-1),
            np.concatenate((x[...,0:1],d,m,x[...,8:10],.2*x[...,1:8]),axis=-1))


def folds(q,valid,axis):
    """Region splits shared across all objects. Tied coordinates stay together."""
    t=q[...,axis]
    vals=np.unique(t[valid])
    if len(vals)<2:return []
    cuts=np.unique(np.quantile(t[valid],[1/3,2/3]))
    regions=np.searchsorted(cuts,t,side='right')
    if len(np.unique(regions[valid]))<2:
        regions=(t>vals[0]).astype(int)
    return [(regions==j)&valid for j in np.unique(regions[valid])]


def predict_bank(X,Z,y,w,axis):
    """Leave a group of objects out with/without a common spatial omission.

    Fit transforms once on support covariates. The labels of the held objects
    and labels inside a held band are excluded from each regional refit.
    """
    valid=w>0
    n,l,c=y.shape
    rows=np.arange(n)[:,None]
    ids=np.flatnonzero(valid.ravel())
    obj=(np.broadcast_to(rows,w.shape).ravel()[ids]%4)
    truth=y.reshape(-1,c)[ids]
    weights=w.ravel()[ids]
    bands=folds(X[...,1:3],valid,axis)
    if not bands:bands=folds(X[...,1:3],valid,1-axis)
    if not bands:bands=[valid]
    specs=[]
    for group in np.unique(obj):
        use=obj!=group
        specs.append((0,use,~use))
        for band in bands:
            held=band.ravel()[ids]
            te=held&~use
            tr=use&~held
            if te.any():
                specs.append((1,tr if tr.any() else use,te))
    A=[];B=[];E=[]
    for k,(a,b) in enumerate(zip(atoms(X),atoms(Z))):
        a=a.reshape(-1,a.shape[-1])[ids]
        lambdas=(.01,) if k==0 else (.0005,.025,.5)
        width=a.shape[1]
        penalty=np.eye(width)
        penalty[0,0]=0.
        cv=np.zeros((2,len(lambdas),len(ids),c))
        def fit(mask,query):
            t=a[mask]
            wt=weights[mask]
            gram=(t.T*wt)@t
            rhs=(t.T*wt)@truth[mask]
            # Normalize the regularizer by the training design's energy.
            scale=max(wt.sum(),np.trace(gram)-wt.sum())
            coefs=[cho_solve(cho_factor(gram+lam*scale*penalty,check_finite=False),
                             rhs,check_finite=False) for lam in lambdas]
            out=(query@np.concatenate(coefs,axis=1))
            return np.moveaxis(out.reshape(*query.shape[:-1],len(coefs),c),-2,0)
        for which,tr,te in specs:
            cv[which][:,te]=fit(tr,a[te])
        out=fit(np.ones(len(ids),bool),b)
        for j in range(len(lambdas)):
            A.append(cv[0,j]);B.append(cv[1,j]);E.append(out[j])
    return np.stack(A),np.stack(B),np.stack(E),ids,len(bands)


def combine(P,truth,w,ids,steps):
    n,l,c=truth.shape
    dense=np.zeros((len(P),n*l,c))
    dense[:,ids]=P
    return optimize(dense.reshape(len(P),1,n,l,c),None,truth,w,'stack',steps)


def evaluate(s,z,sites,axis):
    if 'y' in z:raise ValueError('forbidden target labels')
    start=perf_counter()
    X,Z=basis(s,z,sites)
    w=s['w']
    y=np.where(w[...,None]>0,s['y'],0.).astype(float)
    A,B,E,ids,nb=predict_bank(X,Z,y,w,axis)
    common=perf_counter()-start
    response=y.reshape(-1,y.shape[-1])[ids]
    # Validation truth is absent. Equalize the number of Gram builds, solves
    # and steps in the ordinary and region-aware robust control arms.
    for name,frac,reweight in [('joint320',0.,False),('robust',0.,True),
                                ('region',1.,True),('blend',.65,True),
                                ('spatial',.65,True)]:
        start=perf_counter()
        j=4 if name=='spatial' else len(A)
        wt=w.copy()
        count=4 if reweight else 1
        for i in range(count):
            pred=A[:j] if frac==0 else B[:j]
            if 0<frac<1:
                # A single weighted squared loss with two independent
                # held-out predictions, not an average of predictions.
                valid=w>0
                bank=np.zeros((j,2,*y.shape))
                bank[:,0,valid]=A[:j]
                bank[:,1,valid]=B[:j]
                C=optimize(bank.reshape(j,1,2*len(y),*y.shape[1:]),None,
                           np.concatenate((y,y)),np.concatenate(((1-frac)*wt,frac*wt)),
                           'stack',320//count)
            else:
                C=combine(pred,y,wt,ids,320//count)
            if i<count-1:
                loss=np.zeros(len(ids))
                for values,r in ((A,1-frac),(B,frac)):
                    err=response-np.einsum('ksc,kc->sc',values[:j],C)
                    scale=y[w>0].std(0).clip(1.e-7)
                    loss+=r*((err/scale)**2).mean(1)
                mse=np.bincount(ids//w.shape[1],weights=loss*w.ravel()[ids],minlength=len(w))
                wt=w/np.sqrt(mse[:,None]+.05*mse.mean()+1.e-12)
        pred=np.einsum('knpc,kc->npc',E[:j],C)
        elapsed=perf_counter()-start
        yield name,pred,dict(common=common,seconds=common+elapsed,exclusive=elapsed,
                             bands=nb,atoms=j,steps=320)
