"""Holdout diagnostics for signed propagation, coherence and nested transport.

A common, positive scale uses the 16 pilot readings. No hidden-dependent
weight enters the forecasts. Report field power with fixed orientation and
the error of a source-referenced signed response next to each invariant.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from . import tournament as T,outcomes as P,paired_risk as R,run as U,compare as B,select as D,recover
from ..h20 import measure as M,joint as J
from ..h21 import shell

def scale(pilot):
    if pilot.shape[1]!=16:raise ValueError("pilot")
    a=pilot.astype("f8")
    b=R.rms(a[:,:8]-a[:,8:])
    return (b+.005*a.std(1)).clip(1.e-12)[:,None]

def phase(f):
    x=f.reshape(-1,5,10,10)
    t=x[:,1:]
    v=.5*((t[:,0]-t[:,2])+1j*(t[:,3]-t[:,1]))
    # Two exterior stations per oriented side. Tangential indices
    # (8,11) or (9,10) map to (3,6) or (4,5) on the central patch.
    q=np.stack([v[:,[3,6],:5],v[:,[3,6],::-1][:,:,:5],
         v[:,:5,[4,5]].transpose(0,2,1),v[:,::-1,[4,5]].transpose(0,2,1)[:,:,:5]],1)
    return q.reshape(len(f),8,5)

def coherence(a,b):
    # Prediction and truth have the same phase convention. A sign flip of a
    # field rotates it by pi here, whereas its Gram matrix stays unchanged.
    aa=np.sum(np.abs(a)**2)
    bb=np.sum(np.abs(b)**2)
    ab=np.sum(a*b.conj())
    den=np.sqrt(aa*bb)
    return dict(energy=aa/max(bb,1.e-35),skill=(2*ab.real-aa)/max(bb,1.e-35),
            corr_real=ab.real/max(den,1.e-35),corr_imag=ab.imag/max(den,1.e-35),
            angle=float(np.angle(ab))if abs(ab)>1.e-35 else "")

def quadrature(pilot,f,truth):
    # Condition the evaluation on pilot innovations. This is a weighted
    # prediction test, not evidence of a causal path. Missing pilot history
    # cannot provide an independent complex source deconvolution.
    ref=(pilot[:,:8]-pilot[:,8:])/scale(pilot)
    a,b=phase(f),phase(truth)
    rows=[]
    for j in range(5):
        for source,w in (("unit",1.),("innovation",ref)):
            rows.append(dict(kind=source,depth=j+1,**coherence(w*a[...,j],w*b[...,j])))
    return rows

def nest(f,t):
    u,v,y=shell.geometry()
    f=f.reshape(len(f),5,100)
    t=t.reshape(len(t),5,100)
    rows={}
    for k,m in (("area",y),("orthogonal",u)):
        p,q=f@m.T,t@m.T
        for j,n in enumerate([10,8,6,4]):
            rows[k+str(n)]=M.contrast(p[:,-1,j],q[:,-1,j])
            rows[k+str(n)+"_five"]=M.contrast(p[:,:,j],q[:,:,j])
        if k=="area":
            a=f[:,-1].reshape(-1,10,10)[:,3:7,3:7].reshape(-1,16)-p[:,-1,3:]
            b=t[:,-1].reshape(-1,10,10)[:,3:7,3:7].reshape(-1,16)-q[:,-1,3:]
            rows["texture"]=M.contrast(a,b)
    return rows

def cproduct(f,truth,amp):
    # Mirror the H20 diagnostics, then include the other 5 depth pairs
    # and the imaginary component separately to detect phase reversal.
    q=M.test(f,truth,amp)
    a,_=M.moments(truth,amp)
    for k,b in (("product",f[:,:1]),("second",f)):
        u,_=M.moments(b,amp)
        for i in range(4):
            for j in range(i+1,5):
                key=k+f"_depth{i+1}to{j+1}"
                q[key]=M.contrast(u[:,:,i,j],a[:,:,i,j])
                q[key+"_imag"]=M.contrast(u[:,:,i,j,1],a[:,:,i,j,1])
    return q

def score(root,pin,out,work):
    torch.set_num_threads(1)
    X,Y,groups,choice,g,names=T.evidence(root,pin,out,work)
    pilots=X[:,:16].astype(float)
    weights=scale(pilots)
    features=[]
    temporal=[]
    for a in U.FIELDS:
        for seed in B.SEEDS:
            d=recover.arrays(root,a,seed,choice,["fields","pred"])
            pred=d["fields"]
            np.testing.assert_allclose(pred[:,0,P.CENTER],d["pred"],rtol=5.e-4,atol=2.e-5)
            for k,q in groups.items():
                base=dict(arm=a,seed=seed,panel=k)
                j=q.ravel()
                f,t=pred[j],Y[j]
                results=cproduct(f,t,weights[j])
                results.update(nest(f[:,0],t))
                features.extend(dict(**base,measure=l,**r)for l,r in results.items())
                angles=quadrature(pilots[j],f[:,0],t)
                temporal.extend(dict(**base,**r)for r in angles)
        print(a,len(features),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    T.table(out/"moments.csv",features)
    T.table(out/"signed.csv",temporal)

if __name__=="__main__":score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
