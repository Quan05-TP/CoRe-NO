"""Time-localized alias transport on sparse measured apertures."""
import numpy as np
from pathlib import Path
import sys,time,math
import torch
from . import acquire386 as a,array387 as v,kin388 as h
from .registry import ar,table
ROOT="paths389a"
def kernels(d,z,kind,bank):
    tr,te=a.mask(d.n,kind)
    w,phase,theta,ids,bound=bank
    dt=h.fit_delay(d,z,tr)
    return dt,np.exp(2j*np.pi*np.outer(dt,v.F/a.FS))
def timepath(d,z,kind,bank,width=4):
    # Fit a nearest-neighbor stencil for visible sources at a scale where its
    # angular phase corresponds to that of the prediction task.
    tr,te=a.mask(d.n,kind)
    dt,phase=kernels(d,z,kind,bank)
    y=z*phase[tr]
    T=v.invert(y,False)
    n=len(tr)
    pitch=np.median(np.diff(d.angle))
    gap=np.arange(d.n)
    smooth=np.abs((d.angle[te,None]-d.angle[tr])/pitch)
    weights=np.exp(-.5*(smooth/4.)**2)
    wsum=weights.sum(1)
    center=T.mean(1,keepdims=True)
    near=(weights@T+.15*center)/(wsum[None,:,None]+.15)
    X=T-center
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    size=256
    step=64
    start=round(mid)-640
    starts=np.arange(start,start+1025,step)
    win=np.hanning(size+1)[:-1]**.5
    times=starts[:,None]+np.arange(size)
    # W,N,windows,F
    spec=np.fft.rfft(X[:,:,times]*win,axis=-1)
    spec=spec.transpose(2,3,1,0)
    f=np.fft.rfftfreq(size,1/a.FS)
    # Stencil time order is preserved across the shifts.
    fac=2 if kind=="sparse"else 3
    support=np.array([x for x in range(-2*width+1,2*width,2)])if fac==2 else np.array([-4,-2,-1,1,2,4])
    def valid(a0,off):
        q=a0[:,None]+off
        ok=((q>=0)&(q<d.n)).all(1)
        q=q.clip(0,d.n-1)
        ok&=np.isin(q,tr).all(1)
        ok&=(abs(d.angle[q]-d.angle[a0,None]-pitch*off)<.1*pitch).all(1)
        return a0[ok],q[ok]
    src,ss=valid(tr,support*fac)
    tgt,tt=valid(te,support)
    if fac==3:
        # A single missing site in a dense run is bracketed by observed
        # positions at offsets -4, -2, -1, 1, 2, 4 only for two-out-of-three.
        support=np.array([-5,-4,-2,-1,1,2,4,5])
        src,ss=valid(tr,support*fac)
        tgt,tt=valid(te,support)
    assert len(src)>10 and len(tgt)>15
    def filter_at(which,shrink):
        freq=np.arange(len(f))/(fac if which=="scale"else 1.)
        index=np.rint(freq).astype(int).clip(0,len(f)-1)
        inp=spec[:,index]
        # Predict by a regularized real local stencil using independent wavelengths at the same sites.
        A=inp[:,:,np.searchsorted(tr,ss),:].transpose(0,1,2,4,3).reshape(len(times),len(f),-1,len(support))
        b=inp[:,:,np.searchsorted(tr,src),:].reshape(len(times),len(f),-1,1)
        D=A.conj().swapaxes(-1,-2)
        lhs=(D@A).real
        rhs=(D@b).real
        # Pool neighboring frequencies for stability.
        from scipy.ndimage import gaussian_filter1d
        lhs=gaussian_filter1d(lhs,1.25,axis=1,mode="nearest")
        rhs=gaussian_filter1d(rhs,1.25,axis=1,mode="nearest")
        lam=(lhs.trace(axis1=2,axis2=3)*shrink/len(support)+1.e-27)[:,:,None,None]
        co=np.linalg.solve(lhs+lam*np.eye(len(support)),rhs)[...,0]
        query=spec[:,:,np.searchsorted(tr,tt),:]
        guess=np.einsum("tfl,tfslw->wstf",co,query)
        clips=np.fft.irfft(guess,size,axis=-1)*win
        preds=np.zeros((len(z),len(tgt),v.Q))
        for j,ix in enumerate(times):preds[:,:,ix]+=clips[:,:,j,:]*(2*step/size)
        return preds
    clean=filter_at("scale",.12)
    alt=filter_at("same",.12)
    # Linear filtering with low frequency alignment for the two boundary pulses only.
    c0=np.arange(v.Q)-mid
    dist=abs(abs(c0)-.01375*a.FS/d.c)
    B=np.clip((125.-dist)/64.,0.,1.)
    def combine(x,y):return x*B+y*(1.-B)
    pred={}
    q=np.searchsorted(te,tgt)
    near0=near-center
    for name,data in (("Traces",clean),("Lag",alt),("Surface",combine(clean,alt)),("Selective",combine(clean,.25*alt))):
        r=near0.copy()
        r[:,q,:]=data
        # Shrink the extrapolated component when both flanks are absent.
        r=r*(wsum/(wsum+.07))[None,:,None]
        pred[name]=np.fft.rfft(center+r,axis=-1)[...,v.USED]/phase[te]
    pred["Near"]=np.fft.rfft(near,axis=-1)[...,v.USED]/phase[te]
    return pred
def temporal(d,z,kind,bank,orig):
    # Treat moving shell and remote interior separately. We do not feed any held views to this path.
    tr,te=a.mask(d.n,kind)
    dt,phi=kernels(d,z,kind,bank)
    local=timepath(d,z,kind,bank)
    mid=np.mean(d.radius)*a.FS/d.c-v.SAMPLES[0]
    dist=abs(abs(np.arange(v.Q)-mid)-.01375*a.FS/d.c)
    shell=np.clip((128.-dist)/70.,0.,1.)
    pitch=np.median(np.diff(d.angle))
    dx=(d.angle[te,None]-d.angle[tr])/pitch
    border=np.exp(-.5*(abs(dx).min(1)-1.)**2/1.7**2)[:,None]
    values={}
    T=lambda p:v.invert(p*phi[te],False)
    def restore(x):return np.fft.rfft(x,axis=-1)[...,v.USED]/phi[te]
    reference=T(orig["MoveCommon"])
    plain=T(orig["Scaled"])
    K=T(orig["BasisPhase"]);P=T(orig["Basis"]);Q=T(orig["NoisePhase"])
    low=T(local["Traces"])
    inside=T(local["Lag"])
    for name,ch in (("Combo",K),("WithoutPhase",P),("Stable",Q)):
        corner=border*(.65*plain+.35*low)+(1.-border)*ch
        values[name]=restore(shell*corner+(1.-shell)*(.6*ch+.25*inside+.15*reference))
    values["Band"]=restore(shell*(plain*border+(1.-border)*K)+(1.-shell)*(.45*Q+.55*reference))
    values["NoKernel"]=restore(shell*(plain*border+(1.-border)*reference)+(1.-shell)*(.55*inside+.45*reference))
    return {**local,**values}
def run(root,home,i):
    import time
    t=time.monotonic()
    j=i//4
    d=v.measured(home,j)
    bank=h.geom(d)
    rows=[]
    for k in range(i%4,12,4):
        obj=a.DEV[k//2];kind=a.MASKS[k%2]
        tr,te=a.mask(d.n,kind)
        z=v.preprocess(d.observed(obj,kind))
        tic=time.monotonic()
        orig=h.predictors(d,z,kind,bank)
        pred=temporal(d,z,kind,bank,orig)
        sec=time.monotonic()-tic
        all0=v.preprocess(d.development(obj))
        assert np.max(abs(z-all0[:,tr]))<1.e-8
        scores=v.metrics(d,z,all0[:,te],pred,tr,te,v.cart(d,48))
        for name,q in scores.items():
            rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=sec,**dict(zip(v.KEYS,q.mean(0)))))
        print(j,kind,obj,round(sec,2),round(time.monotonic()-t,1),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":h.report(root,home,"pack389_")
    else:run(root,home,int(job))
