"""Fit the angular dependence of the two-ended propagation phase, subject to aperture support."""
import time,sys,math
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from . import value394 as cal,real396 as m,acquire386 as a,array387 as v,kin388 as h,paths389 as b
from .registry import ar,table
from .report69 import archive
ROOT="mode397a"
def slow(d,z,tr,te,bank,ridge=.30):
    y,phase,e,C,P=cal.alignment(d,z,tr,te,bank,"motion")
    _,p,theta,ids,_=bank
    q=ids[te[:,None],tr]
    o=ids[tr[:,None],tr]
    # Receiver/time normalization is per color, never per test object population.
    fit=[];plain=[]
    for st in range(0,len(y),32):
        sl=slice(st,st+32)
        H=C[sl][:,o]+np.eye(len(tr))*ridge
        w=np.linalg.solve(H,y[sl])
        plain.append(C[sl][:,q]@w)
        fit.append(w/(np.linalg.norm(w,axis=1,keepdims=True)+1.e-14))
    u=np.concatenate(fit)
    # Constant mean angular term is an unknown source/laser response, not evidence for curvature.
    D=np.exp(1j*np.outer(np.arange(e.shape[1]),d.angle[tr]))
    raw=((D@u)*(D.conj()@u)).sum(-1)
    k=2.*np.pi*v.F/d.c
    b=np.arange(e.shape[1])[None,:]/k[:,None]
    normal=k[:,None]*b*b/np.mean(d.radius)
    weights=1.-np.exp(-.5*(b/.0028)**2)
    # The same nuisance motion and low angular prior are used in the null.
    beta=np.arange(-8,9)/40.
    prop=np.exp(-1j*normal[:,:,None]*beta)
    D0=raw*(e*p).conj()
    X=D0*weights
    agree=(X[:,:,None]*prop.conj()).sum(1)
    focus=(abs(agree)/(abs(X).sum(1,keepdims=True)+1.e-18))
    noise=(abs(X)**2).sum(1,keepdims=True)**.5/(abs(X).sum(1,keepdims=True)+1.e-18)
    imp=(focus-noise)
    avg=gaussian_filter1d(imp,12.,axis=0,mode="nearest")
    globalfit=imp.mean(0)
    logw=(.45*avg+.55*globalfit)*30.-.5*(beta/.105)**2
    prob=np.exp(logw-logw.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    which=np.argmax(logw,axis=1)
    mean=prob@beta
    def learn(param,signal):
        xi=((param.conj()*signal).sum(1))
        return param*(xi/abs(xi).clip(1.e-24))[:,None]
    short=(D0[:,:,None]*prop.conj()).sum(1)
    phase_curve=(short/np.maximum(abs(short),1.e-18))
    modes=np.sum(prop*(phase_curve*prob)[:,None,:],2)
    ct=(agree/np.maximum(abs(agree),1.e-18))
    cone=np.sum(prop*(ct*prob)[:,None,:],2)
    reference=learn(np.ones_like(p),D0)
    spike=learn(np.exp(-1j*normal*mean[:,None]),X)
    alt=learn(np.exp(-1j*normal*beta[which,None]),D0)
    speed=learn(np.exp(-1j*normal*beta[globalfit.argmax()]),X)
    report=dict(beta=float(np.mean(mean)),peak=float(beta[globalfit.argmax()]),sharp=float(np.max(globalfit)-globalfit[8]),
                alpha=float(globalfit[8]),spread=float(np.std(mean)))
    results={"Proper":np.concatenate(plain).transpose(2,1,0)/phase}
    def act(w,r):
        # Twice the real covariance convention.
        P=(w*e*p)@theta.T
        vals=[]
        for st in range(0,len(y),32):
            sl=slice(st,st+32)
            H=C[sl][:,o]+np.eye(len(tr))*r
            B=C[sl][:,q]
            F=v.synth(H,P[sl][:,o])
            T=v.synth(B,P[sl][:,q])
            t=T@np.linalg.solve(F,np.concatenate([y[sl].real,y[sl].imag],1))
            vals.append(t[:,:len(te)]+1j*t[:,len(te):])
        return np.concatenate(vals).transpose(2,1,0)/phase
    for name,resp in (("Phase",reference),("Soft",modes),("Fit",alt),("Peak",speed),("Cone",cone),("Mean",spike)):
        results[name]=act(resp*.8,ridge)
    return results,report
def load_neighbors(d,z,kind,bank):
    tr,te=a.mask(d.n,kind)
    near=b.timepath(d,z,kind,bank)
    cover,adj,raw,score=cal.scaled(d,z,kind)
    fixed,phi=cal.shifted(d,z,tr)
    avg=fixed.mean(1,keepdims=True)/phi[te]
    field=avg.copy();field[:,cover]=adj
    direct=avg.copy();direct[:,cover]=raw
    center=near["Traces"]
    tie=(1.-np.clip(1.75*(1.-score),.03,.85))
    weight=np.clip((1.8e6-v.F)/.8e6,0.,1.)
    classic=(direct*tie+(1.-tie)*field)*weight*.70+center*(1.-.70*weight)
    # Identify high-frequency timing stability on the retained angular grid.
    F=fixed-fixed.mean(1,keepdims=True)
    pitch=np.median(np.diff(d.angle))
    ix=np.where(np.diff(d.angle[tr])<(1.3 if kind=="gap"else 2.3)*pitch)[0]
    def corr(y):
        x=y[:,ix]
        w=y[:,ix+1]
        g=(x*w.conj()).real.sum((0,1))
        a0=(abs(x)**2).sum((0,1));a1=(abs(w)**2).sum((0,1))
        return np.sum(g)/max(1.e-28,np.sqrt(a0.sum()*a1.sum()))
    valid=corr(F)
    alpha=np.clip((valid-.34)/.43,0.,1.)
    phase=phi[te]
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    r=np.arange(v.Q)-mid
    taper=np.clip((336.-abs(r))/78.,0.,1.)
    t=lambda x:v.invert(x*phase,False)
    f=lambda x:np.fft.rfft(x,axis=-1)[...,v.USED]/phase
    cross=(1.-alpha)*field+alpha*classic
    # Transport low frequencies throughout. Transfer only well-supported high-band energy.
    lo=np.clip((1.75e6-v.F)/1.1e6,0.,1.)
    xedge=cross*lo+(1.-lo)*center
    hybrid=f(taper*t(xedge)+(1.-taper)*t(cross))
    shrunk=(1.-alpha)*.30
    mix=f(taper*t((1.-shrunk)*xedge+shrunk*avg)+(1.-taper)*t(cross))
    return dict(Motion=field,Local=center,Raw=direct,Simple=classic,Aligned=cross,TwoStage=hybrid,Damped=mix,Nearby=near["Near"],Center=avg),cover,valid
def calib(d,z,kind,bank):
    tr,te=a.mask(d.n,kind)
    pred,stat=slow(d,z,tr,te,bank)
    neigh,cover,valid=load_neighbors(d,z,kind,bank)
    stat["corr"]=float(valid)
    return {**pred,**neigh},stat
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
        pred,aux=calib(d,z,kind,bank)
        sec=time.monotonic()-tic
        all0=v.preprocess(d.development(obj))
        assert np.max(abs(z-all0[:,tr]))<1.e-8
        scores=v.metrics(d,z,all0[:,te],pred,tr,te,v.cart(d,48))
        for name,q in scores.items():
            rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=sec,**aux,**dict(zip(v.KEYS,q.mean(0)))))
        print(j,kind,obj,round(sec,2),round(time.monotonic()-t,1),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":h.report(root,home,"pack397_")
    else:run(root,home,int(job))
