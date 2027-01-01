"""Recover missing views by testing the additional information in reflected paths.
All pseudo-tests remove entire detector histories, including every wavelength.
"""
from pathlib import Path
import math,sys,time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import value394 as cal,acquire386 as a,array387 as v,kin388 as h,paths389 as b
from .registry import ar,table
ROOT="real396a"
def solve(d,z,tr,te,bank,ridge=.27):
    y,phase,e,C,P=cal.alignment(d,z,tr,te,bank,"motion")
    ids=bank[3]
    arange=ids[te[:,None],tr]
    obs=ids[tr[:,None],tr]
    pitch=np.median(np.diff(d.angle))
    bias=np.mean(y,axis=1,keepdims=True)
    x=(d.angle[te,None]-d.angle[tr])/pitch
    K=np.exp(-.5*(x/4.)**2)
    avg=K@y
    den=K.sum(1)[:,None]
    near=(avg+.15*bias)/(den+.15)
    broad=np.broadcast_to(bias,near.shape)
    pred=[]
    for j in range(0,len(y),29):
        sl=slice(j,j+29)
        A=C[sl][:,obs]+np.eye(len(tr))*ridge
        B=C[sl][:,arange]
        R=P[sl][:,obs]
        S=P[sl][:,arange]
        base=y[sl]
        u=np.linalg.solve(A,base)
        p=u/(np.linalg.norm(u,axis=1,keepdims=True)+1.e-14)
        cross=(p*(R.conj()@p)).sum((1,2))
        q=(cross*.8/np.maximum(abs(cross),1.e-28))[:,None,None]
        full=v.synth(A,R*q)
        out=v.synth(B,S*q)@np.linalg.solve(full,np.concatenate([base.real,base.imag],1))
        pred.append(np.stack([B@u,out[:,:len(te)]+1j*out[:,len(te):]]))
    base,phase1=np.concatenate(pred,1)
    arr=[q.transpose(2,1,0)/phase for q in (broad,near,base,phase1)]
    return np.stack(arr)
def geometry(d,tr,te):
    pitch=np.median(np.diff(d.angle))
    diff=np.arccos(np.cos(d.angle[te,None]-d.angle[tr]))
    support=np.exp(-.5*((np.pi-diff)/.255)**2).sum(1)*pitch/(.255*math.sqrt(2.*math.pi))
    closest=diff.min(1)/pitch
    return support,closest

def pseudo(d,z,tr,bank,gap):
    hist=[]
    for quantile in (.25,.75):
        if gap:
            j=np.arange(len(tr))
            valid=abs(j+.5-quantile*len(tr))<.115*len(tr)
        else:
            # Each fold suppresses a quarter of the acquired sites, across the aperture.
            valid=(np.arange(len(tr))%4==int(4*quantile))
        keep=~valid
        assert len(tr[keep])>50
        out=solve(d,z[:,keep],tr[keep],tr[valid],bank)
        sup,dist=geometry(d,tr[keep],tr[valid])
        hist.append((out,z[:,valid],sup,dist))
    return [np.concatenate([u[i] for u in hist],axis=j)for i,j in enumerate((2,1,0,0))]
def crossval(hist,out,sup,dist):
    W,Y,coverage,sep=hist
    _,L,N,F=W.shape
    band=np.digitize(v.F/1.e6,[.50,.75,1.,1.4,2.,2.8,4.,5.8])
    plain=np.empty_like(out[0]);soft=plain.copy();reg=plain.copy()
    gated=plain.copy();contrast=plain.copy()
    for key in np.unique(band):
        ix=band==key
        P=W[...,ix]
        T=Y[...,ix]
        # Color equivariance prevents a single high-energy wavelength dominating.
        scale=(np.mean(abs(T)**2,(1,2),keepdims=True)+1.e-28)**-.5
        A=P*scale
        b=T*scale
        K=A.shape[0]
        g=np.einsum("ilnf,jlnf->nij",A.conj(),A).real/(L*ix.sum())
        h=np.einsum("ilnf,lnf->ni",A.conj(),b).real/(L*ix.sum())
        G,H=g.mean(0),h.mean(0)
        loss=np.diag(G)-2.*H
        p=out[...,ix]
        plain[...,ix]=p[loss.argmin()]
        w=np.linalg.solve(G+.01*np.eye(K),H)
        reg[...,ix]=np.einsum("i,ilnf->lnf",w,p)
        w=np.exp(-(loss-loss.min())/.035)
        soft[...,ix]=np.einsum("i,ilnf->lnf",w/w.sum(),p)
        # Transfer a correction only from similar sub-apertures. Measure the gain
        # from the extra conjugate wave path against the proper prediction.
        r=np.exp(-.5*((sup[:,None]-coverage)/.125)**2
                 -.5*(np.log((dist[:,None]+1.)/(sep+1.))/.9)**2)
        n=r.sum(1)
        H=np.einsum("tn,ni->ti",r,h)
        G=np.einsum("tn,nij->tij",r,g)
        a0=np.clip((sup-.045)/.415,0.,1.)
        # Apply the same prior across devices.
        g0=np.column_stack([.35*(1.-a0),.65*(1.-a0),.17*a0,.83*a0])
        lam=1.+.022*n
        beta=np.linalg.solve(G+lam[:,None,None]*np.eye(K),(H+lam[:,None]*g0)[...,None])[...,0]
        gated[...,ix]=np.einsum("ni,ilnf->lnf",beta,p)
        num=H[:,3]-H[:,2]-G[:,2,3]+G[:,2,2]
        den=G[:,3,3]+G[:,2,2]-2.*G[:,2,3]
        alpha=((num+.15*a0)/(den+.15)).clip(0.,1.25)
        narrow=(1.-alpha[:,None])*p[2]+alpha[:,None]*p[3]
        fallback=.65*p[1]+.35*p[0]
        contrast[...,ix]=a0[:,None]*narrow+(1.-a0[:,None])*fallback
    return dict(CV=plain,Blend=soft,Stack=reg,Adapt=gated,Increment=contrast)
def patch(d,z,kind,bank):
    tr,te=a.mask(d.n,kind)
    isgap=kind=="gap"
    out=solve(d,z,tr,te,bank)
    sup,dist=geometry(d,tr,te)
    hist=pseudo(d,z,tr,bank,isgap)
    modes=crossval(hist,out,sup,dist)
    center,near,base,phase=out
    pol=cal.shifted(d,z,tr)[1][te]
    path=b.timepath(d,z,kind,bank)["Traces"]
    cover,adj,raw,score=cal.scaled(d,z,kind)
    field=center.copy();field[:,cover]=adj
    direct=center.copy();direct[:,cover]=raw
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    x=np.arange(v.Q)-mid
    win=np.clip((345.-abs(x))/93.,0.,1.)
    lam=np.maximum(0.,np.minimum(1.,(1.8e6-v.F)/.8e6))
    tie=(1.-np.clip(1.75*(1.-score),.03,.85))
    angle=(direct*tie+(1.-tie)*field)*lam*.70+path*(1.-.70*lam)
    tr0=v.invert(z*cal.shifted(d,z,tr)[1][tr],False)
    mu=tr0.mean(1,keepdims=True)
    fluct=(tr0-mu)
    ok=np.where(np.diff(tr)==(1 if isgap else 2))[0]
    assert len(ok)>5
    u=fluct[:,ok];vv=fluct[:,ok+1]
    predict=(u*vv).sum()/(np.linalg.norm(u)*np.linalg.norm(vv))
    gain=np.clip((predict-.29)/.5,0.,1.)
    t=lambda p:v.invert(p*pol,False)
    f=lambda p:np.fft.rfft(p,axis=-1)[...,v.USED]/pol
    inner=t(path)
    outer=t(angle*gain+(1.-gain)*field)
    hybrid=f(win*inner+(1.-win)*outer)
    weak=f(win*(.64*inner+.36*t(center))+(1.-win)*outer)
    weight=np.clip((sup[:,None]-.10)/.25,0.,1.)
    geom=weight*phase+(1.-weight)*near
    gap=~cover[:,None]
    result={**modes,"Basis":base,"Reflection":phase,"Geo":geom}
    for name,p in [("Fixed",geom),("NoPhase",weight*base+(1.-weight)*near),*modes.items()]:
        result["Fusion"+name]=np.where(gap,p,hybrid)
    for name,p in (("Weak",weak),("Field",field),("Trace",path),("Classic",angle)):
        result[name]=np.where(gap,modes["Adapt"],p)
    return result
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
        pred=patch(d,z,kind,bank)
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
    if job=="summary":h.report(root,home,"pack396_")
    else:run(root,home,int(job))
