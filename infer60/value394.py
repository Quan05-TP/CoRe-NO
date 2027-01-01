"""Measured-only identification of transferability by frequency and missing angular cone."""
from pathlib import Path
import numpy as np
import math,time,sys
from scipy.ndimage import gaussian_filter1d
from . import array387 as v,acquire386 as a,kin388 as h,paths389 as paths
from .registry import ar,table
ROOT="value394a"
def spectrum(z,tr,angle,w,prior):
    u=np.exp(1j*np.outer(angle[tr],np.arange(w.shape[1])))
    p=np.column_stack([u,u[:,1:].conj()])
    y=z/(np.mean(abs(z)**2,1,keepdims=True)**.5+1.e-14)
    gram=abs(p.conj().T@p/len(p))**2
    raw=(abs(p.conj().T@y/len(p))**2).mean(2)
    def combine(q):
        n=len(w[0])
        return np.column_stack([q[:,0],(q[:,1:n]+q[:,n:])*.5])
    data=combine(raw)
    mix=combine(gram)[:w.shape[1]]
    arr=np.arange(len(z))
    smooth=np.exp(-.5*((arr[:,None]-arr)/2.5)**2)
    data=(smooth/smooth.sum(1,keepdims=True))@data
    scale=w*.5+prior*.5
    est=scale.copy()
    den=mix.sum(0).clip(1.e-15)
    for _ in range(9):
        est*=((data/(est@mix.T+.17/len(p)))@mix/den)
        est=.975*est+.025*scale
        est/=est.sum(1,keepdims=True)
    return est
def shifted(d,z,tr):
    delay=h.fit_delay(d,z,tr)
    phi=np.exp(2j*np.pi*np.outer(delay,v.F/a.FS))
    return z*phi[tr],phi
def alignment(d,z,tr,te,bank,mode):
    w,p,cos,ids,bound=bank
    Y,phi=shifted(d,z,tr)
    if mode=="plain":Y=z;phi=np.ones_like(phi)
    y=Y.transpose(2,1,0)
    e=spectrum(y,tr,d.angle,w,bound)
    return y,phi[te],e,e@cos.T,(e*p)@cos.T
def relation(d,z,tr,te,bank,mode="motion",ridge=.20,boost=False):
    # Damped, normalized widely-linear estimator and its calibration statistic.
    y,phase,e,C,P=alignment(d,z,tr,te,bank,mode)
    ids=bank[3]
    aim=ids[te[:,None],tr]
    obs=ids[tr[:,None],tr]
    proper=[];whole=[];var=[];cg=[]
    n=len(tr)
    for j in range(0,len(y),35):
        sl=slice(j,j+35)
        R=C[sl][:,obs]
        H=R+np.eye(n)*ridge
        G=P[sl][:,obs]
        J=C[sl][:,aim]
        L=P[sl][:,aim]
        v0=y[sl]
        u=np.linalg.solve(H,v0)
        p=u/(np.linalg.norm(u,axis=1,keepdims=True)+1.e-12)
        z1=G.conj()@p
        cross=(p*z1).sum((1,2))
        w0=cross/np.maximum(abs(cross),1.e-27)
        # Marginal reliability in a dimensionless range, no dependence on held sites.
        scale=np.abs(cross)/(np.linalg.norm(p,axis=1)*np.linalg.norm(z1,axis=1)).sum(1).clip(1.e-12)
        q=(w0*(np.clip(2.*scale,.10,.94)if boost else .80))[:,None,None]
        full=v.synth(H,G*q)
        Z=np.concatenate([v0.real,v0.imag],1)
        D=v.synth(J,L*q)
        ux=np.linalg.solve(full,Z)
        t=D@ux
        proper.append(J@u)
        whole.append(t[:,:len(te)]+1j*t[:,len(te):])
        cg.append(scale)
        var.append(np.sum(abs(L)**2,2)/np.sum(abs(P[sl][:,ids[te[:,None],np.arange(d.n)]])**2,2).clip(1.e-12))
    return (*(np.concatenate(q).transpose(2,1,0)/phase for q in [proper,whole]),np.concatenate(cg),np.concatenate(var).T)
def scaled(d,z,kind,fac=None):
    # At a masked pseudo-site interpolate along a stretch factor of 2 or 3.
    tr,te=a.mask(d.n,kind)
    v0,phase=shifted(d,z,tr)
    ang=d.angle;pitch=np.median(np.diff(ang))
    fac=fac or (2 if kind=="sparse"else 3)
    support=np.array([-3,-1,1,3])if fac==2 else np.array([-2,-1,1,2])
    def valid(u,off):
        q=u[:,None]+off
        ok=((q>=0)&(q<d.n)).all(1)
        q=q.clip(0,d.n-1)
        ok&=np.isin(q,tr).all(1)
        ok&=(abs(ang[q]-ang[u,None]-pitch*off)<.1*pitch).all(1)
        return np.where(ok)[0],np.searchsorted(tr,q[ok])
    src,ss=valid(tr,support*fac)
    tgt,tt=valid(te,support)
    assert len(src)>10 and len(tgt)>15
    def estimate(y,bias):
        Y=y.transpose(2,1,0)
        freq=np.maximum(0,np.rint(v.USED/fac).astype(int)-v.USED[0])
        source=Y[freq][:,ss,:].transpose(0,1,3,2)
        identity=Y[freq][:,src,:]
        H=np.einsum("fnsd,fnsr->fndr",source.conj(),source)
        P=np.einsum("fnsd,fns->fnd",source.conj(),identity)
        H=gaussian_filter1d(H,.95,axis=0)
        P=gaussian_filter1d(P,.95,axis=0)
        def fit(A,B):
            reg=(A.trace(axis1=1,axis2=2).real*.015+1.e-28)[:,None,None]
            return np.linalg.solve(A+np.eye(4)*reg,B[...,None])[...,0]
        a1=H.sum(1)
        a2=P.sum(1)
        q=fit(a1,a2)
        D=np.einsum("fnsd,fd->fns",source,q)
        err=np.mean(abs(D-identity)**2,axis=2)
        base=np.mean(abs(identity)**2,axis=2)
        ratio=1.-(err.sum(1)/base.sum(1).clip(1.e-25))
        p=np.einsum("fnsd,fd->snf",Y[:,tt,:].transpose(0,1,3,2),q)
        return p+bias,ratio
    center=v0.mean(1,keepdims=True)
    q,r=estimate(v0-center,center)
    plain,cv=estimate(z,0.)
    cover=np.zeros(len(te),bool);cover[tgt]=True
    return cover,q/phase[te[tgt]],plain,r
def candidates(d,z,kind,bank):
    tr,te=a.mask(d.n,kind)
    Y,phase=shifted(d,z,tr)
    near=paths.timepath(d,z,kind,bank)
    local=near["Traces"]
    avg=Y.mean(1,keepdims=True)/phase[te]
    simple=v.local(d,z,kind)
    proper,phase1,co,vis=relation(d,z,tr,te,bank)
    regular,robust,_,_=relation(d,z,tr,te,bank,ridge=.65,boost=True)
    cover,adj,raw,coh=scaled(d,z,kind)
    field=avg.copy();field[:,cover]=adj
    other=avg.copy();other[:,cover]=raw
    gap=(~cover)[:,None]
    # In the near field the frequency-scaled stencil restores shell waveforms.
    # In the acoustic shadow, estimate the strength of the conjugate relation.
    directivity=(vis*2.)**.5
    value=np.clip(directivity*(.3+2.*co),0.,1.)
    far=(1.-value)*regular+value*phase1
    neighbor=near["Near"]
    far2=.5*far+.5*neighbor
    aperture=np.clip((vis.mean(1)-.16)/.2,0.,1.)[:,None]
    far3=aperture*phase1+(1.-aperture)*(.35*regular+.65*neighbor)
    q=np.clip((1.-coh)*1.75,.03,.85)
    front=np.minimum(1.,np.maximum(0.,(1.8e6-v.F)/.8e6))
    low=(1.-q)*other+q*field
    angle=(.7*low+.3*local)*front+local*(1.-front)
    bank0=dict(Scaled=simple["Scaled"],Near=neighbor,Traces=local,Center=avg,
        Phase=phase1,Proper=proper,Reg=regular,Calibrated=robust,Shift=field,Raw=other)
    for name,u in (("Joint",far3),("NoPhase",regular),("Relation",phase1),("Width",far),("Mixture",far2)):
        bank0[name]=np.where(gap,u,angle)
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    dist=abs(abs(np.arange(v.Q)-mid)-.01375*a.FS/d.c)
    shell=np.clip((115.-dist)/75.,0.,1.)
    def T(p):return v.invert(p*phase[te],False)
    def restore(x):return np.fft.rfft(x,axis=-1)[...,v.USED]/phase[te]
    for name,c in (("Mixed",angle),("Anchor",other),("Residual",field)):
        edge=restore(shell*T(c)+(1.-shell)*T(local))
        bank0[name]=np.where(gap,far3,edge)
    bank0["Hybrid"]=np.where(gap,far3,.5*local+.5*angle)
    bank0["NoTransport"]=np.where(gap,far3,local)
    return bank0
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
        pred=candidates(d,z,kind,bank)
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
    if job=="summary":h.report(root,home,"pack394_")
    else:run(root,home,int(job))
