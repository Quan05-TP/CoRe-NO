"""Real data access for inference and scoring. Full-channel input is restricted to the scorer and dev objects."""
from pathlib import Path
import math,sys
import numpy as np
from scipy import signal,special
from . import acquire386 as a
from .registry import ar,table,save
from .report69 import archive
LOCK="17920125f0cbe3a027d592035d4c36fd9d1951ebc2b508712da610872d6e5e3a"
ROOT="array387b"
Q=2048
SAMPLES=(256,1792)
FREQ=np.fft.rfftfreq(Q,1./a.FS)
USED=np.where((FREQ>=.3e6)&(FREQ<=7.e6))[0]
F=FREQ[USED]
def measured(home,i):
    p=home/a.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    d=a.Device(home,i)
    assert ar.get(p)["ids"]==d.ids
    return d
def preprocess(y):
    # Identical operator on each history. No channel-wise centering across sites.
    x=y[...,SAMPLES[0]:SAMPLES[1]].astype(float)
    z=(x-x.mean(-1,keepdims=True))*signal.windows.tukey(x.shape[-1],.24)
    return np.fft.rfft(z,n=Q,axis=-1)[...,USED]
def invert(y,derivative=True):
    z=np.zeros((*y.shape[:-1],Q//2+1),complex)
    z[...,USED]=y
    if derivative:z[...,USED]*=1j*F/1.e6
    return np.fft.irfft(z,n=Q,axis=-1)
def cart(d,n=80):
    r=(np.arange(n)+.5)/n*.016-.008
    pts=np.stack(np.meshgrid(r,r,indexing="ij"),-1).reshape(-1,2)
    tau=np.linalg.norm(pts[:,None]-d.sites,axis=-1)*a.FS/d.c-SAMPLES[0]
    assert tau.min()>0 and tau.max()<Q-2
    return tau
def back(d,z,sel,delays=None):
    # Linear interpolation after the same ideal temporal derivative. No training.
    tau=(cart(d)if delays is None else delays)[:,sel]
    lo=tau.astype(int)
    alpha=tau-lo
    base=lo+Q*np.arange(len(sel))
    x=invert(z).reshape(-1,len(sel)*Q)
    assert x.shape[0]==len(z)
    ans=[]
    for u in x:
        ans.append((u[base]*(1.-alpha)+u[base+1]*alpha).sum(1)/d.n)
    return np.stack(ans)
def relative(e,x):
    vec=lambda p:np.linalg.norm(p.reshape(len(p),-1),axis=1)
    den=vec(x)
    assert den.min()>0
    return vec(e)/den
def metrics(d,z,y,pred,train,test,tau):
    ref=back(d,y,test,tau)
    full=ref+back(d,z,train,tau)
    out={}
    for name,p in pred.items():
        assert p.shape==y.shape and np.isfinite(p).all(),(name,p.shape,y.shape)
        err=p-y
        b=back(d,err,test,tau)
        scores=[relative(err,y),relative(b,ref),relative(b,full)]
        for flag in (F<1.5e6,(F>=1.5e6)&(F<3.e6),F>=3.e6):
            scores.append(relative(err[...,flag],y[...,flag]))
        out[name]=np.stack(scores,1)
    return out
KEYS=("wave","central","full","low","mid","high")
def linear(angle,tr,te):
    t=angle[tr]
    j=np.searchsorted(t,angle[te]).clip(1,len(t)-1)
    r=((angle[te]-t[j-1])/(t[j]-t[j-1])).clip(0.,1.)
    E=np.eye(len(tr))
    return (1.-r[:,None])*E[j-1]+r[:,None]*E[j]
def base(d,z,kind):
    from scipy.interpolate import CubicSpline
    tr,te=a.mask(d.n,kind)
    L=linear(d.angle,tr,te)
    cs=CubicSpline(d.angle[tr],np.eye(len(tr)),axis=0,bc_type="natural")
    cubic=cs(np.clip(d.angle[te],*d.angle[tr[[0,-1]]]))
    # Fourier series restricted to the actually acquired aperture.
    v=d.angle
    scale=np.median(np.diff(v))
    q=np.arange(1,len(tr)//2+1)
    A=np.outer(v*2.*math.pi/(v[-1]-v[0]+scale),q)
    U=np.column_stack([np.ones(d.n),np.cos(A),np.sin(A)])
    C=U[te]@np.linalg.solve(U[tr].T@U[tr]+.01*np.eye(U.shape[1]),U[tr].T)
    diff=2.*np.sin(.5*(v[:,None]-v[tr]))/scale
    def kernel(g):
        return np.linalg.solve(g[tr]+.03*np.eye(len(tr)),g[te].T).T
    K=kernel((1.+abs(diff)/2.)*np.exp(-abs(diff)/2.))
    return dict(Zero=np.zeros((len(te),len(tr))),Common=np.ones_like(L)/len(tr),Linear=L,Cubic=cubic,Fourier=C,Matern=K)
def geometry(d,rad=.015):
    # Circular Green response. Same radial and angular scales for both instruments.
    R=np.mean(d.radius)
    k=2.*np.pi*F/d.c
    v=np.arange(math.ceil(k[-1]*rad)+28)
    m=np.outer(k,np.ones_like(v))
    p=special.jv(v,m*rad)
    r=special.jvp(v,m*rad,1)
    # The radius exceeds the source support. Avoid divergent high-order Hankel
    # factors whose products with the Bessel factors have already underflowed.
    active=v<=(m*rad+27.)
    h=special.hankel2(np.where(active,v,0),m*R)
    scale=np.where(active,abs(h)**2,0.)
    # Integrated disk source intensity in an angular mode.
    w=scale*np.maximum((1.-(v/(m*rad))**2)*p*p+r*r,0.)
    w[:,1:]*=2.
    w/=w.sum(1,keepdims=True)
    phase=h/h[:,0:1]
    phase/=abs(phase)
    assert np.isfinite(w).all()and np.isfinite(phase).all()
    return w,phase**2
def covariances(d,w,phase):
    # Direct use of actual angular spacings, including the physical break.
    angle=d.angle
    dx=(angle[:,None]-angle[None,:])
    pitch=np.median(np.diff(angle))
    keys,idx=np.unique(np.round(abs(dx)/pitch,7),return_inverse=True)
    ids=idx.reshape(d.n,d.n)
    A=np.cos(np.outer(keys*pitch,np.arange(w.shape[1])))
    return w@A.T,(w*phase)@A.T,ids
def synth(m,q):
    # Real block covariance, twice the usual convention. m is real, q is the relation matrix.
    return np.concatenate([np.concatenate([m+q.real,q.imag],-1),np.concatenate([q.imag,m-q.real],-1)],-2)
def recover(d,z,kind,bank,ridge=.25):
    tr,te=a.mask(d.n,kind)
    A,B,ids=bank
    train=ids[tr[:,None],tr]
    test=ids[te[:,None],tr]
    out=[]
    for st in range(0,len(F),32):
        sl=slice(st,st+32)
        C=A[sl][:,train]
        D=A[sl][:,test]
        P=B[sl][:,train]
        Q=B[sl][:,test]
        # A common smooth component captures boundary and laser contributions.
        H=C+np.eye(len(tr))*ridge
        Y=z[:,:,sl].transpose(2,1,0)
        base=D@np.linalg.solve(H,Y)
        Z=Y-Y.mean(1,keepdims=True)
        mu=Y.mean(1,keepdims=True)
        u=np.linalg.solve(H,Z)
        B0=D@u
        # Score of the relation parameter at zero in a whitened complex normal model.
        u0=u/(np.linalg.norm(u,axis=1,keepdims=True)+1.e-14)
        cross=np.sum(u0*(P.conj()@u0),axis=(1,2))
        w=cross/np.maximum(abs(cross),1.e-30)
        obs=np.concatenate([Z.real,Z.imag],axis=1)
        A1=synth(H,.83*P*w[:,None,None])
        S=synth(D,.83*Q*w[:,None,None])@np.linalg.solve(A1,obs)
        pa=S[:,:len(te)]+1j*S[:,len(te):]
        out.append(np.stack([base,mu+B0,mu+pa]))
    vals=np.concatenate(out,1).transpose(0,3,2,1)
    return dict(zip(("Green","Centered","Phase"),vals))
def local(d,z,kind):
    # Frequency-scaled prediction error near each interpolated location. Fit using retained sites only.
    tr,te=a.mask(d.n,kind)
    ang=d.angle
    p=np.median(np.diff(ang))
    Y=z.transpose(2,1,0)
    linear0=linear(ang,tr,te)@z
    support=np.array([-3,-1,1,3])
    inds=np.array([j for j in tr if j-6>=0 and j+6<d.n and all(q in set(tr)for q in j+2*support)
                   and np.max(abs(ang[j+2*support]-ang[j]-p*2*support))<p*.15],dtype=int)
    # Use dense retained runs in the gap mask via adjacent acquired triplets when no such centered stencil exists.
    if len(inds)<4:
        support=np.array([-1,1])
        inds=np.array([j for j in tr if j-3>=0 and j+3<d.n and all(q in set(tr)for q in j+3*support)
              and np.max(abs(ang[j+3*support]-ang[j]-p*3*support))<p*.15],dtype=int)
        fac=3
    else:fac=2
    assert len(inds)>2
    check=np.array([q for q,j in enumerate(te)if j+support[0]>=0 and j+support[-1]<d.n and
              all(k in set(tr)for k in j+support)and np.max(abs(ang[j+support]-ang[j]-p*support))<p*.15])
    preds=[]
    for mode in ("same","scale"):
        ix=np.maximum(0,np.rint(USED/(fac if mode=="scale"else 1)).astype(int)-USED[0]).clip(0,len(F)-1)
        src=Y[ix][:,np.searchsorted(tr,inds[:,None]+fac*support)]
        src=src.transpose(0,1,3,2).reshape(len(F),-1,len(support))
        dst=Y[ix][:,np.searchsorted(tr,inds)].reshape(len(F),-1,1)
        L=src.conj().transpose(0,2,1)
        H=L@src
        lam=H.trace(axis1=1,axis2=2).real[:,None,None]*.015+1.e-30
        beta=np.linalg.solve(H+np.eye(len(support))*lam,L@dst)
        query=Y[:,np.searchsorted(tr,te[check,None]+support)]
        pred=np.einsum("fnsw,fsr->wnf",query,beta)
        arr=linear0.copy()
        arr[:,check,:]=pred
        preds.append(arr)
    return dict(History=preds[0],Scaled=preds[1])
def first(d,z,kind,bank):
    out={k:b@z for k,b in base(d,z,kind).items()}
    out.update(local(d,z,kind))
    out.update(recover(d,z,kind,bank))
    return out
def run(root,home,i):
    import time
    t=time.monotonic()
    j=i//4
    d=measured(home,j)
    bank=covariances(d,*geometry(d))
    rows=[]
    for k in range(i%4,12,4):
        obj=a.DEV[k//2];kind=a.MASKS[k%2]
        tr,te=a.mask(d.n,kind)
        z=preprocess(d.observed(obj,kind))
        tic=time.monotonic()
        pred=first(d,z,kind,bank)
        sec=time.monotonic()-tic
        all0=preprocess(d.development(obj))
        assert np.max(abs(z-all0[:,tr]))<1.e-8
        scores=metrics(d,z,all0[:,te],pred,tr,te,cart(d,48))
        for name,q in scores.items():
            rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=sec,**dict(zip(KEYS,q.mean(0)))))
        print(j,kind,obj,round(sec,2),round(time.monotonic()-t,1),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,flush=True)
def report(root,home,prefix):
    rows=[row for i in range(8)for row in ar.get(root/f"r{i}.json")["rows"]]
    methods=sorted(set(r["method"]for r in rows))
    assert len(rows)==len(methods)*24
    tab=[]
    for i in range(2):
        for kind in a.MASKS:
            part=[]
            for name in methods:
                sub=[r for r in rows if (r["device"],r["layout"],r["method"])==(i,kind,name)]
                assert len(sub)==6
                part.append(dict(device=i,layout=kind,method=name,**{k:np.mean([r[k]for r in sub])for k in KEYS}))
            tab+=part
            print(i,kind," ".join(f'{r["method"]} {r["wave"]:.4f}/{r["central"]:.4f}'for r in part))
    table(root/"objects.csv",rows)
    table(root/"summary.csv",tab)
    ar.put(root/"sealed.json",dict(lock=LOCK,detail=ar.stamp(root/"objects.csv"),summary=ar.stamp(root/"summary.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["objects.csv","summary.csv","sealed.json"],prefix)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":report(root,home,"pack387_")
    else:run(root,home,int(job))
