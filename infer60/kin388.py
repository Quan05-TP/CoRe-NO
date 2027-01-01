"""Unlabeled measured propagation calibration. Development and synthetic contracts only."""
import sys,time,math
from pathlib import Path
import numpy as np
import torch
from . import array387 as v,acquire386 as a
from .registry import ar,table
from .report69 import archive
ROOT="kin388a"
def fit_delay(d,z,tr):
    # A shared displacement predicts the phase of direct, early, late and matched opposite views.
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    x=v.invert(z,False)
    n=len(tr)
    A=np.column_stack([np.ones(n),d.sites[tr]/d.radius[tr,None]])
    coef=[];quality=[]
    for center in (mid-.01375*a.FS/d.c,mid+.01375*a.FS/d.c):
        grid=np.arange(round(center)-99,round(center)+100)
        data=np.mean(x[:,:,grid]**2,0)
        # Robust, per-sensor background and coarse peaks.
        guess=grid[np.argmax(data,1)]
        weights=np.ones(n)
        for it in range(12):
            u=np.linalg.lstsq(A*weights[:,None],(guess-center)*weights,rcond=None)[0]
            resid=guess-center-A@u
            weights=1./np.sqrt(1.+(resid/(3.+max(0,8-it)*2))**2)
        quality.append(weights.mean()**2)
        coef.append(u[1:])
    move=np.average(coef,axis=0,weights=quality)
    move=move*min(1.,64./(np.linalg.norm(move)+1.e-6))
    return (d.sites/d.radius[:,None])@move
def moving(d,z,kind,base):
    tr,te=a.mask(d.n,kind)
    dt=fit_delay(d,z,tr)
    phase=np.exp(2j*np.pi*np.outer(dt,v.F/a.FS))
    y=z*phase[tr]
    results={k:m@y/phase[te]for k,m in base.items()if k in ("Linear","Common","Matern")}
    return dt,results
def geom(d):
    # Common bank, physical angular order, relation matrix and a low order component.
    w,H=v.geometry(d)
    pitch=np.median(np.diff(d.angle))
    diff=abs(d.angle[:,None]-d.angle)
    keys,ii=np.unique(np.round(diff/pitch,7),return_inverse=True)
    ids=ii.reshape(d.n,d.n)
    q=np.outer(keys*pitch,np.arange(w.shape[1]))
    theta=np.cos(q)
    W=np.arange(w.shape[1])
    widths=(1.+v.F[:,None]/1.e6)**1.22
    boundary=np.exp(-.5*(W[None]/(1.4*widths))**2)
    boundary[:,1:]*=2.
    boundary=boundary/boundary.sum(1,keepdims=True)
    return w,H,theta,ids,boundary
def gpu(x):return torch.as_tensor(x,device="cuda")
def estimated(z,tr,angle,w,H,prior,rad=.015):
    # Debias nonuniform observed aperture by inverting a positive spectral mixing model.
    E=torch.exp(1j*gpu(np.outer(angle[tr],np.arange(w.shape[1]))))
    P=torch.cat([E,E[:,1:].conj()],1)
    y=z/(z.abs().square().mean(1,keepdim=True).sqrt()+1.e-14)
    gram=P.H@P/len(P)
    mix=gram.abs().square()
    obs=(P.H@y/len(P)).abs().square().mean(2)
    q=torch.cat([obs[:,:1],(obs[:,1:w.shape[1]]+obs[:,w.shape[1]:])*.5],1)
    sym=torch.cat([mix[:,:1],(mix[:,1:w.shape[1]]+mix[:,w.shape[1]:])*.5],1)[:w.shape[1]]
    smooth=torch.exp(-.5*((gpu(np.arange(len(y)))[:,None]-gpu(np.arange(len(y)))[None,:])/2.5)**2).double()
    smooth=smooth/smooth.sum(1,keepdim=True)
    q=smooth@q
    scale=gpu(w*.5+prior*.5)
    # Raw receiver noise is represented by a uniform spectral floor in the data.
    est=scale.clone()
    cols=sym.sum(0).clamp_min(1.e-15)
    for _ in range(9):
        est=est*((q/((est@sym.T)+.17/len(P)))@sym/cols)
        est=.975*est+.025*scale
        est/=est.sum(1,keepdim=True)
    return est
def predictors(d,z,kind,bank):
    w,H,theta,ids,bound=bank
    tr,te=a.mask(d.n,kind)
    base=v.base(d,z,kind)
    dt,moves=moving(d,z,kind,base)
    phi=np.exp(2j*np.pi*np.outer(dt,v.F/a.FS))
    fixed=z*phi[tr]
    Y=gpu(fixed.transpose(2,1,0).copy())
    raw=gpu(z.transpose(2,1,0).copy())
    m=estimated(Y,tr,d.angle,w,H,bound)
    H=gpu(H)
    crit=gpu(theta.T)
    n=len(tr)
    def invertkern(y,C,D,P,T,ridge,mode):
        eye=torch.eye(n,device="cuda",dtype=C.dtype)
        A=C+ridge*eye
        solve=lambda x,y:torch.linalg.solve(x,y)
        u=solve(A.to(y.dtype),y)
        proper=D.to(u.dtype)@u
        p=u/(u.norm(dim=1,keepdim=True)+1.e-12)
        r=(p*(P.conj()@p)).sum((1,2))
        w0=r/(r.abs()+1.e-22)
        def block(x,y):
            return torch.cat([torch.cat([x+y.real,y.imag],-1),torch.cat([y.imag,x-y.real],-1)],1)
        def predict(q):
            H1=block(A,P*q[:,None,None])
            D1=block(D,T*q[:,None,None])
            out=D1@solve(H1,torch.cat([y.real,y.imag],1))
            return torch.complex(out[:,:len(te)],out[:,len(te):])
        return proper,predict(.8*w0),predict(.4*w0)
    result={}
    sel=gpu(ids[tr[:,None],tr])
    query=gpu(ids[te[:,None],tr])
    for k,e,y,lam in (("Travel",gpu(w),Y,.27),("Basis",m,Y,.20),("Noise",m,Y,.65),("Plain",estimated(raw,tr,d.angle,w,H,bound),raw,.2)):
        C=e@crit
        P=(e*H)@crit.to(H.dtype)
        parts=[]
        for j in range(0,len(v.F),40):
            sl=slice(j,j+40)
            out=invertkern(y[sl],C[sl][:,sel],C[sl][:,query],P[sl][:,sel],P[sl][:,query],lam,k)
            parts.append(torch.stack(out))
        vals=torch.cat(parts,1).cpu().numpy().transpose(0,3,2,1)
        if k!="Plain":vals=vals/phi[te]
        result.update(dict(zip([k,k+"Phase",k+"Soft"],vals)))
    result.update({"Move"+k:v0 for k,v0 in moves.items()})
    result.update(v.local(d,z,kind))
    return result
def run(root,home,i):
    import time
    t=time.monotonic()
    j=i//4
    d=v.measured(home,j)
    bank=geom(d)
    rows=[]
    for k in range(i%4,12,4):
        obj=a.DEV[k//2];kind=a.MASKS[k%2]
        tr,te=a.mask(d.n,kind)
        z=v.preprocess(d.observed(obj,kind))
        tic=time.monotonic()
        pred=predictors(d,z,kind,bank)
        sec=time.monotonic()-tic
        all0=v.preprocess(d.development(obj))
        assert np.max(abs(z-all0[:,tr]))<1.e-8
        scores=v.metrics(d,z,all0[:,te],pred,tr,te,v.cart(d,48))
        for name,q in scores.items():
            rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=sec,**dict(zip(v.KEYS,q.mean(0)))))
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
                part.append(dict(device=i,layout=kind,method=name,**{k:np.mean([r[k]for r in sub])for k in v.KEYS}))
            tab+=part
            print(i,kind," ".join(f'{r["method"]} {r["wave"]:.4f}/{r["central"]:.4f}'for r in part))
    table(root/"objects.csv",rows)
    table(root/"summary.csv",tab)
    ar.put(root/"sealed.json",dict(lock=v.LOCK,detail=ar.stamp(root/"objects.csv"),summary=ar.stamp(root/"summary.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["objects.csv","summary.csv","sealed.json"],prefix)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":report(root,home,"pack388_")
    else:run(root,home,int(job))
