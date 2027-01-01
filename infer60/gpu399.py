"""Accelerate H397 via batched SPD solves and verify against independent CPU solves."""
import time,sys,numpy as np,math,torch
from pathlib import Path
from . import acquire386 as a,array387 as v,kin388 as h,mode397 as o,value394 as cal,real396 as m
from .registry import ar,table
from scipy.ndimage import gaussian_filter1d
ROOT="gpu399a"
def solve(g,y):
    l,info=torch.linalg.cholesky_ex(g)
    assert int(info.max())==0
    return torch.cholesky_solve(y,l)
def real(g):
    return torch.as_tensor(np.ascontiguousarray(g),device="cuda")
def synth(x,y):
    return torch.cat([torch.cat([x+y.real,y.imag],2),torch.cat([y.imag,x-y.real],2)],1)
def split(x):
    return torch.cat([x.real,x.imag],2)
def merge(x):
    w=x.shape[2]//2
    return torch.complex(x[:,:,:w],x[:,:,w:])
def metric(d,z,tr,te,bank,ridge=.30):
    y,phase,e,C,P=cal.alignment(d,z,tr,te,bank,"motion")
    _,p,theta,ids,_=bank
    q=ids[te[:,None],tr]
    o=ids[tr[:,None],tr]
    N=len(tr)
    eye=torch.eye(N,device="cuda",dtype=torch.float64)
    A=real(C)[:,real(o)]+eye*ridge
    V=real(y)
    w=merge(solve(A,split(V)))
    u=w/(w.norm(dim=1,keepdim=True)+1.e-14)
    plain=merge(real(C)[:,real(q)]@split(w))
    D=real(np.exp(1j*np.outer(np.arange(e.shape[1]),d.angle[tr])))
    raw=((D@u)*(D.conj()@u)).sum(-1).cpu().numpy()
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

    results={"Proper":plain.cpu().numpy().transpose(2,1,0)/phase}
    def act(w):
        P=real((w*e*p))@real(theta.T.astype(complex))
        vals=[]
        for st in range(0,len(y),96):
            sl=slice(st,st+96)
            H=A[sl]
            B=real(C)[sl][:,real(q)]
            F=synth(H,P[sl][:,real(o)])
            T=synth(B,P[sl][:,real(q)])
            t=T@solve(F,torch.cat([V[sl].real,V[sl].imag],1))
            vals.append(torch.complex(t[:,:len(te)],t[:,len(te):]))
        return torch.cat(vals).cpu().numpy().transpose(2,1,0)/phase
    for name,resp in (("Phase",reference),("Soft",modes),("Fit",alt),("Cone",cone)):
        results[name]=act(.8*resp)
    Y=y.transpose(2,1,0)
    mu=Y.mean(1,keepdims=True)
    dx=(d.angle[te,None]-d.angle[tr])/np.median(np.diff(d.angle))
    K=np.exp(-.5*(dx/4.)**2)
    results["Center"]=mu/phase
    results["Nearby"]=(K@Y+.15*mu)/(K.sum(1)[:,None]+.15)/phase
    return results,report

def run(root,home,i):
    t=time.monotonic()
    rows=[]
    for j in range(2):
        d=v.measured(home,j);bank=h.geom(d)
        for k in range(i,12,4):
            obj=a.DEV[k//2];kind=a.MASKS[k%2]
            tr,te=a.mask(d.n,kind)
            z=v.preprocess(d.observed(obj,kind))
            start=time.monotonic()
            pred,stat=metric(d,z,tr,te,bank)
            dur=time.monotonic()-start
            ref=ar.get(home/o.ROOT/f"r{j*4+i}.json")["rows"]
            gt=v.preprocess(d.development(obj))[:,te]
            scores=v.metrics(d,z,gt,pred,tr,te,v.cart(d,48))
            for name,sc in scores.items():
                orig=next(x for x in ref if (x["method"],x["subject"],x["layout"])==(name,obj,kind))
                delta=max(abs(orig[f]-v0)for f,v0 in zip(v.KEYS,sc.mean(0)))
                assert delta<1.e-6,(j,name,delta)
                rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=dur,delta=delta,**dict(zip(v.KEYS,sc.mean(0)))))
            print(j,obj,kind,round(dur,2),round(time.monotonic()-t,2),flush=True)
        ar.put(root/f"r{i+4*j}.json",dict(rows=[r for r in rows if r["device"]==j]))
    print("end",i,flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":h.report(root,home,"pack399_")
    else:run(root,home,int(job))
