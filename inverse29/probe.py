"""Development fits only. No code for target release or closed panels."""
from pathlib import Path
import numpy as np
from . import physics as K
from transport28 import timing as L
from continuum25 import intake as I
from response26 import pilot as B


def simulate(mode,family,n=384,seed=3219):
    rng=np.random.default_rng(seed)
    grid=K.geometry(mode)
    x,y,t=grid.T
    x-=9.5
    y-=9.5
    rows=[]
    for j in range(n):
        if family.startswith("shot"):
            a=rng.uniform(-9.,9.)
            b=rng.uniform(12.,22.)
            if j%2:
                xx,yy=y,x
            else:
                xx,yy=x,y
            depth=yy*(-1)**(j//2)
            speed=rng.uniform(.62,1.5) if family=="shot" else rng.uniform(1.,2.45)
            r=(np.hypot(xx-a,depth+b)-np.hypot(a,b))/speed-t+rng.uniform(-3.,2.)
            phase=rng.uniform(.78,2.25)
            pulse=lambda r:np.exp(-.5*(.51*phase*r)**2)*np.cos(phase*r)
            v=pulse(r)+rng.normal()*.16*pulse(r+3.+.3*xx)
            v+=rng.normal(size=len(v))*rng.uniform(.012,.15)
        elif family.startswith("eddy"):
            d=.055 if family=="eddy" else .55
            u=rng.normal(0,d)
            w=rng.normal(0,d)
            s=0.
            for g in range(14):
                radius=rng.uniform(.1,.4) if g<4 else rng.uniform(.4,1.6)
                a,b=rng.normal(0,radius,2)
                v=u if g<4 else 1.8*u
                s+=rng.normal()/(1.+radius*3.)*np.sin(
                    a*(x-t*v)+b*(y-t*w)+rng.uniform(-4.,4.)+rng.normal()*.24*d*t)
            v=s+rng.normal(size=len(t))*.08*d
        else:
            raise ValueError(family)
        rows.append(v)
    a=np.stack(rows)
    return a[:,:75],a[:,75:91]-a[:,91:]


def empirical(mode,path):
    with np.load(path/"ExperimentReturn129/ResultsH26Development.zip")as f:
        return [f["study_"+k+"_"+mode] for k in I.FAMILIES]


def archive(mode,path):
    dev=path/"CoReNO-H26/dev"
    arc=path/"ExperimentReturn129/ResultsH26Development.zip"
    past=path/"CoReNO-H25/explore/history.npz"
    data=L.sample(Path("../work/h20/historical.npz"),dev/"previous.npz",arc,
                  past,dev/"clock-stress.npz",mode)
    for j,k in enumerate(("shot","shotW","eddy","eddyF")):
        data[k]=simulate(mode,k,n=160,seed=72645+j)
    return data


def signatures(x,matrices):
    import torch
    a=torch.as_tensor(x,dtype=torch.double,device=matrices[0].device)
    a=a-a.mean(1,keepdim=True)
    p,d,r,h,f,ind=matrices
    z=a.index_select(1,ind)
    def score(a,p,d):
        n=a.shape[1]-1
        w=(a@p).view(len(a),-1,n+1)
        return -.5*(d+n*(((a[:,None]*w).sum(2)/n).clamp_min(1.e-32)).log())
    total=score(a,p,d)
    past=score(z,r,h)
    fore=(a@f).view(len(a),-1,16)
    return total,past,fore


def maps(mode,parts,device):
    import torch
    def mat(j):
        v=torch.as_tensor(np.stack([part[j]for part in parts]),device=device)
        if v.ndim>1:
            return v.transpose(0,1).reshape(v.shape[1],-1).contiguous()
        return v
    ind=np.flatnonzero(K.geometry(mode)[:75,2]<0)
    return tuple(mat(j) for j in range(1,6))+(torch.as_tensor(ind,device=device),)


def screen(path,log,mode="Thermal1Now",device="cuda"):
    import torch
    d=archive(mode,path)
    bank=K.study([torch.as_tensor(a)for a in empirical(mode,path)],I.CORE)
    parts=list(K.decompose(mode,bank))
    fam=tuple(q[0][0] for q in parts)
    cuts=[fam.count(f)for f in dict.fromkeys(fam)]
    print(cuts,tuple(dict.fromkeys(fam)),flush=True)
    matrices=maps(mode,parts,device)
    cases={}
    for k,(x,y)in d.items():
        a,b,p=signatures(x,matrices)
        def stat(e,t=.45):
            z=e.split(cuts,1)
            l=torch.cat([torch.logsumexp(t*g,1,keepdim=True)-np.log(g.shape[1])for g in z],1)
            weights=torch.cat([torch.softmax(t*g,1)for g in z],1)
            pred=torch.stack([v.sum(1)for v in (weights[:,:,None]*p).split(cuts,1)],1)
            return l,l.softmax(1),pred
        def metric(pred):
            t=torch.as_tensor(y,device=device,dtype=pred.dtype)
            norm=lambda v:v.square().mean(-1).sqrt().mean(0)
            return (100.*(1.-norm(pred-t[:,None])/norm(t))).cpu().numpy()
        l,w,m=stat(a)
        prev,_,_=stat(b)
        _,u,z=stat(a-.8*b)
        answers=torch.cat((m,(w[:,:,None]*m).sum(1,keepdim=True),(u[:,:,None]*z).sum(1,keepdim=True)),1)
        val=metric(answers)
        print(k,np.round(val,1),np.round(w.mean(0).cpu().numpy(),2),flush=True)
        for name,v in (("truth",y),("obs",x),("e",l),("p",prev),("action",m),("extra",z)):
            cases[k+"_"+name]=v.cpu().numpy() if torch.is_tensor(v) else v
    np.savez(log,**cases)
