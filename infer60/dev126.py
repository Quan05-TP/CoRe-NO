"""Displacement, drift and calibration on the opened panels."""
from pathlib import Path
import numpy as np,torch,time,sys
from . import mom126 as m, opened80 as dev, controls85 as c
from .registry import ar,table,save
from .design80 import ctr,rms,unit


@torch.no_grad()
def run(root,home,i,n):
    torch.set_num_threads(1)
    start=time.time()
    rows=[]
    probes=[]
    for j,(name,_,g,h,q,y) in enumerate(dev.studies(home,device="cpu")):
        if j%n!=i:continue
        a,b=m.run(h,q,g)
        ref,_=m.estimate(h[:3],q[:3,:1],g)
        p=a[:3,:1]
        z=(p-ref).abs().amax().item()
        scale=max(1.e-20,float(p.abs().amax()))
        assert z<1.e-6*scale+1.e-12,(name,g,z,scale)
        f=root/f"{name}_{g}.npz"
        stamp=save(f,pred=a.numpy(),diag=b.numpy())
        ar.put(f.with_suffix(".json"),dict(sha=stamp,labels=m.ARMS))
        k=a.unflatten(2,(-1,len(m.INPUTS)))
        target=ctr(y)
        energy=float(rms(target).sum())
        score=dev.ratios(a,y,True)
        for v,label in enumerate(m.ARMS):
            est=a[:,:,v]
            hyp=k[:,:,v//len(m.INPUTS),0]
            normal=rms(target-hyp)
            rival=rms(target-est)
            diff=est-hyp
            net=(diff*(target-hyp)).sum()
            aligned=net/(diff.square().sum()*(target-hyp).square().sum()).sqrt().clamp_min(1.e-40)
            rows.append(dict(panel=name,gap=g,arm=label,error=score[v],lift=float((normal-rival).sum()/energy),
                       direction=float(aligned),move=float(rms(diff).sum()/energy)))
        x,s=m.gen.packet(q,g)
        u,w=m.gen.packet(c.history(h,q,g)[:,:20],g)
        v=rms(target)
        def ratio(a,b):return (rms(ctr(a))/rms(ctr(b))).clamp(0.,5000)
        def mean(t):return float((v*t).sum()/v.sum())
        def corr(b,u):return (unit(ctr(b))*unit(ctr(u))).mean(-1)
        lag=q[...,9:18].double()-q[...,:9].double()
        ratio0=rms(ctr(s))/rms(ctr(w)).mean(1,True)
        probes.append(dict(panel=name,gap=g,peak=z,relative=z/scale,
            current=mean(ratio(s,x)),history=mean(ratio(w,u).mean(1,True)),power=mean(ratio0),
            lag=mean(corr(s[...,:9],lag)),coupling=mean(corr(s,x)),
            **{label:float(b[:,l].mean())for l,label in enumerate(m.SIGNALS)}))
        print(name,g,score[0],score[1],score[16],round(time.time()-start,1),flush=True)
    table(root/f"eval{i}.csv",rows)
    table(root/f"probe{i}.csv",probes)
    print("end",i,len(rows),flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    run(Path(job),Path(path),int(i),int(n))
