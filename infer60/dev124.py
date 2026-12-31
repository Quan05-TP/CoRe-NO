"""Check long-range phase transfer and the value of signed odd response."""
from pathlib import Path
import numpy as np,torch,time,sys
from . import phase124 as m, opened80 as dev
from .registry import ar,table,save
from .design80 import ctr,rms


@torch.no_grad()
def run(root,home,i,n):
    torch.set_num_threads(1)
    start=time.time()
    rows=[]
    probes=[]
    for j,(name,_,g,h,q,y) in enumerate(dev.studies(home,device="cpu")):
        if j%n!=i:continue
        a,b=m.estimate(h,q,g)
        # Single-request independence, reproducibility under a split, and
        # reversal of all odd quadratures with the entire spectrum fixed.
        h0,q0=h[:3].clone(),q[:3,:1].clone()
        fit=list(m.fit(h0,g))
        fit[-2]=-fit[-2]
        ref,_=m.apply(fit,q0,g)
        p=a[:3,:1].unflatten(2,(-1,4))
        rev=ref.unflatten(2,(-1,4))
        compare=rev[:,:,:,[1,0,2,3]]
        z=(p-compare).abs().amax().item()
        scale=max(1.e-20,float(p.abs().amax()))
        assert z<1.e-6*scale+1.e-12,(name,g,z,scale)
        f=root/f"{name}_{g}.npz"
        stamp=save(f,pred=a.numpy(),diag=b.numpy())
        ar.put(f.with_suffix(".json"),dict(sha=stamp,labels=m.ARMS))
        k=a.unflatten(2,(-1,4))
        target=ctr(y)
        energy=float(rms(target).sum())
        score=dev.ratios(a,y,True)
        for v,label in enumerate(m.ARMS):
            est=a[:,:,v]
            hyp=k[:,:,v//4,3]
            normal=rms(target-hyp)
            rival=rms(target-est)
            diff=est-hyp
            net=(diff*(target-hyp)).sum()
            aligned=net/(diff.square().sum()*(target-hyp).square().sum()).sqrt().clamp_min(1.e-40)
            rows.append(dict(panel=name,gap=g,arm=label,error=score[v],lift=float((normal-rival).sum()/energy),
                       direction=float(aligned),move=float(rms(diff).sum()/energy)))
        probes.append(dict(panel=name,gap=g,peak=z,relative=z/scale,
            **{label:float(b[:,l].mean())for l,label in enumerate(m.INFO)}))
        print(name,g,score[0],score[1],score[3],round(time.time()-start,1),flush=True)
    table(root/f"eval{i}.csv",rows)
    table(root/f"probe{i}.csv",probes)
    print("end",i,len(rows),flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    run(Path(job),Path(path),int(i),int(n))
