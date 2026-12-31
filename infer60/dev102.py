"""Assess the nonparametric bank and withheld corners on the opened systems."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import spectrum102 as r,opened80 as o,layout74 as geom
from .registry import table,ar,save
from .design80 import rms,ctr
from reach53.budget import configure


@torch.no_grad()
def run(root,home,slot,total,device):
    t=time.time()
    if device=="cuda":configure()
    else:torch.set_num_threads(2)
    rows=[]
    for j,(n,k,g,h,q,y)in enumerate(o.studies(home,(14,4),device)):
        if (j//2)%total!=slot:continue
        z,w=r.packet(h,q,g,4)
        a=ctr(geom.gather(h,g)[1])
        f=ctr(y)
        a0=o.ratios(z[:,:20],a,True)
        a1=o.ratios(z[:,20:],f,True)
        # Perturb the other histories and other requests independently.
        h1=h[:3].clone()
        q1=q[:3].clone()
        h1[1:]*=-.73
        q1[:,1:]*=2.
        u,v=r.packet(h1,q1,g,3)
        ratio=(u[0,20]-z[0,20]).abs().max()/z[0,20].abs().max().clamp_min(1.e-24)
        assert ratio<.00001
        for l,arm in enumerate(r.NAMES):
            rows.append(dict(panel=n,gap=g,arm=arm,n=len(h),ticks=q.shape[1],
                        proxy=a0[l],error=a1[l],difference=float(ratio)))
        f=root/f"{n}{g}.npz"
        key=save(f,pred=z.cpu().numpy(),diag=w.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(sha=key,labels=r.NAMES))
        print(n,g,*["%.4f"%a1[k]for k in (0,1,2,3,4,6,12,18,22)],r.NAMES[np.argmin(a1)],
              round(min(a1),4),round(time.time()-t,2),flush=True)
    table(root/f"dev{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,home,i,t,dev=sys.argv[1:]
    run(Path(dest),Path(home),int(i),int(t),dev)
