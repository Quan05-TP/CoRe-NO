"""History-only paired development of first and second moment fields."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from . import fit,stream as S,dense,joint as J,pilots,packets as P

def pilot(out,steps,seed,names):
    w,n=pilots.arrays(out,"historical")
    v=w[:,S.N:]
    x=w[:,:S.N]
    g=np.cumsum(np.r_[0,n])
    def avg(t):return np.array([np.mean(t[i:j])for i,j in zip(g,g[1:])])
    err=lambda z:avg(pilots.rms(z-v))
    hold=avg(pilots.rms(v))
    objective=dense.Dense(out,J.risk)
    for name in names:
        torch.cuda.empty_cache()
        m,r=fit.fit(out,seed,name,12,"catalog",steps,patterns=P.masks(),make=J.Moment,
                    criterion=objective)
        r["gain"]={}
        for i in (0,9,2,18,23,55):
            mask=np.broadcast_to(P.masks()[i],x.shape).copy()
            a=fit.score(m,x,mask)
            r["gain"][str(i)]=(100*(1-err(a)/hold)).round(4).tolist()
        print(json.dumps(r),flush=True)
        del m

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in map(int,sys.argv[3].split(",")):
            pilot(Path(sys.argv[1]),int(sys.argv[2]),seed,sys.argv[4:])
