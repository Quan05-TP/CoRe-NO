"""Development test including off-manifold transformations at fixed targets."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from . import packets as P,fit,stream as S,dev,gauge,pilots

@torch.no_grad()
def report(m,v,n,index,device="cuda"):
    x,y=v[:,:S.N],v[:,S.N:]
    g=np.cumsum(np.r_[0,n])
    q=np.broadcast_to(P.masks()[index],x.shape).copy()
    def avg(t):
        return np.asarray([t[i:j].mean()for i,j in zip(g,g[1:])])
    def rmse(t):return avg(pilots.rms(t))
    r=rmse(y)
    gain=lambda u:(100*(1-rmse(u-y)/r)).round(3).tolist()
    pred=fit.score(m,x,q,device)
    u=(x[:,q[0]].std(1)*12.)[:,None]
    shifted=fit.score(m,x+u,q,device)
    scaled=fit.score(m,x*.25,q,device)*4
    x1=torch.as_tensor(np.where(q,x,np.nan),device=device)
    a,b,p=[z.cpu().numpy()for z in m.components(x1,torch.as_tensor(q,device=device))]
    return dict(base=gain(pred),left=gain(a),right=gain(b),mix=avg(p[:,0]).round(4).tolist(),
            shifted=gain(shifted),errShift=(rmse(shifted-pred)/r).round(6).tolist(),
            errScale=(rmse(scaled-pred)/r).round(6).tolist())

def pilot(out,steps,seed,labels):
    v,n=pilots.arrays(out,"historical")
    val,ns=pilots.arrays(out,"cal")
    for label in labels:
        torch.cuda.empty_cache()
        m,r=fit.fit(out,seed,label,12,"catalog",steps,patterns=P.masks(),make=gauge.Joint)
        r["layout"]={str(i):report(m,v,n,i)for i in (0,9,2,18,23,55)}
        r["simulation"]=report(m,val,ns,0)
        print(json.dumps(r),flush=True)
        del m
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in map(int,sys.argv[3].split(",")):
            pilot(Path(sys.argv[1]),int(sys.argv[2]),seed,sys.argv[4:])
