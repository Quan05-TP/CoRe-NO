"""Independent simulation calibration of conditional decision risk."""
import numpy as np
import torch
from . import utility as U,packets as P,stream as S,boundary_dev as B

def signal(x,q,a,z):
    # Only observable quantities. Include mismatch of forecasts of success.
    raw=np.where(q,x,0.).astype("f8")
    v=np.where(q,raw-raw.sum(1,keepdims=True)/S.BUDGET,0.)
    sd=np.sqrt((v*v).sum(1)/S.BUDGET).clip(1.e-10)
    rate=U.rms(v[:,:8]-v[:,8:16])/sd
    pr=U.rms(a)/sd
    p=[np.log(t.clip(1.e-6))for t in (rate,pr,pr/(rate+1.e-7))]
    k=[z[t]for t in ("probability","event","utility","direct","opt_value","opt")]
    d=a.reshape(-1,4,4)
    grad=np.sqrt((np.square(np.diff(d,axis=1)).mean((1,2))
                 +np.square(np.diff(d,axis=2)).mean((1,2)))*.5)
    w=U.rms(a).clip(1.e-8)
    return np.column_stack(p+k+[np.abs(a.mean(1))/w,grad/w,
        z["probability"]-z["event"],z["utility"]-z["direct"]])

def outcomes(y,a):
    err=U.rms(y)-U.rms(y-a)
    rel=err/U.rms(a).clip(1.e-8)
    return np.column_stack((err>0,rel))

def references(z):
    return np.column_stack([z["probability"],z["utility"]])

def adjust(f,z,m):
    u=m.predict(f)
    p=references(z)+u
    p[:,0]=p[:,0].clip(0,1)
    p[:,1]=p[:,1].clip(-1,1)
    return p

class Calibration:
    def __init__(self,cal,sizes,m,seed=1339,device="cuda",patterns=None):
        if patterns is None:patterns=P.masks()
        q=patterns[np.random.default_rng(seed).integers(0,len(patterns),len(cal))]
        a,z=B.read(m,cal[:,:S.N],q,device)
        f=signal(cal[:,:S.N],q,a,z)
        y=outcomes(cal[:,S.N:],a)
        v=y-references(z)
        weight=U.weights(sizes)
        typ=np.repeat(np.arange(len(sizes)),sizes)
        self.pooled=U.LeastSquares(f,v,weight,.32,48)
        # Deletion refits: diagnose sensitivity to one simulation source.
        self.delete=[]
        for group in np.unique(typ):
            keep=typ!=group
            self.delete.append(U.LeastSquares(f[keep],v[keep],weight[keep],.32,48))
    def apply(self,x,q,a,z):
        f=signal(x,q,a,z)
        p=adjust(f,z,self.pooled)
        ref=np.stack([adjust(f,z,m)for m in self.delete])
        return dict(corrected=p[:,0],mean_cal=p[:,1],low=ref[:,:,1].min(0),
                     p_low=ref[:,:,0].min(0),gap=np.ptp(ref[:,:,1],axis=0))

def evaluate(m,c,raw,n,i,device):
    g=np.cumsum(np.r_[0,n])
    x,y=raw[:,:S.N],raw[:,S.N:]
    q=np.broadcast_to(P.masks()[i],x.shape).copy()
    a,z=B.read(m,x,q,device)
    r=c.apply(x,q,a,z)
    u=outcomes(y,a)
    def avg(w):return np.array([np.mean(w[s:e])for s,e in zip(g,g[1:])])
    def rounded(w):return w.round(5).tolist()
    hold=avg(U.rms(y))
    def item(p,s):
        ok=s>0
        return dict(auc=[B.auc(u[j:k,0],p[j:k])for j,k in zip(g,g[1:])],
            brier=rounded(avg((p-u[:,0])**2)),coverage=rounded(avg(ok)),
            rate=rounded(avg(p)),gain=rounded(100*(1-avg(U.rms(y-ok[:,None]*a))/hold)))
    return dict(raw=rounded(100*(1-avg(U.rms(y-a))/hold)),win=rounded(avg(u[:,0])),
       base=item(z["probability"],z["utility"]),cal=item(r["corrected"],r["mean_cal"]),
       delete=item(r["p_low"],r["low"]))

def test(out,steps,seed,names):
    from . import boundary as M,pilots,fit
    import json
    x,n=pilots.arrays(out,"historical")
    t,r=pilots.arrays(out,"cal")
    for name in names:
        torch.cuda.empty_cache()
        m,v=fit.fit(out,seed,name,12,"catalog",steps,patterns=P.masks(),make=M.Estimate,criterion=M.learn)
        c=Calibration(t,r,m)
        v["layout"]={str(i):evaluate(m,c,x,n,i,"cuda")for i in (0,9,2,18,23,55)}
        print(json.dumps(v),flush=True)
        del m

if __name__=="__main__":
    import sys
    from pathlib import Path
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in map(int,sys.argv[3].split(",")):test(Path(sys.argv[1]),int(sys.argv[2]),seed,sys.argv[4:])
