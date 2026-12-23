"""History-only assessment of one-shot release decisions."""
from pathlib import Path
import sys,json
import torch
import numpy as np
from scipy.stats import rankdata
from . import stream as S,packets as P,fit,pilots,boundary as B

def auc(t,p):
    u=t.astype(bool)
    a=u.sum()
    b=len(t)-a
    if not a*b:return None
    return round(float((rankdata(p)[u].sum()-a*(a+1)/2)/(a*b)),4)

@torch.no_grad()
def read(model,x,q,device):
    z=torch.as_tensor(np.where(q,x,np.nan),device=device)
    m=torch.as_tensor(q,device=device)
    y=[]
    reports=[]
    for u,v in zip(z.split(256),m.split(256)):
        pred,f=model.statistics(u,v)
        y.append(pred)
        reports.append(model.bound.actions(f))
    return (torch.cat(y).cpu().numpy(),
            {k:torch.cat([p[k]for p in reports]).cpu().numpy()for k in reports[0]})

def factors(r):
    return dict(raw=np.ones_like(r["opt"]),soft=r["opt"],mean=r["utility"]>0,
             freq=r["probability"]>.5,direct=r["direct"]>0,event=r["event"]>.5,
             high=r["probability"]>.65,
             cut=np.where(r["probability"]>.5,r["opt"],0.))

def report(m,w,n,index,device="cuda"):
    x,y=w[:,:S.N],w[:,S.N:]
    g=np.cumsum(np.r_[0,n])
    q=np.broadcast_to(P.masks()[index],x.shape).copy()
    a,z=read(m,x,q,device)
    def data(t):return [t[i:j]for i,j in zip(g,g[1:])]
    def avg(t):return np.array([float(v.mean())for v in data(t)])
    def rms(t):return np.sqrt(np.mean(t*t,axis=1))
    def err(p):return avg(rms(p-y))
    r=avg(rms(y))
    gain=lambda p:(100*(1-err(p)/r)).round(4).tolist()
    action=factors(z)
    label=rms(y)>rms(a-y)
    s=rms(a)/np.maximum(x[:,q[0]].std(1),1.e-8)
    scores={**{k:z[k]for k in ("utility","probability","direct","event")},"power":s}
    return dict(gain={k:gain(a*t[:,None])for k,t in action.items()},
            coverage={k:avg(t>0).round(4).tolist()for k,t in action.items()},
            auc={k:[auc(u,v)for u,v in zip(data(label),data(t))]for k,t in scores.items()},
            base=avg(label).round(4).tolist(),avg_probability=avg(z["probability"]).round(4).tolist(),
            brier=avg((z["probability"]-label)**2).round(4).tolist())

def pilot(out,steps,seed,labels):
    v,n=pilots.arrays(out,"historical")
    cal,s=pilots.arrays(out,"cal")
    for name in labels:
        torch.cuda.empty_cache()
        m,r=fit.fit(out,seed,name,12,"catalog",steps,patterns=P.masks(),make=B.Estimate,criterion=B.learn)
        r["layout"]={str(i):report(m,v,n,i)for i in (0,9,2,18,23,55)}
        r["sim"]=report(m,cal,s,0)
        print(json.dumps(r),flush=True)
        del m

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in map(int,sys.argv[3].split(",")):
            pilot(Path(sys.argv[1]),int(sys.argv[2]),seed,sys.argv[4:])
