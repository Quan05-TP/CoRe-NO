"""One-screen development with radial decisions on held simulations."""
import json,time,sys
from pathlib import Path
import numpy as np
import torch
from ..h20 import stream as S,fit,packets as P,dense,pilots,utility as U
from . import radii as R

ARMS=("Signed-pace-coherent","Weak-pace-coherent","Shuffle-pace-coherent","Joint-pace-coherent",
      "Signed-pace-direct","Weak-pace-direct","Score-pace-direct","Force-pace-direct",
      "Shared-pace-direct","Shuffle-pace-direct")
@torch.no_grad()
def coefficients(m,x,q,device="cuda"):
    x=torch.as_tensor(np.where(q,x,np.nan),dtype=torch.float32,device=device)
    mask=torch.as_tensor(q,dtype=torch.bool,device=device)
    rows=[m.moments(a,b)[:3]for a,b in zip(x.split(128),mask.split(128))]
    h,c,r=[torch.cat(a).double().cpu()for a in zip(*rows)]
    return h,c,r

def choices(data,ratio=1.,delta=0.,top=0.,keep=True):
    h,c,r=data
    c=c*ratio+delta
    if top:c=c+(r>r[:,:1]*top)
    a,g,j=R.step(h,c,r,activate=keep)
    return a.numpy(),g[:,0].numpy(),j.numpy()

def utility(a,y,s):
    return (U.rms(y)-U.rms(a-y))/(.25*s+U.rms(y)+1.e-10)

def tune(data,x,y,q,n):
    s=np.where(q,x,0.)
    s=np.sqrt((np.where(q,x-s.sum(1,keepdims=True)/75,0.)**2).sum(1)/75)
    w=U.weights(n)
    scores=[]
    for r in (.6,.8,1.,1.2,1.4):
        for b in (-.06,-.03,0.,.03,.06):
            a,_,_=choices(data,r,b)
            scores.append((float(np.average(utility(a,y,s),weights=w)),r,b))
    return max(scores)

def evaluate(m,u,n,f,k):
    def split(data):return data[:,:S.N],data[:,S.N:]
    q=P.masks()[k]
    x,y=split(f)
    v,w=split(u[0])
    g=np.cumsum(np.r_[0,n])
    m0=np.broadcast_to(q,v.shape).copy()
    sim=coefficients(m,v,m0)
    best,r,b=tune(sim,v,w,m0,u[1])
    t=coefficients(m,x,np.broadcast_to(q,x.shape).copy())
    group=lambda a:np.array([a[i:j].mean()for i,j in zip(g,g[1:])])
    make=lambda z:(z.round(5)).tolist()
    ref=group(U.rms(y))
    out=dict(tuned=[best,r,b])
    for label,opts in (("raw",()),("cal",(r,b)),("relax",(.65,-.02)),("strict",(1.25,.03))):
        a,gain,idx=choices(t,*opts)
        ok=gain>0
        win=U.rms(y)>U.rms(a-y)
        out[label]=dict(gain=make(100*(1.-group(U.rms(y-a))/ref)),pred=make(100*group(np.maximum(gain,0))/ref),
                        coverage=make(group(ok)),top=make(group((idx==12)&ok)),
                        success=make(group(win)/group(ok).clip(1.e-9)))
    return out

def run(out,dest,seconds,seeds,names):
    dest.mkdir(parents=True,exist_ok=True)
    hist,n=pilots.arrays(out,"historical")
    c=pilots.arrays(out,"design")
    for i,seed in enumerate(seeds):
        for name in names[::-1]if i%2 else names:
            fn=dest/(name+"."+str(seed)+".json")
            if fn.exists():
                if json.loads(fn.read_bytes())["cap"]!=seconds:raise ValueError("cap")
                continue
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            start=time.perf_counter()
            d=dense.Dense(out,R.training)
            m,r=fit.fit(out,seed,name,12,"catalog",200000,patterns=P.masks(),make=R.Rays,
                         criterion=d,cap=seconds,start=start)
            r["layout"]={str(j):evaluate(m,c,n,hist,j)for j in (0,9,2,18,23,55)}
            tmp=fn.with_suffix(".part")
            tmp.write_bytes((json.dumps(r,allow_nan=False)+"\n").encode())
            tmp.replace(fn)
            print(seed,name,r["selected"],r["steps"],np.mean([v["raw"]["gain"]for v in r["layout"].values()],0).round(2),flush=True)
            del m
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),
            [int(j)for j in sys.argv[4].split(",")],sys.argv[5:]or ARMS)
