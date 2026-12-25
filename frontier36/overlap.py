"""Controlled comparison of disjoint and reused calibration trajectories.

All compute, architecture, simulated covariates, outcome verification
and test cases match. Only the observations used to estimate the
first-stage covariance differ. Historical labels never select actions.
"""
import torch
import numpy as np
from aperture32 import gaussian as G
from threadpoolctl import threadpool_limits
from relay35 import replay
from . import risk,stream,forward as F,audit

@torch.no_grad()
def run(args,earlier,dest,n=192,device="cuda",models=("Free","Chart","March")):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    Q=F.Q
    with threadpool_limits(1):
        law,cal,val,t,names=stream.calibration(args,device,n)
        data=list(replay.released(args,earlier))
        names,j,u,v,g=audit.risk_pilot.settings(args,"Check",36)
        data.extend([("S"+k,u[j==i],v[j==i])for i,k in enumerate(names)])
        ptr=np.cumsum([0]+[len(a)for _,a,b in data])
        truth=np.concatenate([b for _,a,b in data])[:,F.guard.D.I.CORE].astype(float)
        exterior=np.concatenate([a for _,a,b in data])
        x,_,_,_=F.data(exterior,cal,val,device)
        g=risk.geometry(device)
        m=len(t)
        pool=[]
        for k in ("Layer","path","eddy"):
            with np.load(args[1]/(k+"Study.npz"))as z:
                v=z["values"]
                pool.append(torch.as_tensor(v[::max(len(v)//520,1)].copy(),device=device))
            del v
        cc,xx,cost=F.common(pool,law,cal,x[m:],t,device,True)
        print("physics",cost,flush=True)
        reused=Q.likelihood(cal,t)
        def replace(c,x):
            left,small,other,r=c
            z=Q.catalog.predict(x.double(),reused[0])
            tail=torch.cat([left[-1][:,:21],Q.coupling.read(x,reused[1])],1)
            return ((*left[:-1],tail),z,other,r)
        rc=replace(cc,x[:m])
        rx=replace(xx,x[m:])
        out=[]
        for k in models:
            if k=="Free":q=x.new_zeros(len(x),16)
            else:
                net=next(net for b,net in replay.load(args[0]/audit.model_folder(k),k,3509681)
                         if b=="fixed").to(device)
                q=F.network(net,x,g[3])
            for setting,c,z in (("split",cc,xx),("reuse",rc,rx)):
                style="NoNet"if k=="Free"else "Full"
                lib=Q.library(c,q[:m],cal[1],g,style)
                a,b=Q.action(z,q[m:],lib,g,style)
                p,r,d=F.trust.verify(z,a,b,val[1].index_select(1,g[3]))
                for tag,f in (("Full",a[m:]),("Verify",p),("Robust",r)):
                    pred=f.cpu().numpy().astype(float)
                    assert np.isfinite(pred).all()
                    for i,(key,u,v)in enumerate(data):
                        sel=slice(ptr[i],ptr[i+1])
                        out.append(dict(model=k,setting=setting,action=tag,panel=key,
                                **G.stats(truth[sel],pred[sel])))
                    print(k,setting,tag,*[round(o["skill"],1)
                               for o in out[-len(data):][:15]],flush=True)
            G.save(dest,out)
