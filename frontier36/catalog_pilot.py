"""Simulation-only conditional memory and historical calibration checks."""
import time
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import source as S,replay as R,regimes,guard
from aperture32 import gaussian as G
from . import catalog as A,risk_pilot as P


def run(args,c30,dest,device="cpu",n=768):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        names,j,x,y,g=P.settings(args,"Cal",n)
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
        bank=A.fit(tensor(x),tensor(y),torch.as_tensor(j,device=device))
        groups=list(R.released(args,c30))
        names,idx,u,v,h=P.settings(args,"Check",120)
        groups.extend([("S"+name,u[idx==i],v[idx==i])for i,name in enumerate(names)])
        x=np.concatenate([a for k,a,b in groups])
        y=np.concatenate([b for k,a,b in groups])[:,S.D.I.CORE]
        ptr=np.cumsum([0]+[len(a)for k,a,b in groups])
        rows=[]
        for variant,temp in (("Paired",.4),("Paired",.11),("Paired",1.),
                             ("Marginal",.4),("Texture",.4),("Clockless",.4)):
            t=time.perf_counter()
            z=A.predict(tensor(x),bank,temperature=temp,variant=variant)
            print("analysis",variant,temp,round(time.perf_counter()-t,2),flush=True)
            for model,p in zip(("Both","Level","Motion"),z):
                a=p.cpu().numpy()
                assert np.isfinite(a).all()
                for i,(key,_,__)in enumerate(groups):
                    b=slice(ptr[i],ptr[i+1])
                    rows.append(dict(model=model,variant=variant,temp=temp,panel=key,**G.stats(y[b],a[b])))
                print(model,*[round(float(a["skill"]),1)for a in rows[-len(groups):][:15]],flush=True)
        G.save(dest,rows)
