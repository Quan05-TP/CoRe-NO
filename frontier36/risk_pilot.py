"""Estimate action utility only on synthetic calibration, then replay."""
from pathlib import Path
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import source as S,regimes,replay as R,study as T
from aperture32 import gaussian as G
from . import shear,risk

MODELS=("TravelTrim","Transport","March","TravelBig","NoVector","NativeWide")
STYLES=("Bands","Ray","Mean","Axis","Sensors","Cautious","Selective","Positive",
        "Minus","Fixed")


def settings(args,which,n=384):
    a=S.lists(args,which)
    a.extend(regimes.tests(args[0],which))
    a.extend(shear.tests(args[0],which))
    return S.select(a,n)


@torch.no_grad()
def run(args,c30,dest,source="jetslong",models=MODELS,seed=3509749,
        budgets=("fixed",),styles=STYLES,n=384,device="cpu"):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(1):
        names,j,c,d,g=settings(args,"Cal",n)
        assert len(names)==50
        cases=list(R.released(args,c30))
        names,idx,u,v,h=settings(args,"Check",72)
        cases.extend([("S"+name,u[idx==i],v[idx==i])for i,name in enumerate(names)])
        x=np.concatenate([a for k,a,b in cases])
        y=np.concatenate([b for k,a,b in cases])[:,S.D.I.CORE]
        ptr=np.cumsum([0]+[len(a)for k,a,b in cases])
        full=np.concatenate((c,x))
        z=torch.as_tensor(full,device=device,dtype=torch.float64)
        inputs,test=z[:len(c)],z[len(c):]
        target=torch.as_tensor(d,device=device,dtype=torch.float64)
        geo=risk.geometry(device)
        base=risk.strengths(inputs,geo)
        compare=risk.strengths(test,geo)
        rows=[]
        for k in models:
            for budget,net in R.load(args[0]/source,k,seed):
                if budget not in budgets:continue
                m=T.S.read(net.to(device),full,device=device)
                q=torch.as_tensor(m,device=device,dtype=torch.float64)
                cal,p=q[:len(c)],q[len(c):]
                for name in styles:
                    library=risk.library(inputs,cal,target,geo,name,base)
                    a,b=risk.read(test,p,library,name,base=compare)
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    a,b=a.cpu().numpy(),b.cpu().numpy()
                    for i,(key,_,__)in enumerate(cases):
                        sl=slice(ptr[i],ptr[i+1])
                        u=b[sl]
                        rows.append(dict(model=k,budget=budget,style=name,panel=key,
                            prob=u[:,0].mean(),price=u[:,1].mean(),nearest=u[:,2].mean(),
                            radius=u[:,7].mean(),active=(np.abs(a[sl]).sum(-1)>0.).mean(),
                            **G.stats(y[sl],a[sl])))
                    print(k,budget,name,*[round(float(a["skill"]),1)for a in rows[-len(cases):][:15]],flush=True)
                G.save(Path(dest),rows)
