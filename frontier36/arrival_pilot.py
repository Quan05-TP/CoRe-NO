"""Sensor-only dictionary on synthetic controls and previously published outcomes."""
from pathlib import Path
import numpy as np
import torch
from aperture32 import gaussian as G
from relay35 import source as S, replay as R, regimes
from . import arrival as A


def pilot(args,root,out,size=16384,device="cpu",temps=(.4,),simulation=True):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    bank=A.build(size,device)
    take=S.D.I.CORE
    rows=[]
    groups=list(R.released(args,root))
    if simulation:
        names,idx,x,y,g=S.select(S.lists(args,"Check")+list(regimes.tests(args[0],"Check")),240)
        groups.extend((k,x[idx==i],y[idx==i]) for i,k in enumerate(names))
    for temperature in temps:
        for n,x,y in groups:
            pred,back,aux=A.predict(x,bank,temperature)
            def skill(p):return G.stats(y[:,take],p[:,take])["skill"]
            m=G.stats(y[:,take],pred[:,take])
            half=aux[:,0]>=np.median(aux[:,0])
            high=G.stats(y[half][:,take],pred[half][:,take])["skill"]
            rows.append(dict(size=size,temp=temperature,panel=n,reverse=skill(back),high=high,
                             match=aux[:,0].mean(),**m))
            print(n,*[round(float(u),3) for u in (m["skill"],skill(back),high,m["cosine"],
                  m["amplitude"],aux[:,0].mean())],flush=True)
        with np.load(args[0]/"PulseCheck.npz")as z:
            ids=np.arange(0,len(z["rates"])*4,13)
            x=z["values"].reshape(-1,235)[ids,:75]
            h=z["rates"].reshape(-1,4)[ids]
            q=z["shift"][ids//4]
        pred,back,aux=A.predict(x,bank,temperature)
        def unit(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-8)
        cosine=(unit(aux[:,5:7])*unit(h[:,1:3])).sum(1)
        for j in range(6):
            g=q==j
            b=aux[:,0]>np.median(aux[g,0])
            print("angular",j,round(float(cosine[g].mean()),4),round(float(cosine[g&b].mean()),4))
    G.save(Path(out),rows)
