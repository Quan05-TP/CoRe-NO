"""Development on historical data using fixed simulation-only estimates."""
from pathlib import Path
import torch
import numpy as np
from aperture32 import gaussian as G
from . import margin as M,decision as Q,risk,trust

STYLES=("Margin","Hard","Light","Strict","Open","Unsigned","Doubt","Burden","Discord","Cautious","Evidence")


@torch.no_grad()
def run(root,dest,models=("Chart","Free","March","TravelTrim","Flight","FlightReverse",
    "FlightLoose","ChartDirect","Branch","SymWide","Aperture","Transport"),device="cuda"):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    M.check()
    path=Path(root)/"prepared"
    read=lambda k:torch.load(path/(k+".pt"),map_location=device,weights_only=False)
    data=read("action56")
    cc,xx,cal,val=[data[k]for k in ("cc","xx","cal","val")]
    g=risk.geometry(device)
    truth=val.index_select(1,g[3])
    ptr=data["ptr"]
    n=len(truth)
    rows=[]
    for k in models:
        q=cal.new_zeros(n*2+len(data["outputs"]),16)if k=="Free"else read(k)
        mode="NoNet"if k=="Free"else "Full"
        lib=Q.library(cc,q[:n],cal,g,mode)
        z,r=Q.action(xx,q[n:],lib,g,mode)
        s,e,h=trust.verify(xx,z,r,truth)
        p,d=M.predict(xx,z,r,truth,STYLES)
        for tag,u in zip(("Full","Verify","Robust")+STYLES,(z[n:],s,e,*p.unbind(0))):
            f=u.cpu().numpy()
            assert len(f)==len(data["outputs"])and np.isfinite(f).all()
            for j,name in enumerate(data["names"]):
                ix=slice(ptr[j],ptr[j+1])
                if tag in STYLES:
                    info=d[STYLES.index(tag),ix].cpu().numpy()
                    prob=info[:,4]
                    coverage=(info[:,7]>0.).mean()
                    adjust=info[:,:4].mean(0)
                else:
                    prob=(h[ix,dict(Full=0,Verify=7,Robust=11)[tag]]).cpu().numpy()
                    coverage=1. if tag=="Full"else (h[ix,dict(Verify=6,Robust=10)[tag]]>0.).double().mean().item()
                    adjust=[""]*4
                y=data["outputs"][ix]
                hit=G.rms(f[ix]-y)<G.rms(y)
                brier=((prob-hit)**2).mean()
                rows.append(dict(model=k,action=tag,panel=name,claimed=prob.mean(),
                        observed=hit.mean(),coverage=coverage,brier=brier,
                        **dict(zip(("constant","face","depth","detail"),adjust)),**G.stats(y,f[ix])))
            if k=="Chart"or tag=="Margin":
                print(k,tag,*[round(w["skill"],1)for w in rows[-len(data["names"]):][:15]],flush=True)
        G.save(dest,rows)
