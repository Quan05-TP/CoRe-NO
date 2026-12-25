"""Unsealed historical validation only. Never consumes H32+ evaluation data."""
from pathlib import Path
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import replay,study,source
from aperture32 import gaussian as G
from . import stream,risk,forward as F,risk_pilot

PILOT=("Free","Chart","ChartDirect","March","Transport","Aperture","Branch","SymWide",
       "ChartPure","Flight","ChartLoose","TravelTrim","FlightReverse","FlightLoose")


def grade(y,p,prob):
    actual=G.rms(y-p)<G.rms(y)
    brier=np.square(actual-prob).mean()
    h=np.argsort(-prob,kind="stable")[:(len(y)+1)//2]
    low=G.rms(y[h]).mean()
    a=G.rms(y[h]-p[h]).mean()
    return dict(reality=actual.mean(),claimed=prob.mean(),brier=brier,
                retained=100.*(1.-a/low),**G.stats(y,p))


def model_folder(k):
    if k.startswith("Flight"):return "flight"
    if k.startswith("Chart"):return "chart"
    if k.startswith("Branch"):return "branch"
    if k.startswith("Aperture"):return "aperture"
    if k=="TravelTrim":return "jets"
    return "expanded"


@torch.no_grad()
def run(args,earlier,dest,models=PILOT,seed=3509681,size=64,device="cpu",tiny=True,clock="fixed",extra=False):
    # Keep the cost of this public pilot bounded. When tiny=True,
    # use a smaller spatial atlas and shorter wave and motion catalogs.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with threadpool_limits(1):
        data=list(replay.released(args,earlier))
        names,ix,x,y,_=risk_pilot.settings(args,"Check",36)
        data+=list(("S"+k,x[ix==i],y[ix==i])for i,k in enumerate(names))
        inputs=np.concatenate([a for k,a,b in data])
        outputs=np.concatenate([b for k,a,b in data])[:,source.D.I.CORE].astype(float)
        ptr=np.cumsum([0]+[len(a)for k,a,b in data])
        law,cal,val,labels,names=stream.calibration(args,device,size,extra)
        n=len(cal[0])
        if tiny:
            # Populate the prior from a different split from Cal.
            pool=[]
            for k in ("Layer","path","eddy"):
                with np.load(args[1]/(k+"Study.npz"))as z:
                    v=z["values"]
                    pool.append(torch.as_tensor(v[::max(len(v)//520,1)].copy(),device=device))
                del v
        else:pool=stream.train(args,device)
        print("bank",n,len(inputs),[len(x)for x in pool],flush=True)
        g=risk.geometry(device)
        full,norm,scale,past=F.data(inputs,cal,val,device)
        assert np.array_equal(g[3].cpu().numpy(),source.D.I.CORE)
        cc,xx,cost=F.common(pool,law,cal,full[n:],labels,device,tiny)
        print("common",cost,flush=True)
        rows=[]
        for k in models:
            if k=="Free":
                preds={j:v[-len(inputs):]for j,v in F.Q.standalone(xx).items()}
                q=full.new_zeros(len(full),16)
                times={}
            else:
                net=next(net for b,net in replay.load(args[0]/model_folder(k),k,seed)if b==clock).to(device)
                fn=lambda z:F.network(net,z,g[3])
                q,preds,times=F.compute(fn,full,norm,scale,past,len(inputs),net if k in F.TWOSTAGE else None)
            diag=F.apply(cc,cal[1],xx,val[1],q[:n],q[n:],g,k,preds,times)
            assert set(preds)==set(F.columns(k))
            ev=diag["Evidence"].cpu().numpy()
            raw=diag["Posterior"][:,0].cpu().numpy()
            for style,p in preds.items():
                scale=diag["Scale"].cpu().numpy()
                score={"Full":ev[:,0],"Verify":ev[:,7],"Robust":ev[:,11],
                       "Margin":scale[:,4],"Hard":scale[:,13]}.get(style)
                f=p.double().cpu().numpy()
                assert np.isfinite(f).all()
                for i,(name,a,b)in enumerate(data):
                    m=slice(ptr[i],ptr[i+1])
                    grade0=grade(outputs[m],f[m],score[m])if score is not None else G.stats(outputs[m],f[m])
                    rows.append(dict(model=k,action=style,panel=name,clock=clock,seed=seed,n=len(a),
                                reality="",claimed="",brier="",retained="",sourceHit=raw[m].mean()))
                    rows[-1].update(grade0)
                if style in ("Full","Native","Verify","Robust","Model","Identified"):
                    print(k,style,*[round(a["skill"],2)for a in rows[-len(data):][:15]],flush=True)
            G.save(Path(dest),rows)
