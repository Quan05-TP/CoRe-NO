"""Unfold signed response diagnostics on H29 and H30 development only."""
from pathlib import Path
import numpy as np
import torch
from frontier36 import decision as D,margin as U,risk,measure as M
from relay35 import replay
from aperture32 import gaussian as G

PANELS=("Wave-Layer","Wave-Gauss","Periodic","DevitoIn","DevitoOut","RollH","RollV",
        "H30Wave-Layer","H30Wave-Gauss","H30Periodic","H30Devito","H30Mantle1",
        "H30Mantle2","H30AFiD","H30Cube")


def released(args,earlier):
    records=list(replay.released(args,earlier))
    assert tuple(k for k,x,y in records)==PANELS
    x=np.concatenate([v for k,v,y in records])
    y=np.concatenate([v for k,x,v in records])
    ptr=np.cumsum([0]+[len(v)for k,v,y in records])
    idx={k:slice(ptr[j],ptr[j+1])for j,(k,x,y)in enumerate(records)}
    assert len(y)==4254 and len(x)==4254
    return x,y,idx


def diagnostic(y,p):
    # Upper bounds are infeasible projections onto a fixed subspace
    # using hidden labels. Include no-hit cases with exactly zero motion.
    t=M.rms(y)
    h=M.rms(p)
    e=M.rms(y-p)
    z=(y*p).mean(1)
    u=np.divide(z,h*t,out=np.zeros_like(z),where=h*t>0.).clip(-1.,1.)
    norm=t.mean()
    pct=lambda v:100.*(1.-v.mean()/norm)if norm else np.nan
    pos=np.sqrt(1.-np.maximum(0.,u)**2)
    unrestricted=np.sqrt(1.-u**2)
    return dict(n=len(t),hold=norm,error=e.mean(),amplitude=h.mean()/norm,
        skill=pct(e),mass=(h!=0.).mean(),hit=(e<t).mean(),wrong=(u<0.).mean(),
        meanCos=u.mean(),weightedCos=(t*u).mean()/norm,
        medianCos=np.median(u),oracleOn=pct(np.minimum(t,e)),
        oracleScale=pct(t*pos),oracleSigned=pct(t*unrestricted),
        signLoss=(t*(pos-unrestricted)).mean()/norm*100.,
        lengthLoss=(e-t*pos).mean()/norm*100.)


def measurements(y,p):
    yield "all",diagnostic(y,p)
    t,v=M.scales(y),M.scales(p)
    for j,k in enumerate(M.BANDS):
        yield k,diagnostic(t[:,j],v[:,j])


@torch.no_grad()
def rehydrate(prepared,keys,device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    load=lambda name:torch.load(prepared/(name+".pt"),map_location=device,weights_only=False)
    d=load("action56")
    assert tuple(d["names"][:15])==PANELS
    cc,xx,cal,val=(d[k]for k in ("cc","xx","cal","val"))
    g=risk.geometry(device)
    truth=val.index_select(1,g[3])
    n=len(val)
    models={}
    for k in keys:
        q=cal.new_zeros(n*2+len(d["outputs"]),16)if k=="Free"else load(k)
        mode="NoNet"if k=="Free"else "Full"
        lib=D.library(cc,q[:n],cal,g,mode)
        z,r=D.action(xx,q[n:],lib,g,mode)
        p,stat=U.predict(xx,z,r,truth,("Margin","Hard"))
        for tag,f in (("Full",z[n:]),("Margin",p[0]),("Hard",p[1]),("Native",q[n*2:])):
            if tag=="Native"and k=="Free":continue
            models[k+"."+tag]=f[:4254].cpu().double().numpy()
    return models,d["outputs"][:4254]


def run(args,earlier,folder,store,dest,keys=("Chart","Free","March","Flight","SymWide","TravelTrim","ChartDirect")):
    x,y,idx=released(args,earlier)
    t=y[:,replay.S.D.I.CORE].astype(float)
    preds,truth=rehydrate(folder/"prepared",keys,"cuda")
    assert np.array_equal(t,truth)
    rows=[]
    for k,p in preds.items():
        for name,ix in idx.items():
            for scale,b in measurements(t[ix],p[ix]):
                rows.append(dict(method=k,panel=name,scale=scale,**b))
    G.save(dest,rows)
    if not store.exists():np.savez(store,**preds)
    with np.load(store,allow_pickle=False)as z:
        assert sorted(z.files)==sorted(preds)
        for k,p in preds.items():np.testing.assert_allclose(z[k],p,rtol=1.e-11,atol=1.e-13)
    return rows
