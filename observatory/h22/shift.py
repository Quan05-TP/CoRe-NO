"""Probe weight shift, unseen dynamics and within-family misspecification separately."""
from pathlib import Path
import sys,json
import numpy as np
from . import ambiguity as A,radau as R,sphere as S,bank as B,minimax as M
from ..h19 import separation as F,uncertainty as U

def bank(kind,name,dt,x,seed,draws):
    c,r,G=F.sections(F.operators(kind,name,dt),x)
    flat=A.scenarios(c,r,G,seed,draws)
    y=flat.reshape(len(x),4,2*draws,-1)
    scale=B.rms(y).mean((1,2))
    return y/scale[:,None,None,None]

def audit(y,w,a,claim):
    norm=lambda t:B.rms(t)
    old=(w*norm(y)).sum(-1)
    r=(w*norm(y-a[:,None,None])).sum(-1)
    gain=old-r
    base=old.mean(1)
    worst=gain.min(1)
    change=gain.mean(1)
    q=np.array([.025,.075,.15,.75])
    return dict(weak=100*worst.mean()/base.mean(),equal=100*change.mean()/base.mean(),
                tilted=100*(gain@q).mean()/(old@q).mean(),
                active=float(np.mean(claim>0.)),declared=100*claim.mean()/base.mean(),
                loss_weak=float(np.mean(worst< -1.e-10)),loss_tilt=float(np.mean((gain@q)< -1.e-10)),
                miss=float(np.mean(worst<claim-1.e-9)),magnitude=float(norm(a).mean()))

def run(draws=12):
    records={}
    for j,name in enumerate(("Twelve","Thermal1Now")):
        for i,((kind,dt),x)in enumerate(zip(U.PANELS,np.split(U.histories()[name],3))):
            key=f"{name}/{kind}/{dt}"
            y=bank(kind,name,dt,x,71171+61*i+1031*j,draws)
            b=bank(kind,name,dt,x,157401+61*i+1031*j,draws)
            w=np.ones_like(y[...,0])/(2*draws)
            f=w.copy()
            f[:,:,:draws]*=1.92
            f[:,:,draws:]*=.08
            h,c=M.tangent(y,w)
            lo,hi,u,p=M.support(h,c)
            p0=np.eye(16)[:,0:1]*0.+.25
            hm=h@p0
            subspace=M.support(hm,c)
            dm=h-hm@p0.T
            rx=M.support(dm,c)
            record=dict(n=len(y),full=float((lo>1.e-7).mean()),
                undetermined=float(((lo<=1.e-7)&(hi>=-1.e-7)).mean()),
                common=float((subspace[0]>1.e-7).mean()),texture=float((rx[0]>1.e-7).mean()),
                min_margin=float(lo.min()),median=float(np.median(lo)))
            for num in (4,3):
                obs=M.decide(y[:,:num],w[:,:num],[.01,.04,.15,.35,.65,1.,1.65],steps=48)
                for method,(a,v)in obs.items():
                    rows={}
                    for label,Y,W in (("same",y,w),("front",y,f),("independent",b,w)):
                        result=audit(Y,W,a,v)
                        if method in ("robust","linear")and label=="same"and num==4:
                            if result["miss"]>0.:raise ValueError("incorrect lower bound")
                        rows[label]=result
                    record[str(num)+"_"+method]=rows
            a=record["4_robust"]
            z=record["4_flat"]
            print(key,*np.round([record["full"],record["common"],record["texture"],a["same"]["active"],
                a["same"]["weak"],a["same"]["equal"],z["same"]["weak"],z["same"]["equal"],
                a["front"]["loss_weak"],a["independent"]["loss_weak"],
                record["3_robust"]["same"]["loss_weak"]],4),flush=True)
            records[key]=record
    return records

if __name__=="__main__":
    result=run()
    with open(sys.argv[1],"x",encoding="utf8")as f:json.dump(result,f,allow_nan=False,indent=1)
