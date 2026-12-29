"""Post-release diagnostic of the fixed evenly spaced aperture. No training."""
import sys
from pathlib import Path
import numpy as np
from . import archive as a
from .aperture import design,CORE
from .horizon_forecast import inputs
from . import transfer_study as e, origin_study as f
from .span_score import rows
from .frontier_audit import summarize


def maps(s):
    p=design(14)[s].astype(float)
    xy=p[:,:2]+.5
    side=np.flatnonzero((p[:,2]==0)&(np.arange(len(p))!=26))
    prev=[np.flatnonzero((p[:,2]==-1)&(xy==xy[i]).all(1))[0]for i in side]
    P=xy[side]
    low=(np.asarray(CORE)+.5).T
    base=np.linalg.pinv(P)
    now=np.eye(75)[side]
    old=np.eye(75)[prev]
    return (now-old).T@base.T@low, (.5*(now+old)).T@base.T@low


def analyze(x,y):
    def center(a):return a-a.mean(1,keepdims=True)
    def norm(a):return np.sqrt(np.mean(a*a,1))
    def dot(a,b):return (a*b).mean(1)
    def cos(a,b):return dot(a,b)/np.maximum(norm(a)*norm(b),1.e-30)
    p,q=maps(0)
    z=center(y.astype(float))
    field=center(x.astype(float))
    u=field@p
    v=field@q
    t=norm(z).sum()
    def loss(y):return norm(z-y).sum()/t
    B=np.asarray(CORE)+.5
    o=z@B@np.linalg.pinv(B)
    return dict(unit=norm(z).mean(),ratio=norm(u).sum()/t,dir=dot(u,z).sum()/np.sqrt((dot(u,u).sum()*dot(z,z).sum())),
                level=dot(v,z).sum()/np.sqrt((dot(v,v).sum()*dot(z,z).sum())),
                unitdir=(cos(z,u)*norm(z)).sum()/t,rate=dot(u,z).sum()/dot(u,u).sum(),
                levelrate=dot(v,z).sum()/dot(v,v).sum(),left=loss(o),slope=loss(u),half=loss(.5*u),
                negative=loss(-u),floor=loss(.05*u),amp=np.median(norm(u)/np.maximum(norm(v),1.e-20)))


if __name__=="__main__":
    for tag,study in (("58a",e),("57a",f)):
        q=a.get(Path("brief"+tag)/"decision.json")
        assert q["success"]==False
        meta=Path("split"+tag)/"manifest.json"
        assert a.stamp(meta)==q["split"]
        for p in study.PANELS:
            r,w,_=inputs(Path("pilot"+tag),Path("extra"+tag),p,study.DESIGN)
            x=np.concatenate((r[2,:,:27],w[2,:,0]),1)
            truth=a.load(Path("answer"+tag)/(p+".npz"),a.get(meta)["panels"][p]["answer"])
            for k in (0,1,3):
                sel=(truth["scale"]==k)if k else np.ones(len(x),dtype=bool)
                if not sel.any():continue
                line=analyze(x[sel],truth["y"][sel])
                if p=="Phase"and k==0:print(*line.keys())
                print(p,k,*(round(float(a),4)for a in line.values()))
