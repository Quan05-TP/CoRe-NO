"""Only stored levels and timestamps from exterior stations reach inference."""
import numpy as np
from .geometry import PRIMARY
from .source import INDEX
from .archive import get,stamp
from .clocks import encode

PANELS=("Wave","Rolls","Plume","Gas","Thermal")
SITES=tuple(sorted({tuple(p)for l in PRIMARY for p in l.xy()}))
CONDITIONS=("outage","clean","side")
HISTORICAL=("RelayPlain","NoProduct","Senseiver","GatedOdd","FreeGain","RelayWide")
GAPS=(4,8,14)
TICKS=("time","fixed")


def read(src,panel):
    meta=get(src/"manifest.json")[panel]
    p=src/(panel+"Public.npz")
    assert stamp(p)==meta["public"]
    with np.load(p,allow_pickle=False)as u:data=dict(u)
    assert set(data)=={"x","t","unit","record","scale"}
    assert len(np.unique(data["unit"]))==meta["units"]
    assert data["x"].shape==(meta["windows"],5,len(SITES))
    return data


def visible(n,condition,panel,j):
    m=np.ones((n,25),bool)
    key=1347821+100*PANELS.index(panel)+j
    if condition=="outage":
        pattern=np.argsort(np.random.default_rng(134781+j).random((16,25)),axis=1)[:,:5]
        dropped=pattern[np.random.default_rng(key).integers(16,size=n)]
        np.put_along_axis(m,dropped,False,axis=1)
    elif condition=="side":
        side=np.random.default_rng(key+30000).integers(4,size=(n,1))
        np.put_along_axis(m,6*side+np.arange(5),False,axis=1)
    else:assert condition=="clean"
    assert (m.sum(1)==(25 if condition=="clean"else 20)).all()
    return np.tile(m,(1,3))


def packet(x,t,condition,panel,j):
    l=PRIMARY[j]
    idx=[SITES.index(tuple(q))for q in l.xy()]
    obs=x[:,np.array(l.times())+4][:,:,idx].reshape(len(x),75)
    ok=visible(len(x),condition,panel,j)
    obs=np.where(ok,obs,0.)
    # Pad the *timestamps* only. offsets() reads just the final five here.
    first=t[:,:1]
    before=first+np.arange(-6,0)*np.diff(t[:,:2],axis=1)
    out=encode(obs,INDEX[l,0],np.column_stack([before,t]),l,0)
    assert (out[:,:75][~ok]==0).all()
    return out,ok


def packets(source,panel):
    d=read(source,panel)
    for cond in CONDITIONS:
        for j in range(len(PRIMARY)):
            yield packet(d["x"],d["t"],cond,panel,j)
