"""Paired fixed-budget exterior schedules in the two released H44 archives."""
from pathlib import Path
import numpy as np
from alias44 import isobel as I,porous as U,curate
from design43 import records as R
from .annulus import RING
from .timing import CORE,panels,empirical

ADDED="f744cfb30ea86bada59f74b145dcf38f179aa02d8c3e9fed3e4071df8ac84378"
ORIGINAL=I.geometry()[1]
ALL=sorted(set(ORIGINAL)|set(RING))


def rot(p):
    return (19-p[1],p[0])


def rotate(points,i):
    for _ in range(i):
        points=[rot(p)for p in points]
    return points


def points(key):
    if key=="Cross":
        p=[(4,i)for i in range(8,12)]+[(3,i)for i in range(9,11)]
        v=[k for i in range(4)for k in rotate(p,i)]+[(8,3)]
    elif key=="Ring":
        p=[(4,i)for i in (5,7,9,10,12,14)]
        v=[k for i in range(4)for k in rotate(p,i)]+[(4,4)]
    elif key=="Cover":
        v=[(4,5),(8,3)]+[(i,j)for i in range(8,15)for j in (4,15)]+[(15,4)]+[(15,i)for i in range(6,14)]
    elif key=="Even":
        p=[(4,i)for i in range(4,15)]
        wall=[k for i in range(4)for k in rotate(p,i)]
        v=[wall[44*i//25]for i in range(25)]
    else:raise ValueError(key)
    assert len(set(v))==len(v)==25 and set(v)<=set(ALL)
    assert all(max(abs(2*i-19),abs(2*j-19))>=11 for i,j in v)
    return v


def exterior(src,ext):
    path=src/"isobel"
    more=ext/"isobel"
    manifest=R.read(more/"added.json")
    assert R.pin(manifest)==ADDED and manifest["original"]==curate.PINS["isobel"]
    prev=R.read(path/"manifest.json")
    assert R.pin(prev)==manifest["original"]
    obs=[]
    for i in range(4):
        for s in (1,2):
            vals=[]
            for p in ALL:
                k=I.key((i,s,*p))
                f=path if k in prev["pieces"] else more
                expected=prev["pieces"][k] if f==path else manifest["extension"][k]
                f=f/(k+".npy")
                assert R.checksum(f)==expected["file"]
                vals.append(np.load(f,allow_pickle=False))
            v=np.array(vals)
            for b,(_,gaps)in enumerate(I.TAPS):
                for stride in gaps:
                    addr=I.CUT[:,None]+np.arange(-4,3)*stride
                    obs.append(v[:,b,addr].transpose(1,2,0))
    yield "isobel",np.concatenate(obs)
    path=src/"porous"
    manifest=R.read(path/"manifest.json")
    assert R.pin(manifest)==curate.PINS["porous"]
    x,y=np.array(ALL).T
    obs=[]
    for i in range(2):
        for run in U.RUNS:
            snaps=[]
            for j in range(1,11):
                k=U.code((run,i,j))
                f=path/(k+".npy")
                assert R.checksum(f)==manifest["pieces"][k]["file"]
                snaps.append(np.load(f,allow_pickle=False)[:,x,y])
            d=np.array(snaps)
            for j in range(4):obs.append(d[j:j+7].transpose(1,0,2))
    yield "porous",np.concatenate(obs)


def data(src,ext):
    a=[];m=[];y=[]
    q,old,_=I.geometry()
    i=[ALL.index((x,y0))for x,y0,_ in q]
    for tag,v in exterior(src,ext):
        assert v.shape==(6144,7,len(ALL))and np.isfinite(v).all()
        existing=np.load(src/tag/"report.npy",allow_pickle=False)
        assert np.array_equal(v[:,q[:,2]+4,i].astype("f"),existing)
        y.append(np.load(src/tag/"sealed.npy",allow_pickle=False))
        m.append(curate.metadata(tag)[1])
        a.append(v)
    return np.concatenate(a),np.concatenate(y).astype(float),np.concatenate(m)


def schedule(w,key,lag):
    assert lag in range(3)
    j=[ALL.index(p)for p in points(key)]
    a=w[:,4-lag:7-lag,j].copy()
    assert a.shape==(len(w),3,25)
    return a


def simple(v,key,kind):
    x=np.array(points(key),float)
    p=np.array(CORE,float)
    diff=v[:,2]-v[:,1]
    r2=((p[:,None]-x[None])**2).sum(-1)
    if kind=="Mean":w=np.ones_like(r2)
    elif kind=="Near":w=(r2==r2.min(1,keepdims=True))
    elif kind=="IDW":w=1./r2
    elif kind=="Opposite":
        # Estimate the first angular harmonic on the outside.
        f=np.column_stack([np.ones(25),x-9.5])
        w=np.column_stack([np.ones(16),p-9.5])@np.linalg.pinv(f)
    else:raise ValueError(kind)
    w=w/w.sum(1,keepdims=True)
    return diff@w.T


def compare(src,ext):
    w,y,m=data(src,ext)
    rows=[]
    for k in ("Cross","Ring","Even"):
        for lag in range(3):
            x=schedule(w,k,lag)
            for kind in ("Mean","Near","IDW","Opposite"):
                z=simple(x,k,kind)
                for h,label,j in panels(m):
                    r=empirical(z[j],y[j])
                    rows.append(dict(geometry=k,lag=lag,method=kind,panel=h,stratum=label,**r))
                    if label=="all"and kind=="IDW":
                        print(k,lag,h,round(r["risk"],4),round(r["cosine"],4),round(r["ideal"],4))
    return rows
