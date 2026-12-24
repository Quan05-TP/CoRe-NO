"""Simulator-only profile and scale measurements on disjoint starts."""
from pathlib import Path
import numpy as np
import sys
from . import relay as T
I,B,C = T.I,T.B,T.I.A.CORE


def split(y):
    a = y.reshape(len(y),4,4)
    m = a.mean((1,2),keepdims=True)
    u = a.mean(1,keepdims=True)-m
    v = a.mean(2,keepdims=True)-m
    return np.stack([a,np.broadcast_to(m,a.shape),np.broadcast_to(u,a.shape),
                     np.broadcast_to(v,a.shape),a-u-v-m],1).reshape(len(y),5,16)


def table(y,v):
    a,b = split(y.astype(float)),split(v.astype(float))
    s = np.sum(a*a,(0,2))
    t = np.sum(b*b,(0,2))
    r = np.sum(a*b,(0,2))
    gain = 100.*(2*r-t)/s.clip(1.e-20)
    ratio = r/t.clip(1.e-20)
    main = B.status(y,v)["gain"]
    return np.r_[main,gain,ratio]


def collect(root,mode,index,fold="check",offsets=(0,)):
    x,y,z = I.sample(root/"training",fold,mode,256,offsets)
    q = T.network(root,mode,index)
    s = T.predict(q,x)
    p = {k:(s[k] if k=="Direct" else s[k][...,C]) for k in T.MEMBERS}
    p = {**{k+"0":a[:,0] for k,a in p.items()},**{k:a.mean(1)for k,a in p.items()}}
    p["Stack"] = np.mean([p[k]for k in T.MEMBERS],0)
    return x,y,z,p


def report(root,mode,count=8,fold="check",offsets=(0,)):
    acc = {}
    m = (256 if fold=="check" else 384)*len(offsets)
    for i in range(count):
        x,y,z,p = collect(root,mode,i,fold,offsets)
        for k,a in p.items():
            for part,u in zip(("coarse","fine"),(slice(m),slice(m,None))):
                acc.setdefault((part,k),[]).append(table(y[u],a[u]))
        for j in range(4):
            u = slice(m+j,None,4)
            acc.setdefault(("phase"+str(j),"Stack"),[]).append(table(y[u],p["Stack"][u]))
    for (part,k),a in sorted(acc.items()):
        v = np.array(a)
        print(mode,part,k,*np.round(v.mean(0),3),"sd",round(v[:,0].std(),3),flush=True)


if __name__=="__main__":
    for m in B.MODES:
        report(Path(sys.argv[1]),m,int(sys.argv[2]))
