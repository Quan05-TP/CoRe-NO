"""Turn the shared wave and heat libraries into the same path packet."""
import sys,time
from pathlib import Path
import numpy as np
from . import refraction as V, pathlaw as L, advance as A
B,C,H = L.B,L.C,L.H


def hetero(o,mode):
    # Six original paths, two replays and two fine refits.
    x,h = o["x"],o["h"]
    u = o["first"]
    w = h["weight"]
    weight = np.concatenate([u["weight"]*.32,w*.19,w*.49],-1)
    rays = np.concatenate([u["full"],o["prop"],h["full"]],1)
    raw = o["w"]["value"]
    defect = np.concatenate([o["outside"],raw[:,:,0,:75],raw[:,:,1,:75]],1)-x[:,None]
    error = H.magnitude(defect)/H.magnitude(x).clip(1.e-10)[:,None]
    side,diagnostics = V.T.source_geometry(o["w"],x)
    diag = (w[...,None]*diagnostics).sum(1)
    feature = np.column_stack([diag,(w*o["kind"]).sum(1),(w*o["change"]).sum(1)])
    terms = np.stack([(v*w[...,None]).sum(1) for v in side.values()],-1)
    alt = dict(o["alt"])
    a = (weight[:,:,None]*rays[...,C]).sum(1)
    alt.update(Anchor=.8*a+.2*alt["Linear"])
    return L.Packet(x,rays,weight,error,alt,feature,terms)


def wave(mode,x,r,w):
    o = V.library(x,r,w,mode)
    o.update(first=H.describe(x,r,mode),outside=r["traces"])
    return hetero(o,mode)


def heat(mode,x,r,paired=None):
    # Leave-group change is compared with its cross-orientation mean.
    time = np.stack([r[k].mean(1)for k in ("Profile","Drop","Couple")],1)
    h,base,tr,z = V.R.heat(x,r,mode)
    k = len(time)
    w = h["weight"]
    error = H.magnitude(z[:,None]-tr)/x.std(1).clip(1.e-7)[:,None]
    e = (error*w).sum(1,keepdims=True)
    diagonal = h["evidence"]
    s = np.column_stack([(w[:,:,None]*diagonal).sum(1),
                         (w[:,:,None]*diagonal**2).sum(1)])
    terms = np.stack([r[a][:,0,C]for a in ("Profile","Drop","Couple")],-1)
    prior = .64
    if paired is not None:
        for name,values in paired.items():
            base[name] = values[:,C].astype(float)
        time = np.concatenate([time,np.stack(list(paired.values()),1)],1)
        prior = .84
    d = np.full((k,time.shape[1]),prior/time.shape[1])
    weight = np.concatenate([d,(1.-prior)*w],-1)
    rays = np.concatenate([time,h["full"]],1)
    mismatch = np.concatenate([np.broadcast_to(e,d.shape),error],1)
    base["Anchor"] = .18*base["Orbit"]+.82*time[...,C].mean(1)
    return L.Packet(x.astype(float),rays,weight,mismatch,base,s,terms)


def data(root,mode,domain,fold,n=None,index=0):
    if domain=="varying":
        x,r,y,w,cost = V.J.read(root,mode,fold,n)
        p = wave(mode,x,r,w)
    else:
        x,r,y,ids = A.data(root,mode,"heat",fold,index)
        p = heat(mode,x,r)
    return p,y[:,C].astype(float)


ARMS = ("Pool","Modes","Features","Kinetic","Steps","Directed","Permuted","Reflected","NearOnly")


def compare(root,mode,domain,n,index=0,arms=ARMS,regs=(.0005,.004)):
    p,y = data(root,mode,domain,"fit",n,index)
    q,z = data(root,mode,domain,"check",None,index)
    halves = (slice(0,None,2),slice(1,None,2)) if domain=="varying" else (slice(256),slice(256,None))
    def show(tag,r,cpu):
        a = [B.status(z[j],r[j])["gain"] for j in (slice(None),*halves)]
        print(mode,domain,tag,*np.round(a,4),round(cpu,3),flush=True)
    show("Anchor",q.point["Anchor"],0.)
    for arm in arms:
        tick = time.process_time()
        a,b,s = L.design(p,arm=arm)
        u,v,_ = L.design(q,s,arm)
        for penalty in regs:
            th = L.weighted(a,b,y,penalty,relative=.5)
            show(arm+str(penalty),u+v@th,time.process_time()-tick)
        del a,b,u,v


if __name__=="__main__":
    for m in B.MODES:
        compare(Path(sys.argv[1]),m,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
