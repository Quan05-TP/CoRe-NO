"""Learn the same decision over inferred paths for heat and wave systems.

Retain strong domain-specific readers alongside this common rule. First
learn a robust center prediction and all its gradient, phase, and scale
controls. Next infer signed gains of a proposed change from the current
residual. Operate on independent training and calibration draws.
"""
from pathlib import Path
from dataclasses import dataclass
import sys,time
import numpy as np
from . import evidence as E, resolvable as U
S,L,B,V,H,J,C = E.S,E.L,E.B,E.V,E.H,E.J,E.C
WAVE = ("Stack","All","Spatial","Response","Transport","Merged","Resolved",
        "Wrong","Total","NoPhase","NoDelay","Terminal")
HEAT = ("Pool","Modes","Features","Kinetic","Steps","Directed","Permuted","Reflected")
RMS = L.rms


def pieces(u,m,x=False):
    # Every thermal or wave bank includes identical comparison routes.
    # A disjoint final head for the unperturbed and endpoint controls
    # prevents interpreting wins over a deliberately weak comparator.
    if m in ("NoPhase","NoDelay","Terminal"):
        w = u["fine"]
        f,g = w["fold"],u["coarse_fold"]
        p = [w["b"],w["influence"],u["observed"],u["visibility"]]
        for t in (f,g):
            if m=="Terminal":
                p.append(t[1])
            else:
                h,d,r = t[-1]
                p.extend([t[1],V.A.grouped(h[...,3:6])])
                if m=="NoPhase":
                    p.append(V.A.grouped(d[...,1:]))
        return u["anchor"],np.concatenate(p,-1)
    return U.directions(u,m)


def prepare(o,mode,stat=None):
    v = U.packet(o,mode,stat)
    v["coarse_fold"] = V.A.fold(o["first"],mode,v["stats"][1])
    return v


def wave_fit(root,mode,n=2304):
    o,y = U.read(root,mode,"fit",n)
    u = prepare(o,mode)
    del o
    return u,y


def predictor(u,y,key,reg,relative=.5):
    a,b = pieces(u,key)
    return L.weighted(a,b,y,reg,relative=relative)


def fit_wave(root,mode,n=2304,tags=WAVE):
    tick = time.process_time()
    weights = {}
    stat = []
    u,y = wave_fit(root,mode,n)
    reg = .002 if mode==B.MODES[0] else .0003
    for key in tags:
        cost = time.process_time()
        lam = .0001 if key in ("Stack","All","Spatial") else reg
        weights[key] = predictor(u,y,key,lam)
        stat.append((key,len(weights[key]),time.process_time()-cost))
    return dict(mode=mode,stats=u["stats"],theta=weights,bill=stat,
                cpu=time.process_time()-tick)


def apply_wave(model,x,r,w):
    m = model["mode"]
    o = V.library(x,r,w,m)
    o.update(first=H.describe(x,r,m),outside=r["traces"])
    u = prepare(o,m,model["stats"])
    p = S.Q.hetero(o,m)
    out = dict(p.point)
    for key,theta in model["theta"].items():
        a,b = pieces(u,key)
        out[key] = a+b@theta
    return p,out


def heat_fit(p,y,arms=HEAT):
    weights = {}
    bill = []
    tick = time.process_time()
    for arm in arms:
        cost = time.process_time()
        a,b,s = L.design(p,arm=arm)
        lam = .0001 if arm in ("Pool","Modes") else .0005
        theta = L.weighted(a,b,y[:,C],lam,relative=.5)
        weights[arm] = theta,s
        bill.append((arm,len(theta),time.process_time()-cost))
        del b
    return dict(theta=weights,bill=bill,cpu=time.process_time()-tick)


def apply_heat(model,p):
    out = dict(p.point)
    out["Equal"] = np.stack([out[k]for k in ("Orbit","Drop","Couple","PathMean",
                                            *S.P.ARMS)]).mean(0)
    for k,(theta,stats) in model["theta"].items():
        a,b,_ = L.design(p,stats,k)
        out[k] = a+b@theta
    return out


def library(root,mode,fold,wave_model,limit=None):
    x,r,y,w,_ = V.J.read(root,mode,fold,limit)
    p,vals = apply_wave(wave_model,x,r,w)
    return p,vals,y.astype(float)


def sim_heat(root,mode,fold,heat_model,bundle):
    p,y = S.heatdata(root,mode,fold=fold,bundle=bundle)
    return p,apply_heat(heat_model,p),y


def dev(root,mode,n):
    reg = fit_wave(root,mode,n)
    for t in ("dev","check"):
        p,a,z = library(root,mode,t,reg)
        y = z[:,C]
        for k in WAVE:
            print(mode,t,k,*np.round([B.status(y[l],a[k][l])["gain"]for l in
                    (slice(None),slice(0,None,2),slice(1,None,2))],4),flush=True)
    print(mode,n,"CPU",round(reg["cpu"],3),flush=True)


if __name__=="__main__":
    dev(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
