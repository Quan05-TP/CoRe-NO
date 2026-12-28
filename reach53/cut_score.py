"""Hierarchical paired risk for thinning a station network.

Statistics are additive until the last (within-panel) division. Retain
seed, physical unit, scale, missing pattern class, gap and method. Old
readers are diagnostic only. The two budgets share all resampling draws.
"""
import sys
from pathlib import Path
import numpy as np
from .cut_blind import (seal,TICKS,PANELS,NEURAL,ARMS,KINDS,HISTORICAL,METHODS,
                        PRIMARY,CONDITIONS,verified,SEEDS)
from .archive import get,stamp,pack,put
from .cut_plan import read,GAPS
from .cut_fit import NOMINEE
from .span_score import loads,rows
from .schedule import TUNESEEDS,label,RATES

ALL=METHODS+tuple("Old"+k for k in HISTORICAL)
REPEATS=10000
RAND=8172251
GROUPS={
    "full":tuple(k for k in METHODS if k!=NOMINEE),
    "NoProduct":("NoProduct",),
    "Senseiver":("Senseiver",),
    "bestBaseline":tuple(k for k in METHODS if k not in
                         ("Stencil","SameLength","FlatWeights","InverseDistance","TrendLength","LevelLength")),
    "SameLength":("SameLength",),
    "FlatWeights":("FlatWeights",),
    "InverseDistance":("InverseDistance",),
    "AKR":("AKR",),
}


def cluster(unit,scale):
    units,idx=np.unique(unit,return_inverse=True)
    pitch,ix=np.unique(scale,return_inverse=True)
    m,n=len(units),len(pitch)
    a=idx.ravel()*n+ix.ravel()
    assert np.bincount(a,minlength=m*n).min()>0
    gaps=np.array([q.gap for q in PRIMARY])
    def reduce(e):
        # [condition, layout, window, pixel]
        out=np.zeros((m,n,len(CONDITIONS),len(GAPS),2),np.float64)
        for j,g in enumerate(GAPS):
            r=e[:,gaps==g]
            z=r-r.mean(-1,keepdims=True)
            for k,v in enumerate((z,r)):
                w=(np.linalg.norm(v,axis=-1)*.25).sum(1)
                for c in range(len(CONDITIONS)):
                    h=np.bincount(a,w[c],minlength=m*n).reshape(m,n)
                    out[:,:,c,j,k]=h
        return out
    return units,pitch,reduce


def reduce(dest,blind,src,ans,panel,tick):
    out=dest/f"{panel}{tick}.npz"
    proof=get(src/"manifest.json")[panel]
    path=ans/f"{panel}Answer.npz"
    assert stamp(path)==proof["targets"]
    y=loads(path,"target").astype("d")
    d=read(src,panel)
    unit,pitch,group=cluster(d["unit"],d["scale"])
    assert len(y)==proof["windows"] and y.shape[1]==16
    result=np.empty((8,len(unit),len(pitch),len(CONDITIONS),3,len(ALL),2))
    for k,name in enumerate(ALL):
        for i in range(1 if name in KINDS else 8):
            if name in KINDS:
                root=blind/"cpu"
                item=get(root/(panel+".json"))["data"][name]
            else:
                root=blind/str(i)
                item=get(root/(tick+name+".json"))["data"][panel]
            p=verified(root,item)
            result[i,:,:,:,:,k,:]=group(y[None,None]-p)
        if name in KINDS:result[1:,:,:,:,:,k,:]=result[0,:,:,:,:,k,:]
    assert np.isfinite(result).all()
    digest=pack(out,cost=result,pitch=pitch,unit=unit)
    print("reduced",panel,tick,digest,flush=True)
    return digest


def cells(cost,pitch):
    # Return [seed, unit, method, norm].
    for h,c in enumerate(CONDITIONS):
        v=cost[:,:,:,h]
        yield c,"all",v.sum((2,3))
        for j,g in enumerate(GAPS):
            z=v[:,:,:,j]
            yield c,"gap"+str(g),z.sum(2)
            for k,s in enumerate(pitch):
                yield c,f"gap{g}scale{s}",z[:,:,k]


def weights(seed=RAND,count=REPEATS):
    rng=np.random.default_rng(seed)
    def draw(n):
        return rng.multinomial(n,np.full(n,1./n),size=count).astype("d")
    return draw(8),draw


def ratio(a):
    # Ratio of expected losses, normalized separately for the two norms.
    zero=ALL.index("Zero")
    d=a[...,zero:zero+1,:]
    if (d<=0.).any():raise ValueError("a full stratum has zero target mass")
    return a/d


def resample(v,seed,unit):
    # The bootstrap pairs all predictions. Only seeds and whole
    # independent units, never individual windows, are resampled.
    n=len(unit)
    assert v.shape[:2]==(8,unit.shape[1]) and n==len(seed)
    flat=np.ascontiguousarray(v).reshape(8,-1)
    out=[]
    for i in range(0,n,96):
        a=seed[i:i+96]
        b=unit[i:i+96]
        h=(a@flat).reshape(len(a),b.shape[1],-1)
        y=(b[:,None,:]@h).reshape(len(a),*v.shape[2:])
        out.append(ratio(y))
    return np.concatenate(out)


def effect(name,q,point,seeds,boot,rivals):
    # [panel, draw, method, norm], then the same set of rivals for all
    # panels. Pick the spatial winner and carry its full risk along.
    j=ALL.index(name)
    c=np.array([ALL.index(k)for k in rivals])
    assert len(c) and j not in c
    def choose(z):
        return c[np.argmin(z[:,:,c,0],axis=2)]
    def get_pair(z,who):
        idx=(np.arange(len(z))[:,None],np.arange(z.shape[1])[None,:])
        return z[:,:,j],z[idx+(who,)]
    def gain(a,b):
        return (1.-a[...,0]/b[...,0])*100.,a[...,1]/b[...,1]
    # Point competitors are selected once on aggregate for a paired
    # seed sign count. Resampled aggregate winners are selected anew.
    selected=choose(point[:,None])
    a,b=get_pair(point[:,None],selected)
    w,z=get_pair(seeds,np.broadcast_to(selected,seeds.shape[:2]))
    u,v=get_pair(boot,choose(boot))
    for p,panel in enumerate(PANELS+("Macro",)):
        def avg(x):
            return x[p]if panel!="Macro"else x[:4].mean(0)
        x,r=avg(a)[0],avg(b)[0]
        g,f=gain(x,r)
        win=gain(avg(w),avg(z))[0]
        samples,full=gain(avg(u),avg(v))
        low,high=np.quantile(samples,[.025,.975])
        bound=np.quantile(full,.975)
        names=[ALL[i]for i in selected[:,0]]
        yield dict(panel=panel,nominee=name,reference=q,rivals=names[p] if p<5 else " ".join(names[:4]),
                   loss=float(x[0]),rival=float(r[0]),gain_pc=float(g),lo_pc=float(low),hi_pc=float(high),
                   full=float(x[1]),rival_full=float(r[1]),full_ratio=float(f),upper=float(bound),
                   wins=int((win>0.).sum()),passed=bool(low>0 and (win>0).sum()>=6 and bound<=1.01),
                   **{str(key):v for key,v in zip(SEEDS,win)})


def describe(table,panel,tick,cond,tag):
    s=ratio(table.sum(1))
    v=s.mean(0)
    for j,k in enumerate(ALL):
        yield dict(panel=panel,tick=tick,condition=cond,subset=tag,method=k,
                   spatial=v[j,0],full=v[j,1],eligible=k in METHODS,
                   **{str(seed):x for seed,x in zip(SEEDS,s[:,j,0])})


def analysis(folder):
    scores=[]
    effects=[]
    for t in TICKS:
        seed,draw=weights()
        weights_by_unit={}
        tests={}
        for p in PANELS:
            with np.load(folder/(p+t+".npz"),allow_pickle=False)as z:
                weights_by_unit[p]=draw(len(z["unit"]))
                for c,g,a in cells(z["cost"],z["pitch"]):
                    scores.extend(describe(a,p,t,c,g))
                    if g in ("all","gap14"):
                        tests.setdefault((c,g),{})[p]=a
        for (c,g),v in tests.items():
            signed=np.stack([ratio(v[p].sum(1))for p in PANELS])
            mid=signed.mean(1)
            boots=np.stack([resample(v[p],seed,weights_by_unit[p])for p in PANELS])
            targets=[(NOMINEE,key,x)for key,x in GROUPS.items()]
            targets.extend((k,"cleanTraining",("Old"+k,))for k in HISTORICAL)
            for name,key,x in targets:
                for row in effect(name,key,mid,signed,boots,x):
                    effects.append(dict(tick=t,condition=c,subset=g,**row))
    return scores,effects


def verdict(effects,tag,valid):
    q=[z for z in effects if z["condition"]=="outage"and z["subset"]==tag and
       z["nominee"]==NOMINEE and z["reference"]=="full"]
    assert len(q)==12
    group=[x for x in q if x["panel"]=="Macro"]
    wins=[p for p in PANELS[:4]if all(x["gain_pc"]>0. for x in q if x["panel"]==p)]
    passed=valid and len(wins)>=2 and all(x["passed"]for x in group)
    return dict(eligible=valid,positive=wins,criteria=bool(passed),summary=group)


def ledger(train,blind):
    for k in ARMS:
        for stage,entries in (("search",(
                train/"search"/(label(k,r,lr)+".json")for r in TUNESEEDS for lr in RATES)),
                ("train",(train/"models"/f"{k}_{i}.json"for i in range(8)))):
            for path in entries:
                info=get(path)
                s=info["stats"]
                for tick in TICKS:
                    us=None
                    if stage=="train":
                        z=get(blind/str(info["slot"])/(tick+k+".json"))
                        us=sum(z["seconds"].values())*1.e6/z["rows"]
                    yield dict(stage=stage,tick=tick,method=k,slot=info["slot"],seed=s["seed"],lr=s["lr"],
                               parameters=s["parameters"],peak=s["peak_bytes"],training_s=s["seconds"],
                               updates=s["used"][tick][0],elapsed=s["used"][tick][1],inference_us=us,
                               data=info["training"],draw=s["draw"],eval_s=info.get("evaluation"))


def run(dest,blind,train,src,base,more,ans,key):
    assert stamp(blind/"sealed.json")==key
    seal(blind,train,src,base,more)
    meta=get(src/"manifest.json")
    valid=all(meta[p]["matched"]==0 and meta[p].get("unique",meta[p]["records"])==meta[p]["records"]
              for p in PANELS[:4])
    files={p+t:reduce(dest,blind,src,ans,p,t)for p in PANELS for t in TICKS}
    scores,effects=analysis(dest)
    rows(dest/"costs.csv",list(ledger(train,blind)))
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",effects)
    a=verdict(effects,"all",valid)
    b=verdict(effects,"gap14",valid)
    put(dest/"decision.json",dict(seal=key,panels=files,order=ALL,primary=a,far=b,
                                   passed=a["criteria"],deep=a["criteria"]and b["criteria"]))
    print("passed",a["criteria"],"deep",b["criteria"],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:8]),sys.argv[8])
