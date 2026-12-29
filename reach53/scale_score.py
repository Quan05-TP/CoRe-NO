"""Frozen tests for normalized exterior gradients. Open labels only after the seal."""
from pathlib import Path
import sys
import numpy as np
from .scale_plan import NOMINEE,ARMS,UNITS,PANELS,ARCHIVED,METHODS,KINDS,TICKS
from .scale_blind import seal,extension
from .archive import get,put,stamp,pack
from .witness_score import (costs,collapse,diagnostics,results,contrast,macro,DEEP,read,
                            design,rows,stats,compress,loads,verified,GAPS,SEEDS)
from .metrics import parts
from .geometry import PRIMARY

GROUPS=("Prior70","FullSet")
KEYS=("UnitLength","NoContrast","ScaleOnly","EdgeOnly")
REFERENCES={"Prior70":ARCHIVED,"FullSet":tuple(k for k in METHODS if k!=NOMINEE)}
REFERENCES.update({k:(k,)for k in ARMS[1:]+("NoProductFocus","RelayPlain","DeepONet","AKR",
    "NoProduct","PartitionFocus","DeepOdd","Flow","GatedOdd")})
assert len(ARCHIVED)==70 and len(REFERENCES["FullSet"])==77


def regroup(d,panel,across):
    if panel!="Reaction":return d
    assert d.shape[2]==120
    # Original file order, all 20 records from each of six parameters.
    a=d.reshape(d.shape[0],d.shape[1],6,20,*d.shape[3:])
    return a.sum(2 if across else 3)


def indices(src,panel,meta,d):
    p=src/(panel+"Sources.json")
    assert meta["sources"]==stamp(p)
    rows=get(p)
    assert [q["id"]for q in rows]==list(range(meta["records"]))
    file_id=np.array([q["unit"]for q in rows])
    assert np.array_equal(np.unique(file_id),np.arange(meta["units"]))
    assert np.array_equal(file_id[d["record"]],d["unit"])
    u,i=np.unique([q["proof"]["initial"]for q in rows],return_inverse=True)
    assert len(u)==meta["unique"]
    return dict(file_id=file_id,init_id=i.ravel())


def by_group(d,ids):
    assert ids.shape==(d.shape[2],)
    a=np.unique(ids)
    assert np.array_equal(a,np.arange(len(a)))
    o=np.zeros((*d.shape[:2],len(a),*d.shape[3:]),dtype=d.dtype)
    for j,k in enumerate(ids):o[:,:,k]+=d[:,:,j]
    return o


def analysis(dest,reps=10000):
    scores=[]
    changes=[]
    sensitivity=[]
    for tick in TICKS:
        raw={}
        ids={}
        for panel in PANELS:
            with np.load(dest/f"{panel}{tick}.npz",allow_pickle=False) as f:
                raw[panel]=f["cost"]
                if panel in ("Active","Reaction"):
                    ids[panel]=(f["file_id"],f["init_id"])
            for tag in ("all","gap4","gap8","gap14"):
                scores.extend(diagnostics(collapse(raw[panel],tag),tick,tag,panel,METHODS))
        for i,mode in enumerate(("file","row","initial")):
            tables=dict(raw)
            for p in ids:
                if i==1 and p=="Reaction":tables[p]=regroup(raw[p],p,True)
                else:tables[p]=by_group(raw[p],ids[p][int(i==2)])
            sizes={p:x.shape[2]for p,x in tables.items()}
            if i<2:assert sizes==dict(zip(PANELS,UNITS))|{"Reaction":20 if i else 6}
            sample=design(reps=reps,seed=5497513+i,sizes=sizes)
            for tag in DEEP:
                data=np.stack([results(sample,p,collapse(tables[p],tag),METHODS)for p in PANELS])
                if not i:scores.extend(macro(data,tick,tag,METHODS))
                records=sensitivity if i==2 else changes
                records.extend(contrast(data,tick,tag,mode,NOMINEE,REFERENCES,METHODS,PANELS))
                del data
    return scores,changes,sensitivity


def assess(changes,eligible):
    def rule(contrast):
        group=[r for r in changes if r["method"]==NOMINEE and r["reference"]==contrast]
        assert len(group)==len(DEEP)*len(TICKS)*2*(1+len(PANELS))
        winners=[]
        for panel in PANELS:
            trials=[v for v in group if v["panel"]==panel and v["subset"]=="all" and v["cluster"]=="file"]
            assert len(trials)==2
            if all(v["lo_pc"]>0 for v in trials):winners.append(panel)
        main=[q for q in group if q["panel"]=="Macro"]
        assert len(main)==8
        return dict(passed=bool(eligible and len(winners)>=2 and all(q["passed"]for q in main)),
                    wins=winners,macro=main)
    support=[r for r in changes if r["panel"]=="Macro" and r["subset"]=="all"
             and r["method"]==NOMINEE and r["reference"] in KEYS]
    assert len(support)==16
    mech=bool(eligible and all(r["lo_pc"]>0 for r in support))
    prior,full=map(rule,GROUPS)
    return dict(eligible=bool(eligible),prior=prior,all_methods=full,mechanism=mech,
                passed=bool(prior["passed"] and full["passed"] and mech),support=support)


def describe(y,v,select):
    """Sufficient statistics on each native interval or pitch and gap."""
    low=parts(y)[1]
    shape=y-y.mean(-1,keepdims=True)
    c=v-v.mean(-1,keepdims=True)
    bands=parts(v)[1]
    def rms(x):return np.linalg.norm(x,axis=-1)/4.
    # Arrays all have axes layout and window. Dot products use energy units.
    a=rms(shape-c)
    b=rms(y-v)
    f=rms(low-bands)
    t=rms(shape)**2
    z=rms(low)
    q=rms(bands)**2
    inner=(bands*low).sum(-1)/16.
    for level,gap,mask,keep in select:
        def su(z):return z[mask][:,keep].sum()
        n=mask.sum()
        yield np.array([su(a),su(b),su(f),n*rms(shape)[keep].sum(),n*rms(y)[keep].sum(),
                        n*z[keep].sum(),n*t[keep].sum(),n*(z[keep]**2).sum(),su(q),su(inner)])


def reduce(dest,blind,src,ans,panel,tick):
    meta=get(src/"manifest.json")[panel]
    f=ans/(panel+"Answer.npz")
    assert stamp(f)==meta["targets"]
    y=loads(f,"target").astype("d")
    assert y.shape==(meta["windows"],16)
    d=read(src,panel)
    index=indices(ans,panel,meta,d) if panel in ("Reaction","Active")else {}
    ids=d["record"] if index else d["unit"]
    units,g=np.unique(ids,return_inverse=True)
    size=len(units)
    assert size==(meta["records"] if index else meta["units"])
    if panel=="Reaction":
        assert np.array_equal(units,np.arange(120))
        assert (d["record"]//20==d["unit"]).all()
    gaps=np.array([l.gap for l in PRIMARY])
    select=[(int(s),j,(gaps>0 if not j else gaps==j),d["scale"]==s)
            for s in np.unique(d["scale"])for j in (0,*GAPS)]
    table=[]
    out=np.empty((8,len(METHODS),size,len(GAPS),5),dtype="d")
    for j,k in enumerate(METHODS):
        info=[]
        for s in range(1 if k in KINDS else 8):
            home=blind/("cpu"if k in KINDS else str(s))
            obj=(get(home/(panel+".json"))["data"][k] if k in KINDS
                 else get(home/(tick+k+".json"))["data"][panel])
            z=verified(home,obj).astype("d")
            out[s,j]=compress(stats(y,z),g.ravel(),size)
            info.append(list(describe(y,z,select)))
        if k in KINDS:out[1:,j]=out[0,j]
        div=lambda a,b:float(a/b) if b>0 else None
        for (lev,gap,mask,keep),v in zip(select,np.mean(info,axis=0)):
            a,b,f,x,y0,z,t,s,q,dot=v
            table.append(dict(panel=panel,method=k,tick=tick,scale=lev,gap=gap,windows=int(keep.sum()),
                         spatial=div(a,x),full=div(b,y0),first=div(f,z),share=div(s,t),
                         cosine=div(dot,np.sqrt(s*q)),amplitude=div(np.sqrt(q),np.sqrt(s))))
    assert np.isfinite(out).all()
    h=pack(dest/(panel+tick+".npz"),cost=out,unit=units,**index)
    print("summed",panel,tick,h,flush=True)
    return h,table


def run(dest,blind,train,src,base,more,witness,archive,ans,key):
    assert stamp(blind/"sealed.json")==key
    seal(blind,train,src,base,more,witness,archive)
    assert stamp(blind/"sealed.json")==key
    meta=get(src/"manifest.json")
    assert set(meta)==set(PANELS)
    clean=all(m["matched"]==0 and m.get("unique",m["records"])==m["records"]
              and m.get("blocks",m["records"])==m["records"]for m in meta.values())
    files={}
    breakdown=[]
    for k in PANELS:
        for t in TICKS:
            files[k+t],detail=reduce(dest,blind,src,ans,k,t)
            breakdown+=detail
    scores,changes,sensitivity=analysis(dest)
    rows(dest/"sensitivity.csv",sensitivity)
    rows(dest/"costs.csv",list(costs(witness,base,more,blind,extension(train,archive))))
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",changes)
    rows(dest/"scales.csv",breakdown)
    decision=assess(changes,clean)
    put(dest/"decision.json",dict(seal=key,panels=files,order=METHODS,**decision))
    print("passed",decision["passed"],"mechanism",decision["mechanism"],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:10]),sys.argv[10])
