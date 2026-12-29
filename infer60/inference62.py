"""Paired resampling of files, simulation rows and initialization seeds."""
import csv,sys,itertools
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import NAMES
from .ledger62 import (TICKS,SEEDS,PANELS,MODEL,PRIMARY,STRATEGY,EXPANDED,UNITS,SLOTS,RED,
                STATS,FORE,LINEAR,TRAINED,PREVIOUS,ARMS,POLICY,ar,table,thefile,sealed)
from .ambiguity_policy import CANDIDATES,NEW as POLICIES,CONTROLS
from .geometry import NEW as CORRECTIONS
from .inference import groups as former
from .report import read

DRAWS=10000
PRNG=623987
VIEWS=("paid","decision","joint",*NAMES)
ALL=tuple(k+"+"+t for k,t in itertools.product(MODEL,STRATEGY))
MACRO={"Volume":PANELS[:3],"Plane":PANELS[3:],"Five":PANELS}
CONDITIONS=tuple(MACRO)+PANELS
COLUMNS=("center","full")
HIGHLIGHT=("Envelope","Single","Earlier","Previous","Established","Analytic","Latency",
          "Ablations","Gradient","OneSweep","Trace","NoAtom","NoRay","SelfScale","NoAnchor",
          "Boundary","Resolve","AKR","Zero","OnlyBase","OnlyLaw","WithoutCheck","Independent",
          "ExactH53","NoSplit","NoRegret","OneScale","Matched","Uniform","Fixed","Learned",
          "Back","Long","Even","Neutral","MinUpper","Tangent","Old_Tangent","OtherReader",
          "OtherPlan","AllFixed","BothDifferent","OldPlans")


def names(view):
    if view=="joint":return ALL
    if view=="decision":return EXPANDED
    return MODEL


def groups(view,fast):
    ns=names(view)
    other=tuple(n for n in ns[1:]if n!="Hindsight")
    result=dict(Envelope=other)
    if view=="joint":
        result["OtherReader"]=tuple(a for a in other if a.split("+")[0]!=PRIMARY)
        result["OtherPlan"]=tuple(a for a in other if a.split("+")[1]!=POLICY)
        result["BothDifferent"]=tuple(a for a in other if a.split("+")[1]!=POLICY and a.split("+")[0]!=PRIMARY)
        result["Previous"]=tuple(a for a in other if a.split("+")[0]in former("paid")["Previous"])
        result["Earlier"]=tuple(a for a in other if a.split("+")[0]in PREVIOUS)
        result["AllFixed"]=tuple(a for a in other if a.split("+")[1]in NAMES)
        for k in ("Gradient+Back","NoAnchor+Back","Boundary+MinUpper","Resolve+Old_Tangent",
                  "OneSweep+Old","NoAtom+Back","Witness+Back","AKR+Back","Trace+Back"):
            result[k]=(k,)
    else:
        if view=="decision":
            result.update(Fixed=NAMES,Learned=CANDIDATES[1:],
                          OldPlans=tuple("Old_"+k for k in CONTROLS),
                          Analytic=STRATEGY[-12:]+("MinUpper","Genie","WithinPlan","Diversity"),
                          Ablations=POLICIES[1:],Previous=CONTROLS)
        else:
            result.update(Earlier=PREVIOUS,Previous=former("paid")["Previous"],
                          Established=former("paid")["Established"],Analytic=LINEAR,
                          Ablations=ARMS[1:],Latency=fast)
        for n in ns[1:]:result[n]=(n,)
    assert all(q and all(k in ns and k!=ns[0]for k in q)for q in result.values())
    return result


def speed(home,key):
    d,_=sealed(home,key)
    rows=list(read(home/FORE/"latency.csv",d["time"]))
    assert len(rows)==len(PANELS)*len(TRAINED)*16
    def seconds(name):
        use=[r for r in rows if r["reader"]==("Gradient"if name in CORRECTIONS else name)]
        assert len(use)==len(PANELS)*16
        return sum(float(r["seconds"])+(float(r["added"])if name in CORRECTIONS else 0.)
                  for r in use)/sum(int(r["n"])for r in use)
    cost={k:seconds(k)for k in (*TRAINED,*CORRECTIONS)}
    return tuple(k for k,v in cost.items() if k!=PRIMARY and v<=cost[PRIMARY]),cost


def weights(override=None):
    rng=np.random.default_rng(PRNG)
    def draw(n):
        boot=rng.multinomial(n,np.ones(n)/n,size=DRAWS)
        return np.vstack([np.ones((9,n)),boot]).astype("d")
    seeds=draw(8)
    seeds[1:9]=8*np.eye(8)
    return seeds/8.,{p:draw((override or UNITS)[p])for p in PANELS}


def load(home,p,t,key):
    parts=[]
    for slot in SLOTS:
        folder=home/RED/str(slot)
        obj=ar.get(folder/"proof.json")
        assert obj["seal"]==key and obj["slot"]==slot
        parts.append(ar.load(thefile(folder,t+p),obj["files"][t+p]))
    assert all(np.array_equal(a["target"],parts[0]["target"])for a in parts)
    return {k:np.stack([v[k]for v in parts])for k in parts[0]}


def terms(data,view):
    if view=="joint":return data["grid"].reshape(8,data["grid"].shape[1],len(ALL),2)
    if view=="decision":return data["decision"]
    k=0 if view=="paid"else STRATEGY.index(view)
    return data["grid"][:,:,:,k]


def compute(data,view,seed,units,device="cuda"):
    def tt(q):return torch.tensor(np.ascontiguousarray(q),device=device,dtype=torch.double)
    x=terms(data,view)
    n=x.shape[1]
    m=len(names(view))
    assert x.shape==(8,n,m,2) and units.shape[1]==n
    target=data["target"][0]
    a,b=tt(seed),tt(units)
    den=tt(target)
    num=tt(x.reshape(8*n,m*2))
    if view=="decision":
        freq=tt(data["frequency"].transpose(1,0,2).reshape(n,8*6))
        costs=tt(data["fixed"].transpose(1,0,2,3).reshape(n,8*6*2))
    out=np.empty((len(seed),m,2),"d")
    for start in range(0,len(seed),512):
        u=a[start:start+512]
        v=b[start:start+512]
        q=(u[:,:,None]*v[:,None]).reshape(len(u),-1)
        raw=(q@num).view(len(u),m,2)
        if view=="decision":
            rate=(v@freq).view(len(u),8,6)
            rate/=rate.sum(-1,True)
            fixed=(v@costs).view(len(u),8,6,2)
            raw[:,EXPANDED.index("Matched")]=(u[:,:,None,None]*rate[:,:,:,None]*fixed).sum((1,2))
        out[start:start+len(u)]=(raw/(v@den)[:,None]).cpu().numpy()
    assert np.isfinite(out).all()
    per=x.sum(1)/target.sum(0)
    np.testing.assert_allclose(out[0],per.mean(0),rtol=1.e-8,atol=1.e-12)
    np.testing.assert_allclose(out[1:9],per,rtol=1.e-8,atol=1.e-12)
    return out


def extend(x):
    return np.concatenate([np.stack([x[:3].mean(0),x[3:].mean(0),x.mean(0)]),x],axis=0)


def evaluate(view,tick,score,fast):
    ns=names(view)
    assert score.shape==(5,9+DRAWS,len(ns),2) and np.isfinite(score).all()
    index={k:j for j,k in enumerate(ns)}
    values=extend(score[:,:,0])
    rows=[]
    effects=[]
    seeds=[]
    ctx=dict(view=view,clock=tick)
    for panel,x in zip(CONDITIONS,extend(score[:,0])):
        rank=0
        for k in np.argsort(x[:,0],kind="stable"):
            usable=ns[k]!="Hindsight"
            if usable:rank+=1
            rows.append(dict(**ctx,panel=panel,method=ns[k],rank=rank if usable else "",
                             center=x[k,0],full=x[k,1]))

    def compare(ref,z,keys):
        assert z.shape==values.shape and (z>0).all()
        gain=100*(1.-values[:,:,0]/z[:,:,0])
        ratio=values[:,:,1]/z[:,:,1]
        lo,hi,s0,s1=np.quantile(gain[:,9:],[.025,.975,.005,.995],axis=1)
        rf,rt=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for k,p in enumerate(CONDITIONS):
            rec=dict(**ctx,panel=p,method=ns[0],reference=ref)
            effects.append(dict(**rec,best=keys[k][0],best_full=keys[k][1],
                    center=values[k,0,0],other=z[k,0,0],gain=gain[k,0],
                    low=lo[k],high=hi[k],low_sim=s0[k],high_sim=s1[k],
                    wins=int((gain[k,1:9]>0.).sum()),full=values[k,0,1],other_full=z[k,0,1],
                    ratio=ratio[k,0],ratio_low=rf[k],ratio_high=rt[k]))
            if ref in HIGHLIGHT:
                seeds.extend(dict(**rec,seed=SEEDS[j],gain=gain[k,j+1],ratio=ratio[k,j+1])for j in SLOTS)

    for name,subset in groups(view,fast).items():
        ix=[index[k]for k in subset]
        best=np.full_like(score[:,:,0],np.inf)
        same=np.full_like(best[:3],np.inf)
        for j in range(0,len(ix),80):
            part=np.take(score,ix[j:j+80],axis=2)
            np.minimum(best,part.min(axis=2),out=best)
            if name=="Envelope":
                for i,sl in enumerate((slice(0,3),slice(3,5),slice(None))):
                    np.minimum(same[i],part[sl].mean(0).min(1),out=same[i])
        point=np.take(score[:,0],ix,axis=1)
        winners=[tuple(subset[k]for k in pair)for pair in np.argmin(extend(point),axis=1)]
        labels=winners.copy()
        for j,ps in enumerate(MACRO.values()):
            labels[j]=tuple("|".join(winners[CONDITIONS.index(p)][k]for p in ps)for k in (0,1))
        compare(name,extend(best),labels)
        if name=="Envelope":
            compare("Single",np.concatenate([same,best]),winners)
    return rows,effects,seeds


def influence(data,p,tick,view):
    assert view in ("paid","decision","joint")
    x=terms(data,view)
    den=data["target"][0]
    n=len(den)
    nom=names(view)
    keep=[k for k in range(1,len(nom))if nom[k]!="Hindsight"]
    # Explicitly reweight the matched independent policy for each deletion.
    y=x.mean(0)
    delta=y.sum(0,keepdims=True)-y
    if view=="decision":
        h=data["frequency"]
        rate=(h.sum(1,keepdims=True)-h).astype("d")
        rate/=rate.sum(2,keepdims=True)
        u=data["fixed"]
        delta[:,nom.index("Matched")]=(rate[:,:,:,None]*(u.sum(1,keepdims=True)-u)).sum(2).mean(0)
    mass=den.sum(0,keepdims=True)-den
    rows=[]
    for k in range(n):
        ok=(mass[k]>0).all()
        j=keep[np.argmin(delta[k,keep,0])]
        current=delta[k,0,0]
        baseline=delta[k,j,0]
        rec=dict(panel=p,clock=tick,view=view,deleted=k,n=n,
                 fraction=den[k,0]/den[:,0].sum(),reference=nom[j])
        rows.append(dict(**rec,score=current/mass[k,0] if ok else "",
                   best=baseline/mass[k,0] if ok else "",
                   gain=100*(1.-current/baseline)if ok and baseline>0 else ""))
    return rows


def run(home,job,slot,key):
    configure()
    assert torch.cuda.device_count()==1
    fast,seconds=speed(home,key)
    t=TICKS[slot//4]
    views=(("paid",),("decision",),("joint",),NAMES)[slot%4]
    seed,plan=weights()
    ledger={}
    folder=job/str(slot)
    for v in views:
        results=np.empty((5,9+DRAWS,len(names(v)),2),dtype="d")
        changes=[]
        for i,p in enumerate(PANELS):
            data=load(home,p,t,key)
            results[i]=compute(data,v,seed,plan[p])
            if v in ("paid","decision","joint"):changes.extend(influence(data,p,t,v))
            del data
        tables=evaluate(v,t,results,fast)
        del results
        for label,rows in zip(("ranks","effects","seeds","influence"),(*tables,changes)):
            if rows:
                file=folder/(v+"_"+label+".csv")
                table(file,rows)
                ledger[file.name]=ar.stamp(file)
        print("complete",slot,t,v,flush=True)
    ar.put(folder/"proof.json",dict(seal=key,clock=t,slot=slot,ledger=ledger,
               speed=seconds,fast=list(fast)))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,lane,home,key=sys.argv[1:]
    assert job==STATS
    run(Path(home),Path(job),int(lane),key)
