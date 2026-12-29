"""Paired comparison of two exterior retrieval choices. No fitting here."""
import sys
from pathlib import Path
import numpy as np
from .archive import stamp,get,pack,put
from .fork_plan import (PANELS,UNITS,TICKS,LAYOUTS,READERS,NOMINEE,LEARNED,
                        ORDERS,RULES,public,open_set)
from .fork_blind import seal
from .metrics import loss
from .inference import design,panel_risks
from .span_score import rows

METHODS=RULES+("Hindsight","Zero")
SUBSETS=("all","gap4","gap8","gap14")
WEIGHTS=np.array([.25,.25,.5,0.])
MID=METHODS.index("Mid")
PAST=METHODS.index("Past")
PROPOSE=METHODS.index(NOMINEE)
CLASSES=("row","gap","origin","reader","selector")
COUNTS=("estimated_m","observed_m","estimated_d","observed_d","gain_sign","m_error","d_error")


def mode_cost(target,z,choices):
    # [layout, window, physical dimension]. Hindsight uses the truth
    # separately per endpoint. Uniform is expectation, never a noisy draw.
    v=loss(target[None,:,None].astype("d")-z)[...,:2]
    a,b=v[:,:,0],v[:,:,1]
    q=np.where(choices[...,None]>0,b[:,:,None],a[:,:,None])
    full=loss(target)[None,:,:2]
    ref=np.broadcast_to(full,a.shape)
    return np.concatenate([q,np.stack([.5*(a+b),np.minimum(a,b),ref],2)],2)


def combine(x,idx,k):
    out=np.zeros((k,x.shape[0],*x.shape[2:]),dtype=np.float64)
    np.add.at(out,idx,x.swapaxes(0,1))
    return out


def measure(y,z,prediction):
    a,b=z[:,:,0].astype("d"),z[:,:,1].astype("d")
    y=y.astype("d")[None]
    gain=loss(y-a)[...,0]-loss(y-b)[...,0]
    size=loss(a-b)[...,0]
    em,ed=prediction.astype("d").transpose(2,0,1)
    assert np.all(np.abs(gain)<=size+1.e-8*(1.+size))
    return np.stack((em,size,ed,gain,(ed>0)==(gain>0),np.abs(em-size),np.abs(ed-gain)),-1)


def reduce(root,dest,src,ans,panel,tick,first):
    info=get(src/"manifest.json")[panel]
    assert stamp(ans/(panel+"Answer.npz"))==info["targets"]
    y=open_set(ans,panel,"targets")["target"]
    q=public(src,panel)
    units,idx=np.unique(q["unit"],return_inverse=True)
    n=len(units)
    assert n==info["units"]
    layout=len(LAYOUTS)
    windows=info["windows"]
    assert y.shape==(windows,16)
    def read(f,key):
        with np.load(f,allow_pickle=False) as a:
            v=a[key][first:first+layout*windows]
        return v.reshape(layout,windows,*v.shape[1:])
    # Keep exact unit-by-layout sums separately from the action counts.
    costs=np.empty((8,2,2,n,layout,len(METHODS),2))
    freq=np.empty((8,2,n,layout,len(ORDERS)))
    moments=np.empty((8,2,n,layout,len(COUNTS)))
    idx=idx.reshape(-1)
    for i in range(8):
        d=root/str(i)
        for j,r in enumerate(READERS):
            f=d/(tick+r+"Order.npz")
            action=read(f,"order")
            estimates=read(f,"leverage")
            freq[i,j]=combine(action,idx,n)
            for k,reader in enumerate(READERS):
                z=read(d/(tick+reader+"Read.npz"),"pred")
                costs[i,j,k]=combine(mode_cost(y,z,action),idx,n)
                if j==k:moments[i,j]=combine(measure(y,z,estimates),idx,n)
    assert np.isfinite(costs).all()and np.isfinite(moments).all()
    h=pack(dest/(panel+tick+".npz"),cost=costs,freq=freq,unit=units,moments=moments,
           records=np.bincount(idx,minlength=n))
    print(panel,tick,h,flush=True)
    return h,first+layout*windows


def shuffled(plan,panel,d,counts,n):
    # Conditional expectation after permuting within each seed and layout.
    # Both the empirical action frequencies and the two sums used to price
    # them are recomputed for every cluster resample.
    assert d.shape[:3]==counts.shape
    samples=plan.panels[panel]
    first=d[:,:,:,MID,:]
    second=d[:,:,:,PAST,:]
    denom=d[0,:,:,-1,:].sum(1)
    sections=[]
    for start in range(0,len(samples),320):
        block=slice(start,start+320)
        b=samples[block]
        def roll(a):
            x=a.swapaxes(0,1)
            return (b@x.reshape(len(n),-1)).reshape(len(b),*x.shape[1:])
        share=roll(counts)/(b@n)[:,None,None]
        a=roll(first)
        c=roll(second)
        v=(a+share[...,None]*(c-a)).sum(2)
        val=(v*plan.seeds[block,:,None]).sum(1)/plan.count
        sections.append(val/(b@denom))
    return np.concatenate(sections)


def resample(plan,panel,v,freq,records,subset):
    j=[k for k,l in enumerate(LAYOUTS)if subset=="all" or subset==f"gap{l.gap}"]
    d=np.take(v,j,axis=2)
    y=d[0,:,:,-1].sum(1)
    a=d.sum(2).swapaxes(1,2)
    rates=panel_risks(plan,panel,a,y)
    shuffle=shuffled(plan,panel,d,np.take(freq[...,PROPOSE],j,axis=2),records)
    result=np.concatenate([rates,shuffle[:,None]],1)
    assert np.isfinite(result).all()
    return result


def effects(data,tick,subset,origin,reader):
    # First dimension is panel. Full-risk comparator reselected separately.
    methods=METHODS+("Permuted",)
    props={"All":tuple(k for k in RULES if k!=NOMINEE),
           "BestSchedule":("Mid","Past"),
           **{k:(k,)for k in methods if k not in (NOMINEE,"Zero","Hindsight")}}
    nominee=data[:,:,PROPOSE]
    for label,names in props.items():
        z=np.take(data,[methods.index(k)for k in names],axis=2)
        rival=z.min(2)
        best=np.argmin(z[:,0,:,0],axis=1)
        for tag,weights in [(p,w)for p,w in zip(PANELS,np.eye(4))]+[
                ("Pressure",np.array([.5,.5,0.,0.])),("Macro",WEIGHTS)]:
            a=np.einsum("p,psm->sm",weights,nominee)
            b=np.einsum("p,psm->sm",weights,rival)
            wins="|".join(names[v]for v,w in zip(best,weights)if w)
            gain=100.*(1.-a[:,0]/b[:,0])
            ratio=a[:,1]/b[:,1]
            low,high=np.quantile(gain[9:],[.025,.975])
            top=np.quantile(ratio[9:],.975)
            count=int((gain[1:9]>0).sum())
            yield dict(tick=tick,subset=subset,origin=origin,reader=reader,panel=tag,
                       reference=label,best=wins,spatial=a[0,0],other=b[0,0],gain_pc=gain[0],
                       lo_pc=low,hi_pc=high,wins=count,ratio=ratio[0],upper_ratio=top,
                       criterion=bool(low>0 and count>=6 and top<=1.01))


def details(raw,panel,tick):
    n=raw["records"].sum()
    for i,origin in enumerate(READERS):
        for j,l in enumerate(LAYOUTS):
            c=raw["moments"][:,i,:,j].sum((0,1))/(8*n)
            yield dict(panel=panel,tick=tick,origin=origin,gap=l.gap,spacing=l.spacing,
                       **dict(zip(COUNTS,c)),
                       **{k:raw["freq"][:,i,:,j,a].sum()/(8*n)for a,k in enumerate(ORDERS)})


def analysis(dest,reps=10000):
    scores=[]
    comparisons=[]
    orders=[]
    plan=design(reps,4823197,sizes=dict(zip(PANELS,UNITS)))
    for t in TICKS:
        raw={}
        for p in PANELS:
            with np.load(dest/(p+t+".npz"),allow_pickle=False)as doc:raw[p]=dict(doc)
            orders.extend(details(raw[p],p,t))
        for j,origin in enumerate(READERS):
            for k,reader in enumerate(READERS):
                for tag in SUBSETS:
                    fields=[]
                    for p in PANELS:
                        v=raw[p]["cost"][:,j,k]
                        z=resample(plan,p,v,raw[p]["freq"][:,j],raw[p]["records"],tag)
                        fields.append(z)
                    a=np.stack(fields)
                    part=list(effects(a,t,tag,origin,reader))
                    comparisons.extend(part)
                    panels=PANELS+("Pressure","Macro")
                    risk=np.concatenate([a[:,0],a[:2,0].mean(0,keepdims=True),
                                         np.einsum("p,pmt->mt",WEIGHTS,a[:,0])[None]],0)
                    for g,p in enumerate(panels):
                        for m,name in enumerate(METHODS+("Permuted",)):
                            scores.append(dict(tick=t,subset=tag,origin=origin,reader=reader,panel=p,
                                          method=name,spatial=risk[g,m,0],full=risk[g,m,1],eligible=name in RULES))
    return scores,comparisons,orders


def assess(effects,valid):
    primary=[z for z in effects if z["origin"]==z["reader"]==READERS[0] and z["subset"]=="gap14"]
    main=[q for q in primary if q["reference"]=="All"and q["panel"]=="Macro"]
    family=[q for q in primary if q["reference"]=="All"and q["panel"]in("Pressure","Rolls")]
    stability=[q for q in primary if q["reference"]in("Mid","Past","BestSchedule","Permuted")and q["panel"]=="Macro"]
    assert len(main)==2 and len(family)==4 and len(stability)==8
    passed=valid and all(q["criterion"]for q in main) and all(q["gain_pc"]>0 for q in family)
    passed=passed and all(q["lo_pc"]>0 for q in stability)
    return dict(valid=valid,passed=bool(passed),primary=main,families=family,stability=stability)


def ledger(train,blind):
    for i in range(8):
        folder=train/str(i)
        info=get(blind/str(i)/"orders.json")
        reads=get(blind/str(i)/"reads.json")
        generation=get(folder/"support.json")["seconds"]
        for k in READERS:
            for t in TICKS:
                f=folder/(k+"_"+t)
                bank=get(f/"bank.json")
                for name in LEARNED:
                    q=get(f/(name+".json"))
                    s=q["stats"]
                    yield dict(slot=i,tick=t,origin=k,selector=name,steps=s["used"][t][0],elapsed=s["used"][t][1],
                               seconds=s["seconds"],seed=s["seed"],parameters=s["parameters"],peak=s["peak_bytes"],
                               source_s_per_slot=generation,labels_s_per_bank=bank["seconds"],
                               policy_us=info["records"][t+k]["seconds"][name]*1.e6/info["rows"],
                               read_us=reads["records"][t+k]["seconds"]*1.e6/info["rows"],
                               bank=q["bank"],draw=s["draw"])


def run(dest,blind,train,src,base,bought,ans,key):
    assert stamp(blind/"sealed.json")==key
    lock=get(blind/"sealed.json")["locked"]
    seal(blind,train,src,base,bought,lock)
    assert stamp(blind/"sealed.json")==key
    meta=get(src/"manifest.json")
    valid=all(meta[p]["matched"]==0 and meta[p].get("unique",meta[p]["records"])==meta[p]["records"]
              for p in PANELS[:3])
    files={}
    for tick in TICKS:
        first=0
        for p in PANELS:
            files[p+tick],first=reduce(blind,dest,src,ans,p,tick,first)
        assert first==get(blind/"locked.json")["rows"]
    scores,changes,audit=analysis(dest)
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",changes)
    rows(dest/"orders.csv",audit)
    rows(dest/"costs.csv",list(ledger(train,blind)))
    verdict=assess(changes,valid)
    put(dest/"decision.json",dict(locked=lock,seal=key,order=METHODS,panels=files,**verdict))
    print("passed",verdict["passed"],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:8]),sys.argv[8])
