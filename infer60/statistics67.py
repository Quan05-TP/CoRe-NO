"""Paired, clustered H67 inference. Reselect both kinds of rival inside every draw."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
import torch
from reach53.budget import configure
from .ledger67 import (ar,table,sealed,split,SPLIT,FORE,ORD,STATS,RED,MODEL,STRATEGY,PRIMARY,
       POLICY,TRAIN,LEARN,LINEAR,BOUNDARY,WAVE,TRAINED,HISTORY,MAIN,GAPS,RUNS,TICKS,SLOTS,
       SEEDS,NAMES,N,PANELS,ANALYTIC)
from .report import read
from .match67 import REFERENCE,H53
from .reduce67 import books,TRACKS,PACK,PAST,TAIL,load
from .adapt67 import DECISIONS,OTHERS,CANDIDATES,METHODS,ANCHORS
from . import layer67

DRAWS=10000
PRNG=6739051
VIEWS=("paid","decision","joint")
PRIMARY_PANEL="Primary"
MACRO=(PRIMARY_PANEL,"Four")
CLUSTERS=("Seed","Parameter")
WEIGHTS=np.array([[.5,.5,0.,0.],[.25,.25,.25,.25]])
CONDITIONS=MACRO+HISTORY
JOBS=tuple(product(TRACKS,TICKS,GAPS))


def names(view,track):
    m,a=books(track)
    if view=="joint":return tuple(r+"+"+k for r,k in product(m,a))
    if view=="decision":return a+TAIL
    assert view=="paid" or view in NAMES
    return m


def cost_grid(home,key):
    doc,lock=sealed(home,key)
    rows=list(read(home/FORE/"latency.csv",doc["time"]))
    act=list(read(home/ORD/"policy.csv",lock["tables"]["policy.csv"]))
    assert len(rows)==7360 and len(act)==160
    def throughput(subset,keys):
        return 1.e6*sum(sum(float(r[k])for k in keys)for r in subset)/sum(int(r["n"])for r in subset)
    def predict(k):
        base="Gradient" if k in WAVE+BOUNDARY else k
        fields=("seconds",)+(("wave",)if k in WAVE else ("boundary",)if k in BOUNDARY else ())
        subset=[q for q in rows if q["reader"]==base]
        assert len(subset)==160
        return throughput(subset,fields)
    cost={k:predict(k)for k in TRAINED+BOUNDARY+WAVE}
    decide={k:throughput(act,(k,))for k in LEARN}
    budget=cost[PRIMARY]+decide[POLICY]
    fast=[k for k,v in cost.items()if k!=PRIMARY and v<=cost[PRIMARY]]
    end=[m+"+"+k for m,v in cost.items()for k,e in decide.items()if v+e<=budget and (m,k)!=(PRIMARY,POLICY)]
    return dict(read=cost,choose=decide,fast=fast,end=end)


def groups(view,track,speed):
    ns=names(view,track)
    other=tuple(n for n in ns[1:]if n!="Hindsight")
    r={"Envelope":other}
    if view=="joint":
        m,a=books(track)
        r.update(AllFixed=tuple(k for k in other if k.split("+")[1]in NAMES),
             BothDifferent=tuple(k for k in other if k.split("+")[0]!=m[0]and k.split("+")[1]!=a[0]),
             MatchedTraining=tuple(k for k in other if k.split("+")[0]in TRAINED and k.split("+")[1]in LEARN))
        if track==PACK:
            r["Prior"]=tuple(k for k in other if k.split("+")[0]not in TRAIN and k.split("+")[1]not in layer67.NEW)
            if speed["end"]:r["Latency"]=tuple(speed["end"])
        else:
            r["BankAlternatives"]=tuple(k for k in other if k.split("+")[0]in OTHERS and k.split("+")[1]in DECISIONS)
            r["PacketAlternatives"]=tuple(u+"+"+v for u,v in product(MODEL,STRATEGY))
        for u,v in (("Gradient","Back"),("Trace","Back"),("AKR","Back"),("Interleave","Intercept"),
                     ("ProfileMedian","LayerValue"),(PRIMARY,POLICY),("GuardGradient","HistoryFixed")):
            k=u+"+"+v
            if k in other:r[k]=(k,)
    elif view=="decision":
        r.update(Fixed=NAMES,Learned=tuple(k for k in LEARN if k!=ns[0]),
           Controls=layer67.CONTROL,Analytic=ANALYTIC,Feasible=books(track)[1][1:])
        if track==PAST:r.update(HistoricalChoices=DECISIONS[1:],PacketChoices=STRATEGY)
        else:r.update(Ablations=layer67.NEW[1:])
    else:
        r.update(Established=H53,Analytic=LINEAR,Earlier=REFERENCE+LINEAR+BOUNDARY+WAVE,
            MatchedTraining=tuple(u for u in TRAINED if u!=ns[0]))
        if track==PACK:
            r.update(Previous=REFERENCE,Ablations=TRAIN[1:])
            if speed["fast"]:r["Latency"]=tuple(speed["fast"])
        else:r.update(AdaptedAnchors=OTHERS,PacketOnly=MODEL,SupportBank=CANDIDATES,
             AllHistory=METHODS[1:])
    if view in ("paid","decision"):
        for k in ns[1:]:
            assert k not in r,k
            r[k]=(k,)
    elif view in NAMES:
        for k in ("Gradient","AKR","Trace","Interleave","Zero","NoHistory","NoPairing","NoSideTest"):
            if k in other:r[k]=(k,)
    available=set(ns[1:])
    assert all(q and set(q)<=available for q in r.values())
    return r


def identities(home):
    meta={}
    for p in PANELS:
        data=ar.get(home/SPLIT/(p+".json"))
        assert [d["run"]for d in data]==list(range(RUNS[p]))
        meta[p]=[v["metadata"]for v in data]
    return meta


def weights(meta,draws=DRAWS):
    rng=np.random.default_rng(PRNG)
    def draw(n):
        boot=rng.multinomial(n,np.ones(n)/n,size=draws)
        return np.vstack([np.ones((9,n)),boot]).astype("d")
    def groups_by(p,k):
        values=[str(d[k])for d in meta[p]]
        codes=[sorted(set(values)).index(x) for x in values]
        return draw(max(codes)+1)[:,codes]
    seeds=draw(8)
    seeds[1:9]=8*np.eye(8)
    q={}
    q["Sphere"]=groups_by("Sphere","group")
    families=[d["family"]for d in meta["Channel"]]
    q["Channel"]=np.zeros((draws+9,len(families)))
    for k in sorted(set(families)):
        ix=np.flatnonzero(np.array(families)==k)
        q["Channel"][:,ix]=draw(len(ix))
    for p in ("Wake","Accretion","Source"):q[p]=groups_by(p,"group")
    v=dict(q,Sphere=groups_by("Sphere","family"))
    return seeds/8.,dict(Seed=q,Parameter=v)


def terms(data,view,track):
    if view=="joint":return data["grid"].reshape(8,data["grid"].shape[1],-1,2)
    if view=="decision":return data["decision"]
    index=0 if view=="paid"else books(track)[1].index(view)
    return data["grid"][:,:,:,index]


def batch(home,p,t,g,key,track):
    parts=[load(home,i,t,g,p,key,track)for i in SLOTS]
    assert all(np.array_equal(z["target"],parts[0]["target"])for z in parts)
    return {k:np.stack([z[k]for z in parts])for k in parts[0]}


def compute(data,view,track,seed,units,device="cuda"):
    def tt(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.double)
    x=terms(data,view,track)
    n=x.shape[1]
    m=len(names(view,track))
    assert x.shape==(8,n,m,2)and units.shape==(len(seed),n)
    target=data["target"][0]
    a,b=tt(seed),tt(units)
    den=tt(target)
    if not ((b@den)>0.).all():
        raise ValueError("Undefined relative score: zero truth mass in panel or resampled block, no gate passed")
    num=tt(x.reshape(8*n,m*2))
    if view=="decision":
        freq=tt(data["frequency"].transpose(1,0,2).reshape(n,8*N))
        costs=tt(data["fixed"].transpose(1,0,2,3).reshape(n,8*N*2))
    out=np.empty((len(seed),m,2),"d")
    for start in range(0,len(seed),512):
        u=a[start:start+512]
        v=b[start:start+512]
        q=(u[:,:,None]*v[:,None]).reshape(len(u),-1)
        raw=(q@num).view(len(u),m,2)
        if view=="decision":
            rate=(v@freq).view(len(u),8,N)
            rate/=rate.sum(-1,True)
            fixed=(v@costs).view(len(u),8,N,2)
            raw[:,-2]=(u[:,:,None,None]*rate[:,:,:,None]*fixed).sum((1,2))
        out[start:start+len(u)]=(raw/(v@den)[:,None]).cpu().numpy()
    assert np.isfinite(out).all() and (out>=0.).all()
    per=x.sum(1)/target.sum(0)
    np.testing.assert_allclose(out[0],per.mean(0),rtol=1.e-8,atol=1.e-12)
    np.testing.assert_allclose(out[1:9],per,rtol=1.e-8,atol=1.e-12)
    return out

def extend(x):
    if len(x)==1:return x
    assert len(x)==4
    return np.concatenate((np.tensordot(WEIGHTS,x,axes=(1,0)),x),axis=0)


def evaluate(track,view,tick,gap,score,speed,cluster,source=False):
    ns=names(view,track)
    panels=("Source",)if source else CONDITIONS
    assert score.shape[0]==(1 if source else 4) and score.shape[2:]==(len(ns),2)
    assert np.isfinite(score).all() and (score>=0).all()
    lookup={k:i for i,k in enumerate(ns)}
    data=extend(score[:,:9])
    method=extend(score[:,:,0])
    ctx=dict(track=track,gap=gap,view=view,clock=tick)
    ranks=[]
    effects=[]
    seeds=[]
    if cluster=="Seed":
        ordinary=np.array([k!="Hindsight" for k in ns])
        for p,x in zip(panels,data):
            ordered=[np.sort(x[0,ordinary,k])for k in range(2)]
            ranks2=[np.searchsorted(ordered[k],x[0,:,k],"left")+1 for k in range(2)]
            wins=(x[1:,:,0]>x[1:,:1,0]).sum(0)
            for i in np.argsort(x[0,:,0],kind="stable"):
                ranks.append(dict(**ctx,panel=p,method=ns[i],rank=ranks2[0][i] if ordinary[i]else "",
                       rank_full=ranks2[1][i]if ordinary[i]else "",center=x[0,i,0],full=x[0,i,1],
                       wins_over_it=wins[i]))

    def compare(ref,z,keys):
        assert z.shape==method.shape
        if not (z>0.).all():
            raise ValueError(f"Zero comparator denominator for {ctx}, {ref}. Report undefined interval.")
        gain=100*(1.-method[:,:,0]/z[:,:,0])
        ratio=method[:,:,1]/z[:,:,1]
        lo,hi,s0,s1=np.quantile(gain[:,9:],[.025,.975,.0125,.9875],axis=1)
        rf,rt=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(panels):
            # The second assumption changes only Sphere and its two macro averages.
            if cluster=="Parameter" and p not in ("Sphere",*MACRO):continue
            rec=dict(**ctx,panel=p,method=ns[0],reference=ref)
            effects.append(dict(**rec,cluster=cluster,best=keys[i][0],best_full=keys[i][1],
               center=method[i,0,0],other=z[i,0,0],gain=gain[i,0],low=lo[i],high=hi[i],
               low_sim=s0[i],high_sim=s1[i],wins=int((gain[i,1:9]>0.).sum()),
               full=method[i,0,1],other_full=z[i,0,1],ratio=ratio[i,0],
               ratio_low=rf[i],ratio_high=rt[i]))
            if view in VIEWS and cluster=="Seed":
                seeds.extend(dict(**rec,seed=SEEDS[k],center=method[i,k+1,0],other=z[i,k+1,0],
                                  gain=gain[i,k+1],ratio=ratio[i,k+1])for k in SLOTS)

    for name,subset in groups(view,track,speed).items():
        ix=[lookup[k]for k in subset]
        best=np.full_like(score[:,:,0],np.inf)
        common=np.full_like(best[:2],np.inf)
        for j in range(0,len(ix),48):
            part=np.take(score,ix[j:j+48],axis=2)
            np.minimum(best,part.min(axis=2),out=best)
            if name=="Envelope" and not source:
                for i,x in enumerate(((part[0]+part[1])*.5,part.mean(0))):
                    np.minimum(common[i],x.min(1),out=common[i])
        pts=np.take(score[:,0],ix,axis=1)
        winners=[tuple(subset[k]for k in pair)for pair in np.argmin(extend(pts),axis=1)]
        label=winners.copy()
        if not source:
            for j in range(len(MACRO)):
                label[j]=tuple("|".join(winners[CONDITIONS.index(p)][k]for p,v in zip(HISTORY,WEIGHTS[j])if v>0.)
                               for k in (0,1))
        compare(name,extend(best),label)
        if name=="Envelope":compare("Single",best if source else np.concatenate((common,best)),winners)
    return ranks,effects,seeds


def deletion(data,track,view,g,tick,p,meta,cluster):
    """Recalculate both the matched-frequency challenger and the winner."""
    ns=names(view,track)
    eligible=np.array([i for i,k in enumerate(ns)if i>0 and k!="Hindsight"])
    den=data["target"][0]
    v=terms(data,view,track).mean(0)
    keys=[str(q["family"if cluster=="Parameter"else "group"])for q in meta[p]]
    out=[]
    for i,label in enumerate(sorted(set(keys))):
        drop=np.array(keys)==label
        keep=v[~drop].sum(0)
        mass=den[~drop,0].sum()
        if view=="decision":
            rate=data["frequency"][:,~drop].sum(1)
            rate/=rate.sum(-1,keepdims=True)
            rem=data["fixed"][:,~drop].sum(1)
            keep[-2]=(rate[:,:,None]*rem).sum(1).mean(0)
        j=eligible[keep[eligible,0].argmin()]
        our=keep[0,0]
        rival=keep[j,0]
        out.append(dict(track=track,gap=g,panel=p,clock=tick,view=view,cluster=cluster,deleted=i,
               count=int(drop.sum()),n=len(v),fraction=den[drop,0].sum()/den[:,0].sum(),reference=ns[j],
               score=our/mass if mass>0. else "",best=rival/mass if mass>0. else "",
               gain=100.*(1.-our/rival)if mass>0. and rival>0. else ""))
    return out

def run(home,dest,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    split(home)
    speed=cost_grid(home,key)
    track,t,g=JOBS[slot]
    meta=identities(home)
    seed,draws=weights(meta)
    raw={p:batch(home,p,t,g,key,track)for p in HISTORY}
    short=8 if g==14 else 4
    if track==PACK:raw["Source"]=batch(home,"Source",t,short,key,track)
    info={}
    root=dest/str(slot)
    for view in (*VIEWS,*NAMES):
        def calc(p,c):return compute(raw[p],view,track,seed,draws[c][p])
        result=np.empty((len(HISTORY),9+DRAWS,len(names(view,track)),2),"d")
        for j,p in enumerate(HISTORY):result[j]=calc(p,"Seed")
        a,b,c=evaluate(track,view,t,g,result,speed,"Seed")
        result[0]=calc("Sphere","Parameter")
        b.extend(evaluate(track,view,t,g,result,speed,"Parameter")[1])
        del result
        if track==PACK:
            rows=evaluate(track,view,t,short,calc("Source","Seed")[None],speed,"Seed",True)
            for k,r in zip((a,b,c),rows):k.extend(r)
        influence=[]
        if view in VIEWS:
            for p,data in raw.items():
                for cluster in (CLUSTERS if p=="Sphere" else ("Seed",)):
                    influence.extend(deletion(data,track,view,short if p=="Source"else g,t,p,meta,cluster))
        for kind,items in (("ranks",a),("effects",b),("seeds",c),("influence",influence)):
            if not items:continue
            file=root/(view+"_"+kind+".csv")
            table(file,items)
            info[file.name]=ar.stamp(file)
        print("complete",slot,track,g,t,view,len(a),len(b),flush=True)
    ar.put(root/"proof.json",dict(seal=key,slot=slot,track=track,gap=g,clock=t,files=info,prng=PRNG,
               draws=DRAWS,cost=speed,views=(*VIEWS,*NAMES),
               inputs=[ar.stamp(home/RED/str(s)/"proof.json")for s in SLOTS]))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    assert job==STATS
    run(Path(root),Path(job),int(i),key)
