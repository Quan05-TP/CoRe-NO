"""Paired trajectory and synchronized calendar estimates. A new rival is selected inside each draw."""
from pathlib import Path
import sys,itertools
import numpy as np
import torch
from reach53.budget import configure
from .ledger66 import (ar,table,save,sealed,FORE,ORD,STATS,INDEPENDENT,RED,MODEL,STRATEGY,EXPANDED,
     PRIMARY,POLICY,TRAIN,LEARN,ANALYTIC,LINEAR,BOUNDARY,WAVE,TRAINED,PANELS,NATURAL,GAPS,UNITS,
     TICKS,SLOTS,SEEDS,NAMES,N)
from .reduce66 import load,BENCH
from .report import read
from . import layer66
from .match66 import REFERENCE,H53

DRAWS=10000
PRNG=6639051
VIEWS=("paid","decision","joint")
ALL=tuple(k+"+"+a for k,a in itertools.product(MODEL,STRATEGY))
MACRO=("Three","Earth")
CONDITIONS=MACRO+PANELS
WEIGHTS=np.array([[1./3,1./3,1./3],[0.,.5,.5]])
SINGLE="Single"


def names(view):
    if view=="joint":return ALL
    if view=="decision":return EXPANDED
    assert view in ("paid",*NAMES)
    return MODEL


def cost_grid(home,key):
    doc,lock=sealed(home,key)
    rows=list(read(home/FORE/"latency.csv",doc["time"]))
    act=list(read(home/ORD/"policy.csv",lock["tables"]["policy.csv"]))
    assert len(rows)==3648 and len(act)==96
    def throughput(subset,keys):
        return 1.e6*sum(sum(float(r[k])for k in keys)for r in subset)/sum(int(r["n"])for r in subset)
    def predict(k):
        base="Gradient" if k in WAVE+BOUNDARY else k
        fields=("seconds",)+(("wave",)if k in WAVE else ("boundary",)if k in BOUNDARY else ())
        subset=[q for q in rows if q["reader"]==base]
        assert len(subset)==96
        return throughput(subset,fields)
    cost={k:predict(k)for k in TRAINED+BOUNDARY+WAVE}
    decide={k:throughput(act,(k,))for k in LEARN}
    budget=cost[PRIMARY]+decide[POLICY]
    fast=[k for k,v in cost.items()if k!=PRIMARY and v<=cost[PRIMARY]]
    end=[m+"+"+k for m,v in cost.items()for k,e in decide.items()if v+e<=budget and (m,k)!=(PRIMARY,POLICY)]
    return dict(read=cost,choose=decide,fast=fast,end=end)


def groups(view,speed):
    ns=names(view)
    other=tuple(n for n in ns[1:]if n!="Hindsight")
    res={"Envelope":other}
    if view=="joint":
        candidates=[("Gradient","Back"),("OneSweep","Back"),("Trace","Back"),("AKR","Back"),
                    ("ProfileMedian","LayerValue"),("Witness","Regret"),("NoAnchor","Back"),("Resolve","Tangent"),
                    ("WaveSet","Diameter"),("NoCarrier","Diameter"),("Boundary","MinUpper"),
                    ("NoDispersion","LowEnergy"),("ExactH53","Back")]
        res.update(AllFixed=tuple(k for k in other if k.split("+")[1]in NAMES),
                   Prior=tuple(k for k in other if k.split("+")[0]not in TRAIN and
                               k.split("+")[1]not in layer66.NEW),
                   MatchedTraining=tuple(k for k in other if k.split("+")[0]in TRAINED and
                                             k.split("+")[1]in LEARN),
                   BothDifferent=tuple(k for k in other if k.split("+")[0]!=PRIMARY and
                                           k.split("+")[1]!=POLICY))
        if speed["end"]:res["Latency"]=tuple(speed["end"])
        for m,k in candidates:res[m+"+"+k]=(m+"+"+k,)
    else:
        if view=="decision":
            res.update(Fixed=NAMES,Learned=LEARN[1:],Controls=layer66.CONTROL,
                      Ablations=layer66.NEW[1:],Analytic=ANALYTIC,Feasible=STRATEGY[1:])
        else:
            res.update(Previous=REFERENCE,Established=H53,Analytic=LINEAR,MatchedTraining=TRAINED[1:],
                 Earlier=REFERENCE+LINEAR+BOUNDARY+WAVE,Ablations=TRAIN[1:],Propagation=BOUNDARY+WAVE)
            if speed["fast"]:res["Latency"]=tuple(speed["fast"])
        for k in ns[1:]:
            assert k not in res
            res[k]=(k,)
    assert all(q and all(k in ns and k!=ns[0]for k in q)for q in res.values())
    return res


def weights(override=None,draws=DRAWS):
    rng=np.random.default_rng(PRNG)
    def draw(n):
        boot=rng.multinomial(n,np.ones(n)/n,size=draws)
        return np.vstack([np.ones((9,n)),boot]).astype("d")
    seeds=draw(8)
    seeds[1:9]=8*np.eye(8)
    count=override or UNITS
    sim=draw(count["Drop"])
    assert count["Air"]==count["Ocean"]
    earth=draw(count["Air"])
    return seeds/8.,dict(Drop=sim,Air=earth,Ocean=earth)


def terms(data,view):
    if view=="joint":return data["grid"].reshape(8,data["grid"].shape[1],len(ALL),2)
    if view=="decision":return data["decision"]
    index=0 if view=="paid"else STRATEGY.index(view)
    return data["grid"][:,:,:,index]


def batch(home,p,t,g,key):
    parts=[load(home,i,t,g,p,key)for i in SLOTS]
    assert all(np.array_equal(z["target"],parts[0]["target"])for z in parts)
    return {k:np.stack([z[k] for z in parts])for k in parts[0]}


def compute(data,view,seed,units,device="cuda"):
    def tt(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.double)
    x=terms(data,view)
    n=x.shape[1]
    m=len(names(view))
    assert x.shape==(8,n,m,2)and units.shape==(len(seed),n)
    target=data["target"][0]
    a,b=tt(seed),tt(units)
    den=tt(target)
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
            raw[:,EXPANDED.index("Matched")]=(u[:,:,None,None]*rate[:,:,:,None]*fixed).sum((1,2))
        out[start:start+len(u)]=(raw/(v@den)[:,None]).cpu().numpy()
    assert np.isfinite(out).all()
    per=x.sum(1)/target.sum(0)
    np.testing.assert_allclose(out[0],per.mean(0),rtol=1.e-8,atol=1.e-12)
    np.testing.assert_allclose(out[1:9],per,rtol=1.e-8,atol=1.e-12)
    return out


def extend(x):
    assert x.shape[0]==len(PANELS)
    return np.concatenate((np.tensordot(WEIGHTS,x,axes=(1,0)),x),axis=0)

def evaluate(view,tick,gap,score,speed):
    ns=names(view)
    assert score.shape[0]==len(PANELS) and score.shape[2:]==(len(ns),2)
    assert np.isfinite(score).all() and (score>=0).all()
    lookup={k:i for i,k in enumerate(ns)}
    method=extend(score[:,:,0])
    ctx=dict(gap=gap,view=view,clock=tick)
    rows=[]
    effects=[]
    seeds=[]
    for p,x in zip(CONDITIONS,extend(score[:,0])):
        rank=0
        for i in np.argsort(x[:,0],kind="stable"):
            ordinary=ns[i]!="Hindsight"
            if ordinary:rank+=1
            rows.append(dict(**ctx,panel=p,method=ns[i],rank=rank if ordinary else "",
                           center=x[i,0],full=x[i,1]))

    def compare(ref,z,keys):
        assert z.shape==method.shape and (z>0).all()
        gain=100*(1.-method[:,:,0]/z[:,:,0])
        ratio=method[:,:,1]/z[:,:,1]
        lo,hi,s0,s1=np.quantile(gain[:,9:],[.025,.975,.025/3,1.-.025/3],axis=1)
        rf,rt=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(CONDITIONS):
            rec=dict(**ctx,panel=p,method=ns[0],reference=ref)
            effects.append(dict(**rec,best=keys[i][0],best_full=keys[i][1],
               center=method[i,0,0],other=z[i,0,0],gain=gain[i,0],low=lo[i],high=hi[i],
               low_sim=s0[i],high_sim=s1[i],wins=int((gain[i,1:9]>0.).sum()),
               full=method[i,0,1],other_full=z[i,0,1],ratio=ratio[i,0],
               ratio_low=rf[i],ratio_high=rt[i]))
            if view in VIEWS:
                seeds.extend(dict(**rec,seed=SEEDS[k],gain=gain[i,k+1],
                                  ratio=ratio[i,k+1])for k in SLOTS)

    for name,subset in groups(view,speed).items():
        ix=[lookup[k]for k in subset]
        best=np.full_like(score[:,:,0],np.inf)
        common=np.full_like(best[:2],np.inf)
        # Pointwise best for each metric. The full guard uses its own strongest opponent.
        for j in range(0,len(ix),48):
            part=np.take(score,ix[j:j+48],axis=2)
            np.minimum(best,part.min(axis=2),out=best)
            if name=="Envelope":
                first=(part[0]+part[1]+part[2])/3.
                family=.5*(part[1]+part[2])
                for i,x in enumerate((first,family)):
                    np.minimum(common[i],x.min(1),out=common[i])
        pts=np.take(score[:,0],ix,axis=1)
        winners=[tuple(subset[k]for k in pair)for pair in np.argmin(extend(pts),axis=1)]
        label=winners.copy()
        for j in range(len(MACRO)):
            label[j]=tuple("|".join(winners[CONDITIONS.index(p)][k]for p,v in zip(NATURAL,WEIGHTS[j]) if v>0.)
                             for k in (0,1))
        compare(name,extend(best),label)
        if name=="Envelope":compare(SINGLE,np.concatenate((common,best)),winners)
    return rows,effects,seeds


def deletion(data,view,g,tick,p):
    """Paired deletion of an entire file. Recompute the matched frequency and winner."""
    ns=names(view)
    eligible=np.array([i for i,k in enumerate(ns)if i>0 and k!="Hindsight"])
    den=data["target"][0]
    v=terms(data,view).mean(0)
    keep=v.sum(0,keepdims=True)-v
    total=den.sum(0,keepdims=True)-den
    if view=="decision":
        count=data["frequency"]
        fixed=data["fixed"]
        rate=count.sum(1,keepdims=True)-count
        rate/=rate.sum(-1,keepdims=True)
        rem=fixed.sum(1,keepdims=True)-fixed
        keep[:,EXPANDED.index("Matched")]=(rate[:,:,:,None]*rem).sum(2).mean(0)
    k=eligible[np.argmin(keep[:,eligible,0],axis=1)]
    out=[]
    for i,j in enumerate(k):
        our=keep[i,0,0]
        rival=keep[i,j,0]
        mass=total[i,0]
        out.append(dict(gap=g,panel=p,clock=tick,view=view,deleted=i,n=len(v),
             fraction=den[i,0]/den[:,0].sum(),reference=ns[j],
             score=our/mass if mass>0. else "",best=rival/mass if mass>0. else "",
             gain=100.*(1.-our/rival)if mass>0. and rival>0. else ""))
    return out


def run(home,dest,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    cost=cost_grid(home,key)
    # Shard both budgets and both distances. Each joint job occupies a card.
    g=GAPS[slot//4]
    t=TICKS[(slot%4)//2]
    views=("joint",)if slot%2 else ("paid","decision",*NAMES)
    seed,plan=weights()
    raw={p:batch(home,p,t,g,key)for p in PANELS}
    info={}
    root=dest/str(slot)
    for view in views:
        result=np.empty((len(PANELS),9+DRAWS,len(names(view)),2),"d")
        influence=[]
        for j,p in enumerate(PANELS):
            rows=raw[p]
            result[j]=compute(rows,view,seed,plan[p])
            if view in VIEWS:influence.extend(deletion(rows,view,g,t,p))
        a,b,c=evaluate(view,t,g,result,cost)
        del result
        for kind,items in (("ranks",a),("effects",b),("seeds",c),("influence",influence)):
            if not items:continue
            file=root/(view+"_"+kind+".csv")
            table(file,items)
            info[file.name]=ar.stamp(file)
        print("complete",slot,g,t,view,len(a),len(b),flush=True)
    ar.put(root/"proof.json",dict(seal=key,slot=slot,gap=g,clock=t,files=info,prng=PRNG,
                   draws=DRAWS,cost=cost,views=views,
                   inputs=[ar.stamp(home/RED/str(j)/"proof.json")for j in SLOTS]))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    assert job==STATS
    run(Path(root),Path(job),int(i),key)
