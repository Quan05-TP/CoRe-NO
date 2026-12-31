"""Clustered paired inference and transparent point estimates for H106.

Weights are shared across readers. For every draw we choose the best
single reader for the six studies jointly, and separately the best
reader on each study, after pooling repeated fits. This is conservative
for a deployable reader fixed before a new study arrives.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import reduce108 as r
from .registry import ar,table
s=r.s
PANELS=s.d.LABELS
MAIN=s.MAIN
COMPARISONS=tuple("H106_"+x for x in ("NoTransfer","NoState","NoScale","NoComponent",
    "NoInitial","NoCondition","NoMotion","Grid","Raw","MeanOnly","NoJoint"))+(
    "H89_Bridge","N81_Chart81","N91_Direct91","Ref_AKR","Ref_H53","Ref_Trace","Zero")
ALPHA=.05
DRAWS=10000
SEED=10807351
T=tuple(r.CLOCKS).index("time")
SIZE=400
FAMILIES=dict(Air=("Air",),Shallow=("Caps","Jets"),Cooling=("Cooling",),
              Dry=("Dry",),Phase=("Phase",))
CONFIGS=(("cluster",14,"time","center"),("run",14,"time","center"),
          ("alt",14,"time","center"),("cluster",14,"fixed","center"),
          ("cluster",14,"early","center"),("cluster",14,"time","full"),
          ("cluster",4,"time","center"),("cluster",4,"time","full"))


def weights(families):
    w=np.zeros(len(PANELS))
    for a in families.values():
        for p in a:w[PANELS.index(p)]+=1./len(families)/len(a)
    assert np.isclose(w.sum(),1.)
    return w


def aggregations():
    groups=dict(Five=weights(FAMILIES),Four=weights(
        dict(Air=("Air",),Geo=("Caps","Dry","Jets"),Cooling=("Cooling",),Phase=("Phase",))))
    for k in FAMILIES:
        groups["Omit"+k]=weights({a:v for a,v in FAMILIES.items()if a!=k})
    return groups


def collapse(num,den,cluster):
    # One group may contain many views. Resampling is by group with the
    # original per-view numerator and denominator retained within it.
    n=1+int(cluster.max())
    assert set(cluster)==set(range(n))
    a=np.zeros((n,*num.shape[1:]))
    b=np.zeros(n)
    np.add.at(a,cluster,num)
    np.add.at(b,cluster,den)
    return a,b


def counts(rng,size,n):
    # First row is the unresampled original, with all clusters present.
    one=np.ones((1,n))
    return np.concatenate((one,rng.multinomial(n,one[0]/n,size)),0)


def sample(x,b,u,v):
    """x [cluster,slot,model], b [cluster], u,v bootstrap counts."""
    n=len(u)
    assert len(v)==n and x.shape[:2]==(u.shape[1],v.shape[1])
    mult=(u[:,:,None]*v[:,None,:]).reshape(n,-1)
    den=(u@b)*v.sum(-1)
    return r.div(mult@x.reshape(-1,x.shape[-1]),den[:,None])


def weighted(z,w):
    # Zero-weight studies with undefined denominators cannot contaminate
    # the result when they are explicitly left out.
    return sum(a*v for a,v in zip(z,w)if v>0.)


def bounds(x,alpha=ALPHA):
    clean=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(clean,[alpha/2,1.-alpha/2])if len(clean)else (np.nan,np.nan)
    return dict(point=x[0],lo=lo,hi=hi,valid=len(clean),missing=len(x)-1-len(clean))


def family_margins(z,labels,pools):
    main=labels.index(MAIN)
    pred=z[:,main]
    out=dict(primary=pred)
    for name,pool in pools.items():
        k=np.min(z[:,pool],axis=1)
        out[name+"_best"]=k
        out[name+"_margin"]=k-pred
    for reader in COMPARISONS:
        out[reader]=z[:,labels.index(reader)]-pred
    return out


def bootstrap(values,labels,config,reps=DRAWS):
    unit,g,clk,kind=config
    pos,loss=r.CLOCKS.index(clk),r.LOSS.index(kind)
    rng=np.random.default_rng(SEED+("cluster","run","alt").index(unit))
    labs=r.splits(labels)
    full=aggregations()
    if config!=CONFIGS[0]:full={"Five":full["Five"]}
    counts8=counts(rng,reps,8)
    bank=[]
    sizes=[]
    for a in values:
        x,b=collapse(a["num"][:,:,pos,loss,:],a["den"][:,loss],a[unit])
        sizes.append(len(b))
        bank.append((x,b,counts(rng,reps,len(b))))
    history={}
    for start in range(0,reps+1,SIZE):
        sl=slice(start,start+SIZE)
        z=[sample(x,b,v[sl],counts8[sl]) for x,b,v in bank]
        outcomes=[family_margins(zz,labels,labs)for zz in z]
        def collect(key,u):
            for k,a in u.items():history.setdefault((key,k),[]).append(a)
        for p,u in zip(PANELS,outcomes):collect(p,u)
        for name,w in full.items():
            if name.startswith('Omit')and config!=CONFIGS[0]:continue
            mean=weighted(z,w)
            joint=family_margins(mean,labels,labs)
            for k in labs:
                many=weighted([u[k+"_best"] for u in outcomes],w)
                joint[k+"_systems"]=many
                joint[k+"_systems_margin"]=many-joint["primary"]
            collect(name,joint)
    out=[]
    for (p,comparison),seq in history.items():
        v=np.concatenate(seq)
        assert v.shape==(reps+1,)
        a=bounds(v)
        wide=bounds(v,ALPHA/6.)
        out.append(dict(grouping=unit,gap=g,clock=clk,loss=kind,panel=p,
                   clusters=sizes[PANELS.index(p)]if p in PANELS else "",
                   quantity=comparison,**a,
                   bonf_lo=wide["lo"]if p in PANELS else "",
                   bonf_hi=wide["hi"]if p in PANELS else ""))
    return out


def passing(rows):
    """Conservative family count. Single-study claims need simultaneous limits."""
    primary={ (a["panel"],a["quantity"]):a for a in rows
        if tuple(a[k] for k in ("grouping","gap","clock","loss"))==CONFIGS[0]}
    def ok(p,k,col):
        a=primary[p,k]
        return a["missing"]==0 and bool(a[col]>0.)
    wins={p:ok(p,"pool_margin","bonf_lo")for p in PANELS}
    hit={k:any(wins[p]for p in a)for k,a in FAMILIES.items()}
    effects={k:ok("Five",k,"lo")for k in ("pool_systems_margin","H106_NoState","H106_NoScale")}
    return dict(panel=wins,family=hit,controls=effects,
                passes=bool(sum(hit.values())>=3 and all(effects.values())))


def subset(labels):
    return [labels.index(x)for x in dict.fromkeys([MAIN,*COMPARISONS,*r.WATCH,
            *["Reuse_"+name+"_Propagate"for name in s.last.INPUTS]])]


def risk_by_gate(g,p,z):
    m=z["qnorm"]
    d=z["diag"]
    x=z["watch"][:,:,:,T].mean(2)
    assert x.shape==(*m.shape,len(r.WATCH))
    w=d[...,r.INFO.index("gate")]
    t=d[...,r.INFO.index("lag")]
    good=t==z["ticks"]
    for a,b in zip(r.BINS,r.BINS[1:]):
        h=(w>=a)&((w<b)if b<1. else (w<=b))
        mass=m[h].sum()
        val=dict(panel=p,gap=g,lo=a,hi=b,n=int(h.sum()),requests=m.size,
            target=mass,target_share=float(r.div(mass,m.sum())),lag_hits=int(good[h].sum()),
            lag_rate=float(r.div(good[h].sum(),h.sum())),
            lag_mae=float(r.div(abs(t-z["ticks"])[h].sum(),h.sum())))
        for key in ("gate","dimension","identified","ambiguity","fit","held","current","clock_mass","period"):
            if key in r.INFO:val["mean_"+key]=float(r.div(d[...,r.INFO.index(key)][h].sum(),h.sum()))
        val.update({k:v for k,v in zip(r.WATCH,r.div(x[h].sum(0),mass))})
        yield val


def five(values,labels,g):
    indices=r.splits(labels)
    groups=aggregations()
    positions=subset(labels)
    full=[]
    selected=[]
    rank=[]
    bygate=[]
    support=[]
    for p,z in zip(PANELS,values):
        bygate+=list(risk_by_gate(g,p,z))
        support.append(dict(gap=g,panel=p,n=len(z["cluster"]),requests=z["qnorm"].size,
               **{k:len(set(z[k]))for k in ("cluster","run","alt")},
               **{k:b for k,b in zip(r.LOSS,z["den"].sum(0))},
               quiet=int((z["qnorm"]==0.).sum())))
    for j,clk in enumerate(r.CLOCKS):
        for q,key in enumerate(r.LOSS):
            obs={}
            for p,v in zip(PANELS,values):
                obs[p]=r.div(v["num"][:,:,j,q].sum(0),v["den"][:,q].sum())
                if p=="Air":
                    obs["Air64"]=r.div(v["num64"][:,:,j,q].sum(0),v["den64"][:,q].sum())
            panels=[obs[p]for p in PANELS]
            for title,w in list(groups.items())[:2]:obs[title]=weighted(panels,w)
            def minimum(v,index):
                if not np.isfinite(v[index]).all():return np.nan,""
                m=index[v[index].argmin()]
                return v[m],labels[m]
            for p,raw in obs.items():
                score=raw.mean(0)
                pred=score[labels.index(MAIN)]
                d=dict(gap=g,panel=p,clock=clk,loss=key)
                for k,idx in indices.items():
                    value,method=minimum(score,idx)
                    sep=value
                    if p in groups:
                        sep=weighted([minimum(y.mean(0),idx)[0] for y in panels],groups[p])
                    rank.append(dict(**d,group=k,count=len(idx),primary=pred,best=value,
                        winner=method,systems=sep,margin=value-pred,systems_margin=sep-pred,
                        ahead=int((score[idx]<pred).sum())if np.isfinite(pred)else "",
                        tied=int((score[idx]==pred).sum())if np.isfinite(pred)else ""))
                for name,a in zip(labels,score):
                    full.append(dict(**d,method=name,error=a))
                if key=="center":
                    for i in positions:
                        selected.append(dict(**d,method=labels[i],
                           **{f"seed{k}":v for k,v in enumerate(raw[:,i])}))
    return dict(errors=full,seeds=selected,rank=rank,gate=bygate,support=support)


def public(root,home,key):
    doc=s.get(home,key)
    labels=tuple(doc["readers"])
    out={}
    records=[]
    for g in s.d.GAPS:
        values=[r.item(home/r.RED,p+str(g),key) for p in PANELS]
        for k,v in five(values,labels,g).items():out.setdefault(k,[]).extend(v)
        for config in CONFIGS:
            if config[1]!=g:continue
            start=time.time()
            more=bootstrap(values,labels,config)
            records.extend(more)
            print("sampled",config,len(more),round(time.time()-start,3),flush=True)
        del values
    assert sum(v["n"] for v in out["gate"])==15570
    out["bootstrap"]=records
    outcome=passing(records)
    ranks=out["rank"]
    q={(v["panel"],v["gap"],v["clock"],v["loss"],v["group"]):v for v in ranks}
    for entry in records:
        p=entry["panel"]
        if p not in (*PANELS,"Five","Four"):continue
        v=q[p,entry["gap"],entry["clock"],entry["loss"],"pool"]
        name=entry["quantity"]
        if name in ("primary","pool_margin","pool_systems_margin"):
            field=name.replace("pool_","")
            np.testing.assert_allclose(entry["point"],v[field],rtol=1.e-10,atol=1.e-12,equal_nan=True)
    for name,rows in out.items():table(root/(name+".csv"),rows)
    ar.put(root/"primary.json",dict(seal=key,method=MAIN,draws=DRAWS,seed=SEED,**outcome))
    print("verified",outcome,flush=True)
    for k,v in q.items():
        if k[1:]==(14,"time","center","pool"):
            print(k[0],v["primary"],v["winner"],v["best"],v["systems_margin"],flush=True)
    print("end public",flush=True)


if __name__=="__main__":
    job,home,key=sys.argv[1:]
    public(Path(job),Path(home),key)
