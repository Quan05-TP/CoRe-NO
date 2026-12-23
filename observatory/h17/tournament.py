"""Paired eight-seed comparisons with whole-run and physics-block resampling."""
import numpy as np
from pathlib import Path
from . import matrix as B,outcomes as O
from ..h15 import resample as R
from ..h15.ranges import read,npfile
from ..h16.tournament import rmse

REGS={"both":("both","both"),"exclusion":("flow","wave"),"original":("original","original"),
      "unforced":("unforced","unforced")}
SYSTEMS=("Pressure","Thermal")
DECISIONS=("positive","credit","joint","soft")
KEYS=("run","rayleigh","prandtl")

def panels(mode):
    waves=("Pressure","Ordinary","Inclusions","Discontinuous","Maze")
    if mode=="wave":return ("Thermal",)
    if mode=="flow":return waves
    return waves+("Thermal",)

def library(mode,primary):
    net=B.ARMS[mode]
    other=[n for n in net if n!=primary]
    raw=[*other,*B.CLOSED]
    std=[n for n in raw if n in B.STD+B.CLOSED]
    static=[n+"/"+arm for n in B.PLANS for arm in [primary,*raw]]
    output=dict(all=(primary,raw),neural=(primary,other),conventional=(primary,std),
        full_budget=(primary,raw+static+["legacy/"+a for a in [primary,*raw]]),
        early=("early/"+primary,["early/"+arm for arm in other]),
        early_raw=("early/"+primary,[primary]),
        fixed=(primary,[k+"/"+primary for k in B.PLANS]),policy=(primary,["legacy/"+primary]))
    for n in B.PLANS:output["within_"+n]=(n+"/"+primary,[n+"/"+arm for arm in raw])
    for tag in DECISIONS:
        output[tag]=(tag+"/"+primary,[tag+"/"+a for a in other]+list(B.CLOSED))
        output["effect_"+tag]=(tag+"/"+primary,[primary])
    candidates=raw+[t+"/"+a for t in DECISIONS for a in other]
    output["plus_calibration"]=(primary,candidates)
    output["joint_all"]=("joint/"+primary,candidates)
    output["soft_all"]=("soft/"+primary,candidates)
    if mode=="both":
        output["dense"]=(primary,[n for n in other if B.dense(n)])
        for proposed in B.NOMINEES:
            output["label_"+proposed]=(proposed,[proposed+"Bare"])
            output["conventional_"+proposed]=(proposed,std)
            output["global_"+proposed]=(proposed,[n for n in (*net,*B.CLOSED)if n!=proposed])
    for arm in raw:output["vs_"+arm]=(primary,[arm])
    return output

def cluster(labels,n,seed):
    # Sample whole clusters of possibly unequal sizes with equal probabilities.
    # Mean over all windows in the resampled clusters. No synthetic Ra-Pr pair.
    u,k=np.unique(labels,return_inverse=True)
    z=np.random.default_rng(seed).multinomial(len(u),np.full(len(u),1./len(u)),size=n)
    counts=z[:,k.reshape(-1)].astype(float)
    return counts/counts.sum(1,keepdims=True)

def run_means(values,meta):
    # [method,seed,window] to [method,seed,run].
    unique,back,count=np.unique(meta["unit"],return_inverse=True,return_counts=True)
    if len(unique)!=22 or not (count==22).all():raise ValueError("thermal units")
    ix=np.argsort(back.reshape(-1),kind="stable").reshape(22,22)
    block=meta["condition"][ix]
    if not np.array_equal(block,np.broadcast_to(block[:,:1],block.shape)):
        raise ValueError("condition drift")
    return values[:,:,ix].mean(3),block[:,0]

def draw_thermal(risk,races,meta,reps):
    names=list(risk)
    m=np.stack(list(risk.values()))
    pooled,c=run_means(m,meta)
    # Keep exact point estimates at the original trajectory precision.
    if not np.isfinite(m).all()or (m<0).any():raise ValueError("thermal risk")
    index={k:i for i,k in enumerate(names)}
    cases={};agg={}
    for race,(point,other)in races.items():
        if point in other or not other:raise ValueError(race)
        anchor=index[point]
        ids=[index[k]for k in other]
        cases[race]=(anchor,ids)
        agg[race]=dict(method=point,competitors=len(ids),**R.result(m,anchor,ids,names))
    Z=R.weights(np.arange(8),reps,np.random.default_rng(76519))
    dist={}
    for j,x in enumerate((np.arange(22),c[:,0],c[:,1])):
        weight=cluster(x,reps,7627+j)
        q=(pooled.reshape(-1,22)@weight.T).reshape(len(pooled),8,reps)
        base=q.mean(1)
        paired=np.einsum("msr,rs->mr",q,Z)
        for race,(i,ids)in cases.items():
            for key,d in ((KEYS[j],base),(KEYS[j]+"_seed",paired)):
                score=R.ratio(d[i],d[ids].min(0))
                dist[race,key]=score
                agg[race][key]=R.bounds(score)
    for name,d in agg.items():
        d["min_lower"]=min(d[k][0]for race,k in dist if name==race)
        d["stable"]=bool(d["wins"]==8 and d["min_lower"]>0 and d["gain"]>0.)
    return agg,dist

def competition(risks,primary,meta,reps=10000):
    if set(risks)!=set(B.REGIMES)or primary not in B.NOMINEES:raise ValueError("incomplete")
    indices=O.split()
    stats={}
    draws={}
    for mode,table in risks.items():
        races=library(mode,primary)
        for name in panels(mode):
            ix=indices[name]
            subset={k:v[:,ix]for k,v in table.items()}
            if name=="Thermal":
                result,boot=draw_thermal(subset,races,meta,reps)
            else:result,boot=R.tournament(subset,races,"independent",meta["block"][ix],ix,reps)
            risk={k:v.mean(1)for k,v in subset.items()}
            ranked=sorted(risk,key=lambda k:risk[k].mean())
            raw=set(races["all"][1]+[primary])
            def summary(n):
                return dict(method=n,mean=float(risk[n].mean()),sd=float(risk[n].std(ddof=1)),
                    vs_hold=float(R.ratio(risk[n].mean(),risk["Hold"].mean())),
                    vs_reader=float(R.ratio(risk[primary].mean(),risk[n].mean())),
                    wins=int((risk[primary]<risk[n]).sum()),by_seed=risk[n].tolist())
            stats[mode+"/"+name]=dict(n=len(ix),rank=[summary(k)for k in ranked if k in raw],
                     full=[summary(k)for k in ranked],comparisons=result)
            if name in SYSTEMS:draws[mode,name]=(result,boot)
    macro={}
    for reg,modes in REGS.items():
        (a,u),(b,v)=[draws[k]for k in zip(modes,SYSTEMS)]
        macro[reg]={}
        for race in sorted(a.keys()&b.keys()):
            rows=dict(gain=float(.5*(a[race]["gain"]+b[race]["gain"])),
                      stable_systems=int(a[race]["stable"])+int(b[race]["stable"]))
            intervals=[]
            for unit in KEYS:
                for tail in ("","_seed"):
                    k=unit+tail
                    rows[k]=R.bounds(.5*(u[race,"trajectory"+tail]+v[race,k]))
                    intervals.append(rows[k][0])
            rows["lower"]=min(intervals)
            rows["stable"]=bool(rows["stable_systems"]==2 and rows["lower"]>0.)
            macro[reg][race]=rows
    decision={r:bool(all(v[k]["stable"]for k in ("all","full_budget")))for r,v in macro.items()}
    return dict(primary=primary,draws=reps,tests=stats,macro=macro,verdict=decision)


def metadata(join):
    _,unit=np.unique(join["units"][600:],return_inverse=True)
    return dict(block=join["block"],unit=unit.reshape(-1),condition=join["condition"])

def tensor(path,values,meta):
    npfile(path,**meta,methods=np.asarray(list(values)),rmse=np.stack(list(values.values())))

def restore(folder,primary,reps=10000):
    risks={}
    meta=None
    for mode in B.REGIMES:
        r=read(Path(folder)/(mode+".npz"))
        if meta is None:meta={k:r[k]for k in ("block","unit","condition")}
        if not all(np.array_equal(v,r[k])for k,v in meta.items()):raise ValueError("row drift")
        if r["rmse"].shape!=(len(r["methods"]),8,B.QUERY_N):raise ValueError("score shape")
        risks[mode]={str(k):v for k,v in zip(r["methods"],r["rmse"])}
        if len(risks[mode])!=len(r["methods"]):raise ValueError("duplicate methods")
    if meta["block"].tolist()!=["inclusions"]*200+["discontinuous"]*200+["maze"]*200+["confined"]*484:
        raise ValueError("group order")
    return competition(risks,primary,meta,reps)
