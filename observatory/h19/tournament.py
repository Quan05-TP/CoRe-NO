"""Paired, clustered re-selection and separate transfer in pressure and temperatures."""
from pathlib import Path
import numpy as np
from . import matrix as B,outcomes as O
from ..h15 import resample as R
from ..h15.ranges import read,npfile
from ..h16.tournament import rmse

SYSTEMS=("Layer","Gauss","Forced","Volume")
TRANSFER=(*SYSTEMS,"Pressure")
WEIGHT=(.25,)*4
REGS={"both":("both",)*4,"exclusion":("flow","flow","wave","wave"),"original":("original",)*4}
DECISIONS=("positive","credit","joint","soft")
def panels(mode):
    waves=("Layer","Gauss","Pressure","Ordinary","Inclusions","Discontinuous","Maze")
    flows=("Forced","Volume")
    if mode=="wave":return flows
    if mode=="flow":return waves
    return waves+flows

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


def weights(panel,meta,n):
    """Resample whole units, preserving the material mixture and shared seeds.

    Adjacent positions from a single 3D volume stay together. Forcing
    and pressure include an additional sensitivity test grouped by file.
    """
    ix=O.split()[panel]
    block=meta["block"][ix]
    d={}
    for k in ("unit","shard"):
        if k=="shard"and panel in ("Volume","Layer","Gauss"):continue
        # Distinct streams across panels, common across modes and arms.
        rng=np.random.default_rng(26183+len(d)+23*list(O.split()).index(panel))
        part=meta[k][ix]
        v=np.zeros((n,len(ix)))
        for b in np.unique(block):
            idx=np.flatnonzero(block==b)
            unit=part[idx]
            m,counts=np.unique(unit,return_counts=True)
            if counts.min()!=counts.max():raise ValueError("cluster imbalance")
            v[:,idx]=R.weights(unit,n,rng)*len(idx)/len(ix)
        np.testing.assert_allclose(v.sum(axis=1),1.)
        d[k]=v
    return d

def contest(risk,races,meta,panel,reps):
    names=list(risk)
    m=np.stack(list(risk.values()))
    if not np.isfinite(m).all()or (m<0).any():raise ValueError("risk")
    index={k:i for i,k in enumerate(names)}
    cases={};agg={}
    for race,(point,other)in races.items():
        if point in other or len(set(other))!=len(other)or not other:raise ValueError(race)
        anchor=index[point]
        ids=[index[k]for k in other]
        cases[race]=(anchor,ids)
        agg[race]=dict(method=point,competitors=len(ids),**R.result(m,anchor,ids,names))
    Z=R.weights(np.arange(8),reps,np.random.default_rng(76519))
    dist={}
    for unit,weight in weights(panel,meta,reps).items():
        # Thin repeated identical columns by pooling once per cluster.
        labels=meta[unit][O.split()[panel]]
        _,inv,count=np.unique(labels,return_inverse=True,return_counts=True)
        inv=inv.ravel()
        if len(count)<len(labels):
            cols=np.column_stack([inv==j for j in range(len(count))]).astype(float)
            z=m@(cols/count)
            weight=weight@cols
        else:z=m
        fixed=[];mixed=[]
        for q in range(0,reps,512):
            chunk=weight[q:q+512]
            cells=(z.reshape(-1,z.shape[2])@chunk.T).reshape(len(m),8,-1)
            fixed.append(cells.mean(1))
            mixed.append(np.einsum("msr,rs->mr",cells,Z[q:q+512]))
        for key,d in ((unit,np.hstack(fixed)),(unit+"_seed",np.hstack(mixed))):
            for race,(i,ids)in cases.items():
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
            result,boot=contest(subset,races,meta,name,reps)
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
        parts=[draws[k]for k in zip(modes,SYSTEMS)]
        macro[reg]={}
        for race in sorted(set.intersection(*(set(t)for t,u in parts))):
            gains=[a[race]["gain"] for a,_ in parts]
            rows=dict(gain=float(np.dot(WEIGHT,gains)),thermal=float(np.mean(gains[2:])),
                      stable_systems=sum(int(a[race]["stable"])for a,_ in parts))
            intervals=[]
            for unit in ("unit","shard"):
                for tail in ("","_seed"):
                    key=unit+tail
                    z=[u[race,key if (race,key)in u else "unit"+tail]for a,u in parts]
                    rows[key]=R.bounds(np.dot(WEIGHT,np.stack(z)))
                    rows["thermal_"+key]=R.bounds((z[2]+z[3])*.5)
                    intervals.append(rows[key][0])
            rows["lower"]=min(intervals)
            rows["stable"]=bool(rows["stable_systems"]==len(SYSTEMS) and rows["lower"]>0.)
            macro[reg][race]=rows
    decision={r:bool(all(v[k]["stable"]for k in ("all","full_budget")))for r,v in macro.items()}
    return dict(primary=primary,draws=reps,tests=stats,macro=macro,verdict=decision)


def metadata(join):
    m={"block":join["block"]}
    for col,src in (("unit","units"),("shard","shard")):
        _,u=np.unique(join[src],return_inverse=True)
        m[col]=u.reshape(-1)
    return m

def tensor(path,values,meta):
    npfile(path,**meta,methods=np.asarray(list(values)),rmse=np.stack(list(values.values())))

def restore(folder,primary,reps=10000):
    risks={}
    meta=None
    for mode in B.REGIMES:
        r=read(Path(folder)/(mode+".npz"))
        if meta is None:meta={k:r[k]for k in ("block","unit","shard")}
        if not all(np.array_equal(v,r[k])for k,v in meta.items()):raise ValueError("row drift")
        if r["rmse"].shape!=(len(r["methods"]),8,B.QUERY_N):raise ValueError("score shape")
        risks[mode]={str(k):v for k,v in zip(r["methods"],r["rmse"])}
        if len(risks[mode])!=len(r["methods"]):raise ValueError("duplicate methods")

    if meta["block"].tolist()!=np.repeat(["Wave-Layer","Wave-Gauss","Forced","Volume","inclusions","discontinuous","maze"],
                                          O.cohort.SIZES).tolist():raise ValueError("group order")
    for panel,n,k in zip(TRANSFER,(240,240,200,20,300),(1,1,40,20,6)):
        ix=O.split()[panel]
        if len(set(meta["unit"][ix]))!=n or len(set(meta["shard"][ix]))!=k:raise ValueError("units")
    return competition(risks,primary,meta,reps)
