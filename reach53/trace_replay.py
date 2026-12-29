"""Post-test translation of two frozen Trace readers to the H53 sensors.

Cross, step 1 is the original interval46 convention, with a current change.
Other sites use the same 44 priors without retuning. Use one nominal observed
interval for the Trace clock and rescale its integrated output to one native
interval. This does not model irregular clocks exactly.
"""
from pathlib import Path
import sys
import time
import numpy as np
from interval46 import trace
from . import protocol as p
from .geometry import CROSS,PRIMARY
from .measure import observe
from .predict import bundle
from .metrics import loss,units
from .archive import get,load,put,pack,stamp
from .reduce import CHECKS,reference
from .catalogue import SIZES
from .inference import aggregate,design,panel_risks,comparison
from .release import record,H
from .revisit import RECORD

TRACE=("Trace","TraceJ0")
ENDS=("main","d4","d8","far","cross")
CELLS=tuple(p.groups()["main"]+p.groups()["cross"])
REF=("RelayPlain","NoProduct","Lift","GatedOdd","AKR","Kriging","LawMean","LawBest","Zero")
MODELS=REF+TRACE


def mapping(layout):
    if layout not in PRIMARY+(CROSS,):
        raise ValueError("three observed frames required")
    pts=layout.view()
    pts[:,:2]+=9.5
    pts[:,2]/=layout.step
    assert np.array_equal(pts,pts.astype(int))
    order=np.lexsort((pts[:,1],pts[:,0],pts[:,2]))
    return order,tuple(map(tuple,pts[order].astype(int)))


def normalized(z,order,library):
    # Identical equations and spread shrinkage to interval46.trace.predict.
    # Keep all 100 auxiliary sites in this calculation, not only the 16 targets.
    x=z[:,order].astype(float)
    x-=x.mean(1,keepdims=True)
    gain,precision,det,probe,cut,left,right=library
    df=x.shape[1]-1
    energy=np.einsum("lij,ij->il",x@precision,x)/df
    evidence=-.5*(det+df*np.log(energy.clip(1.e-15)))
    risk=((x[:,:cut]@probe-x[:,cut:])**2).mean(2).T
    level=np.mean(x*x,1,keepdims=True)
    logits=.38*evidence-3.*np.log(risk+.02*level+1.e-15)
    weights=np.exp(logits-logits.max(1,keepdims=True))
    weights/=weights.sum(1,keepdims=True)
    change=(x@gain).transpose(1,0,2)
    mean=np.einsum("il,ilj->ij",weights,change)
    spread=np.einsum("il,ilj->ij",weights,(change-mean[:,None])**2)
    signal=np.mean(mean**2,1,keepdims=True)
    alpha=signal/(signal+.42*spread.mean(1,keepdims=True)+1.e-15)
    contrast=np.mean((x[:,right]-x[:,left])**2,1,keepdims=True)
    fast=np.clip((contrast/(level+1.e-15)-.50)/.65,0.,1.)
    return mean[:,trace._CENTER]*(alpha*(.52+.48*fast))


def predict(data,layout,stable,batch=144):
    assert data.shape[1]==84 and len(data)>0 and np.isfinite(data).all()
    order,sites=mapping(layout)
    library=trace._prepare(sites,stable,0)
    n=int((np.linalg.eigvalsh(library[1])[:,0]<-1.e-6).sum())
    v=data[:,:75]
    z=v-v.mean(1,keepdims=True)
    unit=(z*z).mean(1,keepdims=True).clip(1.e-16)**.5
    z=z/unit
    raw=np.concatenate([normalized(z[j:j+batch],order,library).astype("f")
                        for j in range(0,len(v),batch)])*unit
    assert data[:,81].min()>0 and np.isfinite(raw).all()
    return raw*(data[:,81:82]/layout.step),n


def run(dest,src,k):
    x,t,h=bundle(src,k)
    a=np.empty((2,len(CELLS),len(x),16),dtype="f")
    costs=[]
    for j,idx in enumerate(CELLS):
        layout,lag,noise=p.CELLS[idx]
        v=observe(x,t,idx,k)
        assert lag==0 and noise=="clean" and v.mask.all()
        for m,name in enumerate(TRACE):
            start=time.perf_counter()
            a[m,j],n=predict(v.data,layout,bool(m))
            costs.append(dict(panel=k,method=name,cell=idx,step=layout.step,windows=len(x),
                              indefinite=n,seconds=time.perf_counter()-start))
    d=pack(dest/(k+".npz"),pred=a)
    put(dest/(k+".json"),dict(inputs=h,data=d,costs=costs))
    print("ok",k,d,flush=True)


def collect(home,ans,arc,src):
    assert stamp(arc/"record.json")==RECORD and get(arc/"record.json")["seal"]==H
    proof={}
    costs=[]
    arrays={}
    for k in p.NAMES:
        meta=home/(k+".json")
        info=get(meta)
        assert stamp(src/(k+"Input.json"))==info["inputs"]
        data=load(home/(k+".npz"),info["data"])["pred"]
        y,idx,h=reference(ans,k)
        assert data.shape==(2,len(CELLS),len(y),16) and np.isfinite(data).all()
        a=units(loss(data-y),idx[:,1],SIZES[k])
        g=p.groups()
        g.update(d4=[j for j in g["main"]if p.CELLS[j][0].gap==4],
                 d8=[j for j in g["main"]if p.CELLS[j][0].gap==8])
        b=units(loss(y),idx[:,1],SIZES[k])
        for e in ENDS:
            group=[CELLS.index(j)for j in g[e]]
            arrays[k,e]=(a[:,group].sum(1),b*len(group))
        costs.extend(info["costs"])
        proof[k]=dict(metadata=stamp(meta),observations=info["inputs"],response=h,predictions=info["data"])
    return arrays,costs,proof



def score(dest,home,src,ans,arc):
    data,costs,proof=collect(home,ans,arc,src)
    plan=design()
    scores=[]
    comparisons=[]
    refs=[p.ALL.index(m)for m in REF]
    for tick in p.MILESTONES:
        panels={}
        for k in p.NAMES:
            path="paired/"+tick+"/"+k+".npz"
            panels[k]=load(arc/path,get(arc/"record.json")["files"][path])
        for e in ENDS:
            j=CHECKS.index(e)
            v=[]
            for k in p.NAMES:
                a,b=data[k,e]
                old=panels[k]
                np.testing.assert_allclose(old["unit_ref"][j],b,atol=1.e-13,rtol=1.e-11)
                s=np.concatenate([old["unit"][:,refs,j],np.broadcast_to(a,(8,)+a.shape)],axis=1)
                v.append(panel_risks(plan,k,s,b))
            v=np.stack(v)
            for k,q in zip(p.NAMES+("Macro",),list(v)+[aggregate(v)]):
                for i,m in enumerate(MODELS):
                    scores.append(dict(tick=tick,subset=e,panel=k,method=m,
                        spatial=q[0,i,0],full=q[0,i,1],mixed=q[0,i,2]))
            for m in REF[:4]:
                for r in TRACE+(TRACE,):
                    rivals=r if isinstance(r,tuple)else (r,)
                    for metric in ("spatial","full"):
                        z=comparison(v,MODELS,m,rivals,metric)
                        comparisons.append(dict(tick=tick,subset=e,metric=metric,method=m,
                            reference=r if isinstance(r,str)else "BestTrace",
                            gain_pc=z["point"],lo_pc=z["lo"],hi_pc=z["hi"],wins=z["positive"],
                            spatial_or_full=z["left"],rival=z["right"],best="|".join(z["winners"])))
    files={}
    for name,items in (("scores",scores),("contrasts",comparisons),("costs",costs)):
        f=dest/(name+".csv")
        record(f,items)
        files[name]=stamp(f)
    put(dest/"analysis.json",dict(retrospective=True,signature=H,record=RECORD,inputs=proof,tables=files))
    print("checked",len(scores),len(comparisons),len(costs),flush=True)


if __name__=="__main__":
    _,op,*args=sys.argv
    if op=="predict":
        dest,src,k=args
        assert k in p.NAMES
        run(Path(dest),Path(src),k)
    elif op=="score":
        score(*map(Path,args))
    else:raise ValueError(op)
