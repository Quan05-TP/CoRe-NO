"""Cluster-level evidence for a signed block intervention."""
from pathlib import Path
import sys
import numpy as np
from .array_blind import (PANELS,CHOICES,ARMS,LEARNERS,CLOCKS,ALL,GAPS,seal,K,NAMES)
from .archive import get,put,pack,stamp
from .span_score import METRICS,metrics,resample,rows,loads

POLICIES=CHOICES+NAMES+("Uniform","Hindsight","Zero")


def losses(y,pred,order):
    assert pred.shape==(len(y),K,16)
    assert order.shape==(len(y),len(CHOICES))
    assert np.issubdtype(order.dtype,np.integer)and order.min()>=0 and order.max()<K
    v=metrics(y[:,None].astype(np.float64)-pred)
    chosen=v[np.arange(len(y))[:,None],order]
    return np.concatenate([chosen,v,v.mean(1,keepdims=True),v.min(1,keepdims=True),
                           metrics(y.astype(np.float64))[:,None]],1)


def cluster(data,scale):
    gap=data["public"][:,48].astype(int)
    u=data["unit"]
    unique=np.unique(u)
    i=np.searchsorted(unique,u)
    assert set(gap)=={0,1,2}
    factors=np.unique(scale)
    n=len(unique)
    m=len(factors)
    loc=(i*3+gap)*m+np.searchsorted(factors,scale)
    assert np.bincount(loc).min()>0
    def reduce(x):
        assert len(x)==len(u)
        out=np.zeros((n*3*m,)+x.shape[1:],np.float64)
        np.add.at(out,loc,x)
        return out.reshape(n,3*m,*x.shape[1:])
    columns={"all":list(range(3*m))}
    for j,g in enumerate(GAPS):
        columns[f"gap{g}"]=list(range(j*m,(j+1)*m))
        for l,k in enumerate(factors):
            columns[f"gap{g}scale{k}"]=[j*m+l]
    return reduce,columns


def values(blind,sl,y,group,tick):
    # [seed, unit, cell, selector origin, reader, policy, metric]
    total=[]
    references=[]
    decisions=[]
    for i in range(8):
        f=blind/str(i)
        order=[loads(f/(tick+r+"Order.npz"),"order")[sl]for r in LEARNERS]
        decisions.append(np.stack(order,axis=1))
        arms=[]
        for k in ARMS:
            pred=loads(f/(tick+k+".npz"),"response")[sl]
            per=[group(losses(y,pred,v))for v in order]
            arms.append(np.stack(per,axis=2))
        total.append(np.stack(arms,axis=3))
        with np.load(f/(tick+"References.npz"),allow_pickle=False)as z:
            assert set(z)==set(ALL)
            loss=np.stack([group(metrics(y.astype(np.float64)-z[k][sl]))for k in ALL],axis=2)
            references.append(loss)
    v=np.stack(total)
    assert np.isfinite(v).all()and np.isfinite(references).all()
    assert np.allclose(v[:,:,:,0,:,-1],v[:,:,:,1,:,-1])
    return v,np.stack(references),np.stack(decisions)


def compare(v,reference,w):
    # [seed,unit,selector origin,reader,choice,metric]
    b=POLICIES.index("Back")
    for j,m in enumerate(METRICS):
        denom=v[:,:,0,0,-1,j]
        for z,reader in enumerate(LEARNERS):
            k=ARMS.index(reader)
            for title,names,vals in (
                ("policy",POLICIES[:-2],v[:,:,z,k,:-2,j]),
                ("sourceFixed",("Bend","Fixed"),v[:,:,z,k,[0,POLICIES.index("Fixed")],j]),
                ("Back",("Bend","Back"),v[:,:,z,k,[0,b],j]),
                ("versusGain",("Bend","Gain"),v[:,:,z,k,:2,j])):
                q=resample(vals,denom,w)
                yield dict(metric=m,family=title,origin=reader,nominee=names[0],
                           rival_name=names[q.pop("index")],**q)
        for title,names,vals in (
            ("readerBend",ARMS,v[:,:,0,:,0,j]),
            ("readerBack",ARMS,v[:,:,0,:,b,j]),
            ("replayBack",(ARMS[0],)+ALL,np.concatenate(
                 [v[:,:,0,0,b,j,None],reference[:,:,:,j]],axis=2)),
            ("replayActive",(ARMS[0],)+ALL,np.concatenate(
                 [v[:,:,0,0,0,j,None],reference[:,:,:,j]],axis=2))):
            q=resample(vals,denom,w)
            yield dict(metric=m,family=title,origin="Update",nominee=names[0],
                       rival_name=names[q.pop("index")],**q)


def charges(blind,train):
    for i in range(8):
        f=blind/str(i)
        o=get(f/"orders.json")
        p=get(f/"blind.json")
        for t in CLOCKS:
            for k in ARMS:
                stats=get(train/str(i)/(k+".json"))["stats"]
                yield dict(slot=i,tick=t,role="reader",model=k,updates=stats["used"][t][0],
                           train_seconds=stats["used"][t][1],parameters=stats["parameters"],
                           inference_us=1.e6*p["records"][t+k]["seconds"]/15348,
                           peak_bytes=stats["peak_bytes"])
            for k in LEARNERS:
                d=train/str(i)/(k+"_"+t)
                for name in CHOICES[:-1]:
                    stats=get(d/(name+".json"))["stats"]
                    yield dict(slot=i,tick=t,role=k,model=name,updates=stats["used"][t][0],
                               train_seconds=stats["used"][t][1],parameters=stats["parameters"],
                               inference_us=1.e6*o["policies"][t+k]["seconds"][name]/15348,
                               peak_bytes=stats["peak_bytes"])
                yield dict(slot=i,tick=t,role=k,model="label generation",updates=0,
                           train_seconds=get(d/"bank.json")["seconds"],
                           parameters=0,inference_us=0.,peak_bytes=0)


def run(dest,blind,source,train,answers,signature):
    assert stamp(blind/"sealed.json")==signature
    seal(blind,train,source)
    meta=get(source/"manifest.json")
    offset=0
    diffs=[]
    descriptive=[]
    ref=[]
    orders=[]
    sums={}
    for i,panel in enumerate(PANELS):
        n=meta[panel]["windows"]
        units=meta[panel]["units"]
        sl=slice(offset,offset+n)
        offset+=n
        path=answers/(panel+"Answer.npz")
        pub=source/(panel+"Public.npz")
        assert stamp(path)==meta[panel]["targets"] and stamp(pub)==meta[panel]["public"]
        y=loads(path,"target")
        with np.load(pub,allow_pickle=False)as z:q=dict(z)
        assert len(y)==len(q["public"])==n
        group,columns=cluster(q,q["scale"])
        count=group(np.ones(n))
        w=np.random.default_rng(5328340+i).multinomial(units,np.full(units,1/units),10000)
        for t in CLOCKS:
            v,r,o=values(blind,sl,y,group,t)
            sums[panel+t]=pack(dest/(panel+t+".npz"),sums=v,replays=r,orders=o,count=count)
            for part,idx in columns.items():
                base=dict(panel=panel,tick=t,subset=part,units=units,windows=int(count[:,idx].sum()))
                a=v[:,:,idx].sum(2)
                b=r[:,:,idx].sum(2)
                for d in compare(a,b,w):diffs.append(dict(**base,**d))
                mean=a.mean(0).sum(0)
                ratios=mean/mean[:,:,-1:]
                for j,reader in enumerate(LEARNERS):
                    for k,model in enumerate(ARMS):
                        for l,sel in enumerate(POLICIES):
                            descriptive.append(dict(**base,origin=reader,model=model,policy=sel,
                                                    **dict(zip(METRICS,ratios[j,k,l].tolist()))))
                exterior=b.mean(0).sum(0)/mean[0,0,-1]
                for j,model in enumerate(ALL):
                    ref.append(dict(**base,model=model,**dict(zip(METRICS,exterior[j].tolist()))))
            for j,reader in enumerate(LEARNERS):
                for k,sel in enumerate(CHOICES):
                    for g,gap in enumerate(GAPS):
                        take=q["public"][:,48]==g
                        h=np.bincount(o[:,take,j,k].reshape(-1),minlength=K)
                        orders.append(dict(panel=panel,tick=t,origin=reader,policy=sel,gap=gap,
                                           **dict(zip(NAMES,h.tolist()))))
            print("scored",panel,t,flush=True)
    assert offset==15348
    for name,data in (("contrasts",diffs),("scores",descriptive),("replay",ref),
                      ("orders",orders),("costs",list(charges(blind,train)))):
        rows(dest/(name+".csv"),data)
    point=[d for d in diffs if d["metric"]=="mixed" and d["family"]=="policy"
           and d["origin"]=="Update" and d["subset"]=="gap14" and d["panel"] in PANELS[:2]]
    assert len(point)==4
    success=all(d["success"]for d in point)
    put(dest/"decision.json",dict(seal=signature,panels=sums,primary=point,passed=success))
    print("passed",success,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:6]),sys.argv[6])
