"""Score a previously sealed time experiment. Count one error per window."""
from pathlib import Path
import csv,io,sys
import numpy as np
from .archive import write,pack,get,put,stamp
from .span_blind import (read,PANELS,DECISIONS,READERS,LAYOUTS,CLOCKS,SELECTORS)

METRICS=("mixed","centered","full")
ACTIONS=DECISIONS+tuple("Delay%d"%i for i in range(2,7))+("Uniform","Hindsight","Zero")
RIVALS=ACTIONS[1:-2]
SEEDS=tuple(range(8))


def rows(dest,line):
    b=io.StringIO(newline="")
    w=csv.DictWriter(b,list(line[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(line)
    write(dest,b.getvalue().encode())


def rms(x):
    return np.linalg.norm(x,axis=-1)/4.


def metrics(x):
    c=rms(x-x.mean(-1,keepdims=True))
    a=rms(x)
    return np.stack((.8*c+.2*a,c,a),-1)


def costs(y,pred,decision):
    n=len(y)
    assert y.shape==(n,16) and pred.shape==(n,5,16)
    assert decision.shape==(n,len(DECISIONS)) and np.issubdtype(decision.dtype,np.integer)
    assert (decision>=0).all() and (decision<5).all()
    y=y.astype(np.float64)
    loss=metrics(y[:,None,:]-pred)
    pick=loss[np.arange(n)[:,None],decision]
    v=np.concatenate([pick,loss,loss.mean(1,keepdims=True),loss.min(1,keepdims=True),
                      metrics(y)[:,None]],1)
    assert v.shape==(n,len(ACTIONS),3) and np.isfinite(v).all()
    return v


def aggregate(data,loss):
    """Sufficient statistics with the entire cluster as the sole bootstrap unit."""
    n=len(data["unit"])
    labels=np.unique(data["unit"])
    mapping=np.searchsorted(labels,data["unit"])
    gap=np.asarray([l.gap for l in LAYOUTS])[data["layout"]]
    cell=np.searchsorted([4,8,14],gap)*2+(data["pitch"]==3)
    assert np.isin(gap,[4,8,14]).all() and np.isin(data["pitch"],[1,3]).all()
    table=np.zeros((len(labels),6)+loss.shape[1:],np.float64)
    np.add.at(table,(mapping,cell),loss)
    count=np.zeros(table.shape[:2],np.int64)
    np.add.at(count,(mapping,cell),1)
    assert count.sum()==n and count.min()>0
    return table,count


def parts():
    yield "all",list(range(6))
    for i,gap in enumerate((4,8,14)):
        yield f"gap{gap}",[i*2,i*2+1]
        for k,pitch in enumerate((1,3)):
            yield f"gap{gap}p{pitch}",[i*2+k]


def loads(path,key):
    with np.load(path,allow_pickle=False)as q:
        assert q.files==[key]
        return q[key]


def resample(v,base,weights):
    """v[seed,cluster,method]. Positive excess means the nomination loses."""
    assert v.ndim==3 and v.shape[:2]==base.shape
    assert np.allclose(base,base[:1],rtol=1.e-12,atol=1.e-14)
    mass=base[0]
    den=weights@mass
    if mass.sum()<=0 or den.min()<=0:raise ValueError("zero denominator")
    unit=v.mean(0)
    point=unit.sum(0)/mass.sum()
    draws=weights@unit/den[:,None]
    winner=1+int(np.argmin(point[1:]))
    excess=point[0]-point[winner]
    distribution=draws[:,0]-draws[:,1:].min(1)
    lower,upper=np.quantile(distribution,[.025,.975])
    per=v.sum(1)/mass.sum()
    wins=int((per[:,0]<per[:,winner]).sum())
    return dict(index=winner,score=float(point[0]),rival=float(point[winner]),
                excess=float(excess),lower=float(lower),upper=float(upper),wins=wins,
                success=bool(upper<0 and wins>=6),seeds=len(v))


def compare(v,weights):
    # v [seed, unit, reader, policy, metric], raw sums.
    assert v.shape[2:]==(len(READERS),len(ACTIONS),3)
    assert np.allclose(v[:,:,:,-1],v[:,:,:1,-1],rtol=1.e-12,atol=1.e-14)
    for j,m in enumerate(METRICS):
        b=v[:,:,0,-1,j]
        for family,alt,arr in (
            ("purchase",("Value",)+RIVALS,v[:,:,0,:-2,j]),
            ("versusFixed",("Value","Fixed"),v[:,:,0,[0,ACTIONS.index("Fixed")],j]),
            ("readerValue",READERS,v[:,:,:,0,j]),
            ("readerFixed",READERS,v[:,:,:,ACTIONS.index("Fixed"),j])):
            d=resample(arr,b,weights)
            rival=alt[d.pop("index")]
            yield dict(metric=m,family=family,nominee=alt[0],competitor=rival,**d)


def verify(blind,data,h):
    p=blind/"sealed.json"
    if stamp(p)!=h:raise ValueError("wrong seal")
    doc=get(p)
    assert doc["manifest"]==stamp(data/"manifest.json")
    for i in SEEDS:
        f=blind/str(i)
        assert stamp(f/"blind.json")==doc["predictions"][str(i)]
        assert stamp(f/"orders.json")==doc["orders"][str(i)]
        q=get(f/"blind.json")
        a=get(f/"orders.json")
        assert q["orders"]==doc["orders"] and a["manifest"]==doc["manifest"]
        for t in CLOCKS:
            assert stamp(f/(t+"Order.npz"))==a["orders"][t]["order"]
            for k in READERS:
                assert stamp(f/(t+k+".npz"))==q["results"][t+k]["sha"]
    return doc


def cells(data,y,sl,blind,tick):
    allv=[]
    orders=[]
    for i in SEEDS:
        f=blind/str(i)
        order=loads(f/(tick+"Order.npz"),"order")[sl]
        orders.append(order)
        stats=[]
        for k in READERS:
            pred=loads(f/(tick+k+".npz"),"pred")[sl]
            value,count=aggregate(data,costs(y,pred,order))
            stats.append(value)
        allv.append(np.stack(stats,2))
    return np.stack(allv),count,np.stack(orders)


def charges(blind,train):
    for i in SEEDS:
        f=blind/str(i)
        o=get(f/"orders.json")
        a=get(f/"blind.json")
        for tick in CLOCKS:
            for phase,keys in (("reader",READERS),("selector",SELECTORS)):
                for k in keys:
                    rel="reader" if phase=="reader" else tick
                    d=train/str(i) if phase=="reader" else train/str(i)/tick
                    p=d/(k+".json")
                    assert stamp(p)==o["fit"]["seen"][rel+"/"+k]
                    z=get(p)["stats"]
                    seconds=(a["results"][tick+k]["seconds"] if phase=="reader"
                             else o["orders"][tick]["cost"][k])
                    yield dict(slot=i,tick=tick,phase=phase,model=k,updates=z["used"][tick][0],
                               train_seconds=z["used"][tick][1],parameters=z["parameters"],
                               inference_us=1.e6*seconds/sum(o["sizes"]),peak_bytes=z["peak_bytes"])
            bank=train/str(i)/tick/"bank.json"
            assert stamp(bank)==o["fit"]["seen"][tick+"/bank"]
            yield dict(slot=i,tick=tick,phase="selector labels",model="History",updates=0,
                       train_seconds=get(bank)["seconds"],parameters=0,inference_us=0.,peak_bytes=0)


def run(dest,blind,data,train,answers,h):
    verify(blind,data,h)
    meta=get(data/"manifest.json")
    offset=0
    contrasts=[]
    scores=[]
    orders=[]
    digests={}
    for j,name in enumerate(PANELS):
        lo=offset
        offset+=meta[name]["windows"]
        sl=slice(lo,offset)
        public=read(data,name,"Public")
        path=answers/(name+"Answer.npz")
        assert stamp(path)==meta[name]["targets"]
        y=loads(path,"target")
        n=meta[name]["units"]
        weights=np.random.default_rng(534992+j).multinomial(n,np.full(n,1/n),size=10000)
        for tick in CLOCKS:
            v,count,choice=cells(public,y,sl,blind,tick)
            assert v.shape[:3]==(8,n,6) and count.sum()==len(y)
            digests[name+tick]=pack(dest/(name+tick+".npz"),sums=v,count=count,orders=choice)
            for part,columns in parts():
                base=dict(panel=name,tick=tick,subset=part,units=n,windows=int(count[:,columns].sum()))
                u=v[:,:,columns].sum(2)
                merged=u.mean(0).sum(0)
                ratios=merged/merged[:,-1:]
                for k in compare(u,weights):
                    contrasts.append(dict(**base,**k))
                for z,r in enumerate(READERS):
                    for a,policy in enumerate(ACTIONS):
                        scores.append(dict(**base,reader=r,policy=policy,
                                           **dict(zip(METRICS,ratios[z,a].tolist()))))
            for k,method in enumerate(DECISIONS):
                for g in (4,8,14):
                    ix=np.array([l.gap for l in LAYOUTS])[public["layout"]]==g
                    hist=np.bincount(choice[:,ix,k].reshape(-1),minlength=5)
                    orders.append(dict(panel=name,tick=tick,policy=method,gap=g,
                                       **{f"delay{i+2}":int(v) for i,v in enumerate(hist)}))
            print("summed",name,tick,flush=True)
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",contrasts)
    rows(dest/"orders.csv",orders)
    rows(dest/"costs.csv",list(charges(blind,train)))
    main=[r for r in contrasts if r["family"]=="purchase"and r["metric"]=="mixed"
          and r["subset"]=="gap14" and r["panel"] in PANELS[:2]]
    assert len(main)==4
    passed=all(r["success"]for r in main)
    put(dest/"decision.json",dict(seal=h,panels=digests,passed=passed,primary=main))
    print("passed",passed)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:6]),sys.argv[6])
