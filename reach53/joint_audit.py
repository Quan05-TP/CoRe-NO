"""Post-test decomposition of policy regret into available and used information.

All learned probes here see other *target* groups. Scores from these
probes are diagnostics for transfer failure and never zero-shot evidence.
"""
from pathlib import Path
import sys
import numpy as np
from .archive import get,stamp,pack,put
from .array_blind import PANELS,NAMES,K,CHOICES,CLOCKS
from .span_score import metrics,rows,loads
from .array_plan import GAPS


def extract(dir,src,ans,blind,seal):
    token=get(blind/"sealed.json")
    assert stamp(blind/"sealed.json")==seal
    assert token["manifest"]==stamp(src/"manifest.json")
    seen=[]
    first=0
    for p in PANELS:
        x=src/(p+"Public.npz")
        y=ans/(p+"Answer.npz")
        m=get(src/"manifest.json")[p]
        assert m["targets"]==stamp(y) and m["public"]==stamp(x)
        with np.load(x,allow_pickle=False)as z:
            gap=z["public"][:,48]
        sl=first+np.flatnonzero(gap==2)
        assert len(sl)*3==m["windows"]
        first+=len(gap)
        seen.append((p,sl,loads(y,"target")[gap==2].astype("d")))
    for tick in CLOCKS:
        for r in ("Update","Direct"):
            series={p:[]for p in PANELS}
            decisions={p:[]for p in PANELS}
            for i in range(8):
                folder=blind/str(i)
                k=tick+r
                y=folder/(k+".npz")
                o=folder/(k+"Order.npz")
                assert stamp(folder/"blind.json")==token["predictions"][str(i)]
                assert stamp(folder/"orders.json")==token["orders"][str(i)]
                assert stamp(y)==get(folder/"blind.json")["records"][k]["sha"]
                assert stamp(o)==get(folder/"orders.json")["policies"][k]["sha"]
                pred=loads(y,"response")
                order=loads(o,"order")
                for p,sl,target in seen:
                    series[p].append(metrics(target[:,None]-pred[sl])[...,0])
                    decisions[p].append(order[sl])
            out={}
            for p,sl,target in seen:
                out[p+"truth"]=metrics(target)[...,0]
                out[p+"loss"]=np.stack(series[p])
                out[p+"order"]=np.stack(decisions[p])
            print(tick+r,pack(dir/(tick+r+".npz"),**out),flush=True)
    assert first==15348


def feats(inp):
    # Only legal observations. The absolute scale is observable.
    x=inp[:,:48].astype("d").reshape(-1,3,4,4)
    def rms(x):return (np.mean(x*x,axis=(1,2,3),keepdims=True)+1.e-20)**.5
    x=x-x.mean(axis=(1,2,3),keepdims=True)
    a=rms(x)
    v=np.diff(x,axis=1)
    b=rms(v)
    d=x/a
    v=v/b
    h=np.concatenate([d,v],axis=1)
    edge=np.diff(h,axis=3)
    z=np.stack([np.log(a),np.log(b),np.log(b/a),np.log(rms(edge)),np.log(rms(np.diff(v,axis=1)))],1)
    moments=[(r*r).mean(-1)for r in (h,edge)]
    moments+=[(d[:,1:]*v).mean(-1),(v[:,:1]*v[:,1:]).mean(-1),
              (h*h[:,:,[2,3,0,1],::-1]).mean(-1)]
    return np.column_stack([t.reshape(len(inp),-1)for t in (z,*moments)])


def choose(x,groups,cost,seed=458262):
    # Targets used on OTHER groups only. Intended for offline diagnosis.
    # Folds are chosen without consulting measurements, actions or losses.
    unique=np.unique(groups)
    rng=np.random.default_rng(seed)
    pred=np.empty((len(groups),5),np.int16)
    for test in np.array_split(rng.permutation(unique),5):
        te=np.isin(groups,test)
        tr=~te
        assert not set(groups[te])&set(groups[tr])
        xt=x[tr]
        sig=xt.std(0).clip(1.e-8)
        h=((x-xt.mean(0))/sig).clip(-6.,6.)
        a,b=h[tr],h[te]
        y=cost[tr]
        y=y-y.mean(1,keepdims=True)
        average=y.mean(0,keepdims=True)
        smooth=average+b@np.linalg.solve(a.T@a+len(y)*.25*np.eye(a.shape[1]),a.T@(y-average))
        h2=(h*h).sum(1)
        dist=(h2[te,None]+h2[None,tr]-2*b@a.T).clip(0.)
        neighbors=np.argsort(dist,axis=1)
        def local(n):
            return y[neighbors[:,:n]].mean(1)
        small=h[:,:5]
        near=(small[te,None,:]-small[None,tr,:])**2
        a0=np.argsort(near.sum(-1),axis=1)[:,:24]
        pred[te]=np.column_stack((np.full(te.sum(),average.argmin()),smooth.argmin(1),
                                  local(8).argmin(1),local(40).argmin(1),y[a0].mean(1).argmin(1)))
    return pred


def diagnostic(x,unit,loss,order,base,seed=191173):
    # The same alternative value per realization for every selector.
    # Null shuffles keep the overall action count for each seed.
    assert loss.shape==(8,len(x),K)
    assert order.shape==(8,len(x),len(CHOICES))
    n=len(x)
    i=np.arange(n)
    def group(y):
        return np.stack([y[unit==g].sum(0)for g in np.unique(unit)])
    truth=group(base)
    scores=[]
    variation=loss.mean(0)
    oracle=variation.argmin(1)
    actual=order[:,:,CHOICES.index("Bend")]
    features=feats(x)
    rng=np.random.default_rng(seed)
    for j,(a,b) in enumerate(zip(loss,actual)):
        selected=a[i,b]
        hist=np.bincount(b,minlength=K)
        matched=a@(hist/n)
        probes=choose(features,unit,a)
        entries=dict(Bend=selected,Permuted=matched,Uniform=a.mean(1),BestFixed=a[:,variation.sum(0).argmin()],
                     OracleSeed=a.min(1),OracleJoint=a[i,oracle],Back=a[:,0])
        for k,name in enumerate(CHOICES):entries["Policy"+name]=a[i,order[j,:,k]]
        for k,name in enumerate(("TargetFixed","TargetLinear","TargetK8","TargetK40","TargetStats")):
            entries[name]=a[i,probes[:,k]]
        # Can a choice by the oracle on the other seven seeds transfer?
        entries["OracleLeaveSeed"]=a[i,(loss.sum(0)-a).argmin(1)]
        scores.append(group(np.column_stack(list(entries.values()))))
    values=np.stack(scores)
    names=list(entries)
    u=len(truth)
    # Paired resampling of unit totals with fixed fitted probes.
    w=rng.multinomial(u,np.full(u,1./u),size=10000)
    ref=names.index("TargetFixed")
    for k,name in enumerate(names):
        r=names.index("Permuted")if name=="Bend" else ref
        v=values[:,:,k]
        b=values[:,:,r]
        ratio=(v.sum(1)/truth.sum())
        den=w@b.mean(0)
        gains=100.*(1.-(w@v.mean(0))/den)
        yield dict(method=name,score=float(ratio.mean()),reference=names[r],
                   gain_pc=float(100.*(1.-v.sum()/b.sum())),
                   wins=int((v.sum(1)<b.sum(1)).sum()),low=float(np.quantile(gains,.025)),
                   high=float(np.quantile(gains,.975)),units=u,windows=n)


def run(out,src,reader):
    stats=[]
    for p in PANELS:
        with np.load(src/(p+"Public.npz"),allow_pickle=False)as z:
            ok=z["public"][:,48]==2
            x=z["public"][ok]
            units=z["unit"][ok]
        for tick in CLOCKS:
            with np.load(out/(tick+reader+".npz"),allow_pickle=False)as a:
                for e in diagnostic(x,units,a[p+"loss"],a[p+"order"],a[p+"truth"]):
                    stats.append(dict(reader=reader,panel=p,tick=tick,**e))
        print("done",reader,p,flush=True)
    rows(out/(reader+".csv"),stats)


if __name__=="__main__":
    out,src,ans,blind,key=sys.argv[1:]
    out,src=Path(out),Path(src)
    extract(out,src,Path(ans),Path(blind),key)
    for r in ("Update","Direct"):run(out,src,r)
