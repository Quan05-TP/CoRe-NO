"""Clustered inference over paired fits, equal-budget endpoints and common rows."""
from pathlib import Path
import sys,time,csv,itertools
import numpy as np
import torch
from reach53.budget import configure
from .registry import (ACTIONS,CHOICES,READERS,PANELS,STEMS,SLOTS,TICKS,table,ar,
                       NAMES,N,PRIMARY,MAIN,RED,SUMMARY,COSTS,NEURAL,LINEAR,METHODS,ORDERS,
                       SEEDS,gaps,thefile,sealed)
from .reduce import TRACKS

DRAWS=10000
PRNG=606731
ALL=("paid","decision","Even","joint")
PRESENT=("Macro",)+STEMS
GRID=tuple(itertools.product(READERS,CHOICES))


def blocks(n,rng):
    boot=rng.multinomial(n,np.repeat(1./n,n),size=DRAWS)
    return np.concatenate((np.ones((9,n)),boot),0)


def counts():
    rng=np.random.default_rng(PRNG)
    seed=blocks(8,rng)
    seed[1:9]=np.eye(8)*8
    return seed/8.,blocks(128,rng),blocks(16,rng)


def grouped(x,k):
    # Each draw reuses exactly these contiguous rows with a common weight.
    assert x.shape[1]%k==0
    return x.reshape(8,k,x.shape[1]//k,*x.shape[2:]).sum(2)


def readfile(home,tick,slot,p,key):
    path=home/RED/tick/str(slot)
    q=ar.get(path/"unit.json")
    assert q["seal"]==key
    return ar.load(thefile(path,p),q["cost"][p])


def load(home,tick,p,key,g,view):
    source=[]
    freq=[]
    fixed=[]
    target=None
    k=16 if p=="Maxwell" else 128
    j=gaps(p).index(g)
    for slot in SLOTS:
        d=readfile(home,tick,slot,p,key)
        if target is None:target=d["target"]
        else:assert np.array_equal(target,d["target"])
        if view=="joint":
            assert g==14
            x=d["joint"].reshape(k,len(GRID),2)
        elif view=="decision":
            x=d["policy"][j]
            freq.append(d["frequency"][j])
            fixed.append(d["reader"][j,:,1:,0])
        elif view=="native":
            assert p=="Maxwell"
            x=np.concatenate([d["reader"][j,:,:1,0],d["native"][j]],1)
        else:
            x=d["reader"][j,:,TRACKS.index(view)]
        source.append(x)
    den=target.reshape(k,-1,2).sum(1)
    terms=grouped(np.stack(source),k)
    extra=(grouped(np.stack(freq),k),grouped(np.stack(fixed),k))if freq else None
    return terms,den,extra


def draw(parts,plan,device="cuda",chunk=512):
    num,den,extra=parts
    s,n,m,d=num.shape
    assert s==8 and d==2 and den.shape==(n,2)
    assert (den.sum(0)>0.).all()
    def to(x):return torch.tensor(np.ascontiguousarray(x),device=device,dtype=torch.double)
    seed=to(plan[0])
    rows=to(plan[1 if n==128 else 2])
    x=to(num.reshape(s*n,m*d))
    target=to(den)
    if extra is not None:
        f,r=extra
        freq=to(f.transpose(1,0,2).reshape(n,s*N))
        fixed=to(r.transpose(1,0,2,3).reshape(n,s*N*2))
    answer=[]
    for a,b in zip(seed.split(chunk),rows.split(chunk)):
        weights=(a[:,:,None]*b[:,None]).reshape(len(b),-1)
        total=(weights@x).reshape(len(b),m,d)
        if extra is not None:
            distribution=(b@freq).reshape(len(b),s,N)
            distribution/=distribution.sum(2,True)
            costs=(b@fixed).reshape(len(b),s,N,2)
            total[:,ACTIONS.index("Matched")]=(
                a[:,:,None,None]*distribution[:,:,:,None]*costs).sum((1,2))
        answer.append(total/(b@target)[:,None])
    out=torch.cat(answer).cpu().numpy()
    assert np.isfinite(out).all()
    truth=num.sum(1)/den.sum(0)
    np.testing.assert_allclose(out[0],truth.mean(0),rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(out[1:9],truth,rtol=1.e-9,atol=1.e-10)
    return out


def labels(view):
    if view=="joint":return tuple(f"{r}+{a}"for r,a in GRID)
    if view=="native":return (PRIMARY,)+LINEAR
    if view=="decision":return ACTIONS
    return READERS


def groups(view):
    names=labels(view)
    if view=="joint":
        return dict(Envelope=names[1:],
              OtherReaders=tuple(n for n,(r,a)in zip(names,GRID)if r!=PRIMARY),
              OtherDesigns=tuple(n for n,(r,a)in zip(names,GRID)if a!=MAIN),
              External=tuple(n for n,(r,a)in zip(names,GRID)if r not in NEURAL[:12]))
    if view=="decision":
        return dict(Envelope=names[1:-1],Fixed=NAMES,Learned=METHODS[1:],
                    Variance=CHOICES[len(ORDERS):],Older=METHODS[7:],
                    **{label:(label,)for label in names[1:]})
    if view=="native":
        return dict(Envelope=LINEAR,**{k:(k,)for k in names[1:]})
    return dict(Envelope=READERS[1:],OtherTrainable=NEURAL[1:],Analytic=LINEAR,
        Established=("Trace","TraceJ0","AKR","Kriging","Adaptive","MaskedFNO","FilledFNO",
                     "DeepONet","SHRED","Senseiver","KernelGraph","OddGraph","Position"),
        Previous=NEURAL[12:]+LINEAR,**{label:(label,)for label in names[1:]})


def combine(x):
    return np.concatenate([x.mean(0,keepdims=True),x],0)


def evaluate(value,tick,gap,view,panels,macro=True):
    names=labels(view)
    assert value.shape==(len(panels),DRAWS+9,len(names),2)
    method=names[0]
    extend=combine if macro else lambda q:q
    panels=("Macro",)+panels if macro else panels
    primary=extend(value[:,:,0])
    scores=extend(value[:,0])
    ranks=[]
    refs=[]
    seeds=[]
    for row,a in zip(panels,scores):
        meta=dict(panel=row,tick=tick,gap=gap,view=view)
        order=np.argsort(a[:,0],kind="stable")
        for j,k in enumerate(order):
            ranks.append(dict(**meta,rank=j+1,method=names[k],center=a[k,0],full=a[k,1]))
    def emit(control,base,winner):
        # Per metric and per resampled cluster mixture. A flat reference and
        # ambiguous pairs can give ties. A zero denominator has no ratio.
        if not (base>0.).all():raise ValueError(("zero competitor risk",view,control))
        gain=100.*(1.-primary[:,:,0]/base[:,:,0])
        ratio=primary[:,:,1]/base[:,:,1]
        low,high,b0,b1=np.quantile(gain[:,9:],[.025,.975,.005,.995],axis=1)
        bot,top=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(panels):
            meta=dict(panel=p,tick=tick,gap=gap,view=view,method=method,reference=control)
            refs.append(dict(**meta,best=winner[i][0],full_best=winner[i][1],
                 center=primary[i,0,0],other=base[i,0,0],gain=gain[i,0],
                 low=low[i],high=high[i],low_sim=b0[i],high_sim=b1[i],
                 wins=int((gain[i,1:9]>0).sum()),full=primary[i,0,1],other_full=base[i,0,1],
                 ratio=ratio[i,0],ratio_low=bot[i],ratio_high=top[i]))
            if control in ("Envelope","Single","Matched","Learned","Fixed","Variance","Previous"):
                seeds.extend(dict(**meta,seed=SEEDS[k],gain=gain[i,k+1],ratio=ratio[i,k+1])for k in SLOTS)
    for label,group in groups(view).items():
        ids=[names.index(k)for k in group]
        x=np.take(value,ids,axis=2)
        winner=np.argmin(x[:,0],axis=1)
        best=[tuple(group[j]for j in line)for line in winner]
        if macro:best.insert(0,tuple("|".join(w)for w in zip(*best)))
        emit(label,extend(x.min(2)),best)
        if label=="Envelope":
            z=extend(x)
            ids2=np.argmin(z[:,0],axis=1)
            emit("Single",z.min(2),[tuple(group[j]for j in line)for line in ids2])
    return ranks,refs,seeds

def task(home,dest,slot,key):
    # Bounded-memory split by clock and comparison, with 8 matched lanes.
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    sealed(home,key)
    tick,kind=TICKS[slot//4],slot%4
    plan=counts()
    jobs=[]
    if kind==0:
        jobs=[(g,"paid",STEMS)for g in (14,4,8)]
        jobs.extend((8,v,("Maxwell",))for v in ("paid","native"))
    elif kind==1:
        jobs=[(g,"decision",STEMS)for g in (14,4,8)]+[(8,"decision",("Maxwell",))]
    elif kind==2:
        jobs=[(14,v,STEMS)for v in NAMES]+[(g,"Even",STEMS)for g in (4,8)]
        jobs.extend((8,v,("Maxwell",))for v in NAMES)
    elif kind==3:jobs=[(14,"joint",STEMS)]
    directory=dest/str(slot)
    files={}
    for g,view,panels in jobs:
        begin=time.monotonic()
        results=[]
        for p in panels:
            parts=load(home,tick,p,key,g,view)
            results.append(draw(parts,plan))
        arrays=np.stack(results)
        del results
        rows=evaluate(arrays,tick,g,view,panels,panels==STEMS)
        del arrays
        suffix="main" if panels==STEMS else "stress"
        prefix=f"{tick}_{view}_{g}_{suffix}"
        for tag,content in zip(("ranks","effects","seeds"),rows):
            label=f"{prefix}_{tag}.csv"
            table(directory/label,content)
            files[label]=ar.stamp(directory/label)
        print("complete",slot,prefix,round(time.monotonic()-begin,3),flush=True)
    ar.put(directory/"done.json",dict(seal=key,slot=slot,files=files))
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,slot,root,key=sys.argv[1:]
    task(Path(root),Path(dest),int(slot),key)
