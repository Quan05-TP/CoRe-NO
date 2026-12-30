"""Trajectory- and seed-paired uncertainty on H72, including joint re-selection."""
from pathlib import Path
from itertools import product
import sys,torch
import numpy as np
from reach53.budget import configure
from . import compare72 as b, score72 as score, transfer72 as tr, laws72 as pde
from .compare72 import ar,TICKS,SLOTS,READERS,ACTIONS,ALL,FIXED
from .registry import table
from .laws72 import GAPS,NAMES as PRIMARY
from reach53.aperture import NAMES
PANELS=PRIMARY
STATS="stats72a"
VIEWS=("paid","decision","joint")
SCHEMES=("Balanced","Population")
DRAWS=10000
SEED=724471
JOBS=tuple(product(TICKS,GAPS,SCHEMES))
LABELS=("Mean",)+PRIMARY


def strata():
    j=np.arange(pde.TOTAL)%pde.BATCH
    return (j//6)*3+(j//2%3)


def plan(size=DRAWS):
    gen=np.random.default_rng(SEED)
    def sample(n):return gen.multinomial(n,np.ones(n)/n,size).astype("d")
    def full(x):return np.vstack((np.ones((9,x.shape[1])),x))
    seeds=np.vstack((np.ones((1,8))/8.,np.eye(8),sample(8)/8.))
    group=strata()
    def balanced():
        u=np.zeros((size,pde.TOTAL))
        for j in range(9):
            idx=group==j
            assert idx.sum()==16
            u[:,idx]=sample(16)
        return full(u)
    return seeds,dict(Balanced=(balanced(),balanced()),
          Population=(full(sample(pde.TOTAL)),full(sample(pde.TOTAL))))


def names(view):
    if view=="joint":return tuple(k+"+"+j for k,j in product(READERS,ACTIONS))
    if view=="decision":return ALL
    assert view=="paid"or view in NAMES
    return READERS


def subsets(view):
    ns=names(view)
    other=tuple(k for k in ns[1:]if k!="Hindsight")
    eligible=dict(Envelope=other)
    if view=="joint":
        eligible["Paired"]=tuple(x+"+"+y for x,y in product(b.HEADS,b.RULES))[1:]
        eligible["Fixed"]=tuple(x+"+"+ACTIONS[i]for x in READERS for i in FIXED)
        eligible["Legacy"]=tuple(x+"+"+y for x in b.b.READERS for y in b.b.ACTIONS)
        refs=("Tangent+RegretField","OldSelfScale+OldDense","OldAKR+OldBack","OldTrace+OldBack",
              "H72NoPast+H72NoRecord","H72NoSpectrum+H72Contrast","H72Projection+H72NoCurrent")
    elif view=="decision":
        eligible["Paired"]=b.RULES[1:]
        eligible["Fixed"]=tuple(ACTIONS[k]for k in FIXED)
        eligible["Legacy"]=b.b.ACTIONS
        refs=(*b.ANEW[1:],"RegretField","NoPilot","NoProxy","Innovation","OldLowEnergy",*b.b.EXTRA[:-1])
    else:
        eligible["Paired"]=b.HEADS[1:]
        eligible["Legacy"]=b.b.READERS
        refs=(*b.RNEW[1:],"Tangent","NoPast","OldScoreField","OldGradient","OldMeanShell","OldSelfScale",
              "OldRecenter","OldTrace","OldAKR","OldZero","OldScreened","OldExactH53",
              "OldMaskedFNO","OldDeepONet","OldSHRED","OldSenseiver","Transport","FitMeanShell",
              "OldIncrement_0","OldRawPlane","OldHalfStep","OldWaveSet")
    for k in refs:eligible[k]=(k,)
    assert all(set(y)<=set(other)for y in eligible.values())
    return eligible


def batch(home,p,t,g,stamp):
    samples=[score.packed(home,i,t,p,g,stamp)for i in SLOTS]
    assert all(np.array_equal(v["target"],samples[0]["target"])for v in samples)
    return {k:np.stack([v[k]for v in samples])for k in samples[0]}


def terms(raw,view):
    if view=="joint":return raw["grid"].reshape(8,-1,len(READERS)*len(ACTIONS),2)
    if view=="decision":return raw["decision"]
    j=0 if view=="paid" else FIXED[NAMES.index(view)]
    return raw["grid"][:,:,:,j]


def matrices(raw,view,seed,units,device):
    to=lambda v:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.double)
    v=terms(raw,view)
    n=v.shape[1]
    assert v.shape==(8,n,len(names(view)),2) and units.shape==(len(seed),n)
    s=to(seed)
    w=to(units)
    scale=w@to(raw["target"][0])
    if not (scale>0.).all():raise ValueError("Zero denominator for an outcome or resample, no pass")
    a=(s[:,:,None]*w[:,None]).reshape(len(seed),8*n)
    r=(a@to(v.reshape(8*n,-1))).reshape(len(s),v.shape[2],2)
    if view=="decision":
        layout=(w@to(raw["frequency"].transpose(1,0,2).reshape(n,-1))).reshape(len(s),8,6)
        layout/=layout.sum(-1,True)
        fixed=(w@to(raw["fixed"].transpose(1,0,2,3).reshape(n,-1))).reshape(len(s),8,6,2)
        r[:,ALL.index("Matched")]=(s[:,:,None,None]*layout[:,:,:,None]*fixed).sum((1,2))
    result=r/scale[:,None]
    assert torch.isfinite(result).all()and (result>=0).all()
    per=v.sum(1)/raw["target"][0].sum(0)
    np.testing.assert_allclose(result[1:9].cpu(),per,rtol=1.e-8,atol=1.e-12)
    np.testing.assert_allclose(result[0].cpu(),per.mean(0),rtol=1.e-8,atol=1.e-12)
    return result


def extend(data):
    return torch.cat((data.mean(0,keepdim=True),data),0)


def compare(view,tick,g,scheme,scores):
    ns=names(view)
    assert scores.shape[0]==2 and scores.shape[2:]==(len(ns),2)
    idx={k:j for j,k in enumerate(ns)}
    main=extend(scores[:,:,0]).cpu().numpy()
    points=extend(scores[:,:9]).cpu().numpy()
    ctx=dict(gap=g,clock=tick,view=view)
    effects=[]
    seeds=[]

    def effect(ref,r,win):
        assert (r>0.).all() and r.shape==main.shape,ref
        gain=100.*(1.-main[:,:,0]/r[:,:,0])
        ratio=main[:,:,1]/r[:,:,1]
        low,high=np.quantile(gain[:,9:],[.025,.975],axis=1)
        rl,rh=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(LABELS):
            row=dict(ctx,panel=p,method=ns[0],reference=ref)
            effects.append(dict(row,scheme=scheme,best=win[i][0],best_full=win[i][1],
                center=main[i,0,0],rival=r[i,0,0],gain=gain[i,0],low=low[i],high=high[i],
                wins=int((gain[i,1:9]>0.).sum()),full=main[i,0,1],
                other_full=r[i,0,1],ratio=ratio[i,0],ratio_low=rl[i],ratio_high=rh[i]))
            if scheme==SCHEMES[0] and view in VIEWS:
                seeds.extend(dict(row,slot=k,loss=main[i,k+1,0],other=r[i,k+1,0],
                                 gain=gain[i,k+1],ratio=ratio[i,k+1])for k in SLOTS)

    for name,group in subsets(view).items():
        ids=[idx[k]for k in group]
        best=torch.full_like(scores[:,:,0],torch.inf)
        single=torch.full_like(best[:1],torch.inf)
        paired=name in ("Envelope","Paired")
        for j in range(0,len(ids),256):
            selected=scores.index_select(2,torch.tensor(ids[j:j+256],device=scores.device))
            best=torch.minimum(best,selected.amin(2))
            if paired:single=torch.minimum(single,selected.mean(0,True).amin(2))
        winners=[tuple(group[j] for j in pair)for pair in np.argmin(np.take(points[:,0],ids,1),axis=1)]
        labels=list(winners)
        labels[0]=tuple("|".join(x[h] for x in winners[1:])for h in (0,1))
        effect(name,extend(best).cpu().numpy(),labels)
        if paired:
            label="Single"if name=="Envelope"else"PairedSingle"
            effect(label,torch.cat((single,best),0).cpu().numpy(),winners)
    return effects,seeds


def slice_scores(x,view,ids):
    # Recompute frequency-matched action proportions in each archive, material
    # class or geometry. Keep completely static cases as undefined ratios.
    target=x["target"][0,ids].sum(0)
    v=terms(x,view)[:,ids].sum(1)
    if view=="decision":
        a=x["frequency"][:,ids].sum(1)
        w=a/a.sum(1,keepdims=True)
        v[:,ALL.index("Matched")]=(w[...,None]*x["fixed"][:,ids].sum(1)).sum(1)
    return np.divide(v,target,out=np.full_like(v,np.nan),where=target>0.)


def describe(raw,view,t,g):
    ns=names(view)
    alt=subsets(view)
    labels={k:x for k,x in alt.items()if k in ("Envelope","Paired","Fixed",
       "Legacy","OldZero","OldTrace","OldAKR","OldSelfScale","H72NoPast","H72NoSpectrum",
       "H72NoResidual","H72NoAudit","H72NoCurrent","H72NoRecord","Uniform","Matched",
       "WithinHole","FieldNoDrift","FieldPermute","FieldSpaceOnly","FieldRawWindow")}
    locs={k:np.array([ns.index(m)for m in group]) if len(group)<100 else
           np.flatnonzero(np.isin(ns,group))for k,group in labels.items()}
    results={p:slice_scores(raw[p],view,slice(None))for p in PANELS}
    results["Mean"]=np.mean([results[p]for p in PRIMARY],0)
    for p in PANELS:
        for j in range(3):
            results[p+"Scale"+str(j)]=slice_scores(raw[p],view,np.flatnonzero((strata()//3)==j))
            results[p+"Rate"+str(j)]=slice_scores(raw[p],view,np.flatnonzero((strata()%3)==j))
    rank=[]
    effects=[]
    seeds=[]
    eligible=np.array([k!="Hindsight"for k in ns])
    for p,s in results.items():
        point=s.mean(0)
        ctx=dict(gap=g,clock=t,view=view,panel=p)
        if not np.isfinite(point).all():
            effects.append(dict(ctx,reference="Undefined",method=ns[0],best="",center="",rival="",
                                gain="",rank="",full="",best_full="",ratio="",wins=""))
            continue
        orders=np.searchsorted(np.sort(point[eligible,0]),point[:,0])+1
        full=np.searchsorted(np.sort(point[eligible,1]),point[:,1])+1
        wins=(s[:,:,0]>s[:,:1,0]).sum(0)
        ix=np.argsort(orders,kind="stable")
        if view=="joint"and p not in LABELS:
            # Keep 30 front-runners plus the nominee for subgroup tables.
            ix=list(dict.fromkeys([0,*ix[:30]]))
        for j in ix:
            rank.append(dict(ctx,method=ns[j],rank=int(orders[j])if eligible[j]else "",
                    rank_full=int(full[j])if eligible[j]else "",center=point[j,0],
                    full=point[j,1],wins=int(wins[j])))
        for ref,ids in locs.items():
            j,k=ids[point[ids].argmin(0)]
            gain=score.frac(point[j,0]-point[0,0],point[j,0])
            ratio=score.frac(point[0,1],point[k,1])
            effects.append(dict(ctx,reference=ref,method=ns[0],best=ns[j],
                center=point[0,0],rival=point[j,0],gain=100.*gain if gain!=""else"",
                rank=int(orders[0]),full=point[0,1],best_full=ns[k],ratio=ratio,
                wins=int((s[:,0,0]<s[:,ids,0].min(1)).sum())))
            if view in VIEWS and ref in ("Envelope","Paired","OldAKR","OldTrace","NumMeanShell","Uniform"):
                for u in range(8):
                    rival=s[u,ids,0].min()
                    value=score.frac(rival-s[u,0,0],rival)
                    seeds.append(dict(ctx,reference=ref,slot=u,center=s[u,0,0],rival=rival,
                           gain=100.*value if value!=""else""))
    return dict(ranks=rank,grouped=effects,perseed=seeds)


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    tr.file(home,tr.FORE,key)
    t,g,scheme=JOBS[slot]
    raw={p:batch(home,p,t,g,key)for p in (PANELS if scheme==SCHEMES[0]else PRIMARY)}
    root=home/STATS/str(slot)
    seed,w=plan()
    files={}
    for view in VIEWS+NAMES:
        scores=torch.empty((2,len(seed),len(names(view)),2),device="cuda",dtype=torch.double)
        for i,p in enumerate(PRIMARY):
            scores[i]=matrices(raw[p],view,seed,w[scheme][i],"cuda")
        effects,seeds=compare(view,t,g,scheme,scores)
        del scores
        values=dict(effects=effects,seeds=seeds)
        if scheme==SCHEMES[0]:values.update(describe(raw,view,t,g))
        for category,rows in values.items():
            if rows:
                f=root/(view+"_"+category+".csv")
                table(f,rows)
                files[f.name]=ar.stamp(f)
        print("complete",slot,t,g,scheme,view,len(effects),flush=True)
    ar.put(root/"proof.json",dict(slot=slot,seal=key,clock=t,gap=g,scheme=scheme,files=files,
           seed=SEED,draws=DRAWS,parents=[ar.stamp((home/score.RED/str(s))/"proof.json")for s in SLOTS]))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,home,key=sys.argv[1:]
    assert job==STATS
    run(Path(home),int(i),key)
