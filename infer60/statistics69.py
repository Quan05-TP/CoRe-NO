"""Paired full-trajectory reweighting on the two A800 hosts.

Run simultaneous challenger selection on the GPU. No local arrays are
needed to reproduce the intervals. Nominal draw, eight individual seeds
and bootstrap draws are computed on exactly the same code path.
"""
from pathlib import Path
from itertools import product
import sys,torch
import numpy as np
from reach53.budget import configure
from . import book69 as b,reduce69 as score
from .book69 import ar,PANELS,RUNS,TICKS,GAPS,SLOTS,READERS,ACTIONS,ALL,FIXED,NAMES

VIEWS=("paid","decision","joint")
SCHEMES=("Trajectory","Operator")
SENSITIVITY="Initial"
MACRO=("Mean","Article")
LABELS=MACRO+PANELS
DRAWS=10000
SEED=6919091
WEIGHTS=np.array([[.25,.25,.25,.25],[1/6,1/6,1/3,1/3]],dtype="d")
JOBS=tuple(product(TICKS,GAPS,SCHEMES))


def identities(home):
    values={}
    for p in PANELS:
        f=home/b.inherited.SPLIT/(p+".json")
        z=ar.get(f)
        assert len(z)==RUNS[p] and all(k["run"]==i for i,k in enumerate(z))
        values[p]={k:np.array([a["metadata"][k] for a in z])for k in ("group","family")}
        ins=np.unique([a["initial"]for a in z],return_inverse=True)[1]
        values[p]["initial"]=ins
        assert len(np.unique(values[p]["group"]))==RUNS[p]
    return values


def plan(meta,size=DRAWS):
    gen=np.random.default_rng(SEED)
    def draw(n):
        return gen.multinomial(n,np.ones(n)/n,size).astype("d")
    def group(p,k):
        tag,inv=np.unique(meta[p][k],return_inverse=True)
        return draw(len(tag))[:,inv]
    def block(p):
        v=np.zeros((size,RUNS[p]))
        family=meta[p]["family"]
        for f in np.unique(family):
            q=np.flatnonzero(family==f)
            v[:,q]=draw(len(q))
        return v
    def expand(v):return np.vstack((np.ones((9,v.shape[1])),v))
    seed=np.vstack((np.ones((1,8))/8.,np.eye(8),draw(8)/8.))
    rr=group("Reaction","family")
    ini=group("Reaction","initial")
    # Every one of the twelve parameter files must contain each initial.
    assert len(set(zip(meta["Reaction"]["initial"],meta["Reaction"]["family"])))==60
    assert len(set(meta["Reaction"]["initial"]))==5
    z=dict(Wave=expand(block("Wave")),Heat=expand(block("Heat")),
           Reaction=expand(rr),Vortex=expand(draw(RUNS["Vortex"])))
    v=dict(z,Wave=expand(group("Wave","family")),Heat=expand(group("Heat","family")),
           Reaction=expand(rr*ini))
    d=dict(z,Reaction=expand(ini))
    for cohort in (z,v,d):
        for p,x in cohort.items():
            assert x.shape==(size+9,RUNS[p]) and (x>=0).all()
            np.testing.assert_allclose(x.sum(1),RUNS[p])
    return seed,dict(Trajectory=z,Operator=v,Initial=d)


def names(view):
    if view=="joint":return tuple(k+"+"+j for k,j in product(READERS,ACTIONS))
    if view=="decision":return ALL
    assert view=="paid"or view in NAMES
    return READERS


def subsets(view):
    ns=names(view)
    other=tuple(s for s in ns[1:] if s!="Hindsight")
    eligible=dict(Envelope=other)
    if view=="joint":
        eligible["Paired"]=tuple(k+"+"+j for k,j in product(b.CORE,b.policy.STRATEGIES))[1:]
        eligible["OldGrid"]=tuple(k+"+"+j for k in READERS if k.startswith("Old")
                                   for j in ACTIONS if j.startswith("Old"))
        eligible["Fixed"]=tuple(k+"+"+ACTIONS[i]for k in READERS for i in FIXED)
        eligible["Replaced"]=tuple(k+"+"+j for k,j in product(READERS[1:],ACTIONS[1:]))
        refs=("OldScoreField+OldRegimeValue","OldScreened+OldScreenValue",
              "FitMeanShell+PilotMLP","NoHistory+PilotMLP","ResidualMLP+ActionMLP",
              "OldTrace+OldBack","OldAKR+OldBack")
    elif view=="decision":
        eligible["Paired"]=b.policy.STRATEGIES[1:]
        eligible["Fixed"]=tuple(ACTIONS[k]for k in FIXED)
        eligible["Legacy"]=tuple(x for x in ACTIONS if x.startswith("Old"))
        refs=(*b.SELECT[1:],"OldRegimeValue","OldScreenValue",*b.EXTRA[:-1])
    else:
        eligible["Paired"]=b.CORE[1:]
        eligible["NewBase"]=b.SOLVERS
        eligible["Legacy"]=tuple("Old"+k for k in b.sup.READOUT)
        eligible["History"]=tuple("Old"+k for k in b.ext.METHODS)
        refs=(*b.NEW[1:],"OldScoreField","OldGradient","OldMeanShell","OldSelfScale",
              "OldRecenter","OldTrace","OldAKR","OldZero","OldScreened",
              "OldMaskedFNO","OldDeepONet","OldSHRED","OldSenseiver")
    for k in refs:eligible[k]=(k,)
    assert set().union(*eligible.values())==set(other)
    return eligible


def batch(home,p,t,g,stamp):
    samples=[score.load(home,i,t,p,g,stamp)for i in SLOTS]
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
    return torch.cat((torch.tensordot(data.new_tensor(WEIGHTS),data,dims=([1],[0])),data),0)


def compare(view,tick,g,scheme,scores):
    ns=names(view)
    assert scores.shape[0]==4 and scores.shape[2:]==(len(ns),2)
    idx={k:j for j,k in enumerate(ns)}
    main=extend(scores[:,:,0]).cpu().numpy()
    points=extend(scores[:,:9]).cpu().numpy()
    ctx=dict(gap=g,clock=tick,view=view)
    effects=[]
    ranks=[]
    seeds=[]
    if scheme==SCHEMES[0]:
        eligible=np.array([k!="Hindsight"for k in ns])
        for p,values in zip(LABELS,points):
            r=[np.searchsorted(np.sort(values[0,eligible,q]),values[0,:,q])+1 for q in range(2)]
            wins=(values[1:,:,0]>values[1:,:1,0]).sum(0)
            for j in np.argsort(r[0],kind="stable"):
                ranks.append(dict(ctx,panel=p,method=ns[j],rank=int(r[0][j])if eligible[j]else "",
                               rank_full=int(r[1][j])if eligible[j]else "",center=values[0,j,0],
                               full=values[0,j,1],wins=int(wins[j])))

    def effect(ref,r,win):
        assert (r>0.).all() and r.shape==main.shape,ref
        gain=100.*(1.-main[:,:,0]/r[:,:,0])
        ratio=main[:,:,1]/r[:,:,1]
        low,high,ls,hs=np.quantile(gain[:,9:],[.025,.975,.00625,.99375],axis=1)
        rl,rh=np.quantile(ratio[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(LABELS):
            if scheme==SENSITIVITY and p not in MACRO+("Reaction",):continue
            row=dict(ctx,panel=p,method=ns[0],reference=ref)
            effects.append(dict(row,scheme=scheme,best=win[i][0],best_full=win[i][1],
                center=main[i,0,0],rival=r[i,0,0],gain=gain[i,0],low=low[i],high=high[i],
                low4=ls[i],high4=hs[i],wins=int((gain[i,1:9]>0.).sum()),full=main[i,0,1],
                other_full=r[i,0,1],ratio=ratio[i,0],ratio_low=rl[i],ratio_high=rh[i]))
            if scheme==SCHEMES[0] and view in VIEWS:
                seeds.extend(dict(row,slot=k,loss=main[i,k+1,0],other=r[i,k+1,0],
                                 gain=gain[i,k+1],ratio=ratio[i,k+1])for k in SLOTS)

    for name,group in subsets(view).items():
        ids=[idx[k]for k in group]
        best=torch.full_like(scores[:,:,0],torch.inf)
        single=torch.full_like(best[:2],torch.inf)
        paired=name in ("Envelope","Paired")
        for j in range(0,len(ids),256):
            selected=scores.index_select(2,torch.tensor(ids[j:j+256],device=scores.device))
            best=torch.minimum(best,selected.amin(2))
            if paired:
                avg=torch.tensordot(selected.new_tensor(WEIGHTS),selected,dims=([1],[0]))
                single=torch.minimum(single,avg.amin(2))
        winners=[tuple(group[j] for j in pair)for pair in np.argmin(np.take(points[:,0],ids,1),axis=1)]
        labels=list(winners)
        for j in range(2):
            labels[j]=tuple("|".join(x[h] for x in winners[2:])for h in (0,1))
        effect(name,extend(best).cpu().numpy(),labels)
        if paired:
            label="Single"if name=="Envelope"else"PairedSingle"
            effect(label,torch.cat((single,best),0).cpu().numpy(),winners)
    return ranks,effects,seeds

def influence(raw,view,tick,g,p,meta):
    keys=names(view)
    elig=[i for i,k in enumerate(keys)if i and k!="Hindsight"]
    rows=[]
    for k in ("group","family","initial"):
        desc=meta[p][k]
        if k!="group"and len(np.unique(desc))==len(desc):continue
        v=terms(raw,view).mean(0)
        allmass=raw["target"][0,:,0].sum()
        for i,q in enumerate(np.unique(desc)):
            keep=desc!=q
            s=v[keep].sum(0)
            den=raw["target"][0,keep,0].sum()
            if view=="decision":
                freq=raw["frequency"][:,keep].sum(1)
                freq=freq/freq.sum(-1,keepdims=True)
                fixed=raw["fixed"][:,keep].sum(1)
                s[ALL.index("Matched")]=(freq[:,:,None]*fixed).sum(1).mean(0)
            j=elig[s[elig,0].argmin()]
            rows.append(dict(view=view,panel=p,gap=g,clock=tick,scheme=k,index=i,
               n=len(keep),drop=int((~keep).sum()),mass=1.-den/allmass,reference=keys[j],
               loss=score.frac(s[0,0],den),other=score.frac(s[j,0],den),
               gain=score.frac(100.*(s[j,0]-s[0,0]),s[j,0])if den>0. else ""))
    return rows


def evaluate(raw,meta,tick,g,scheme,view,device="cuda",size=DRAWS):
    seed,w=plan(meta,size)
    def tensor(p,a):return matrices(raw[p],view,seed,w[a][p],device)
    # Assign panels directly to avoid a second book-sized memory allocation.
    result=torch.empty((4,len(seed),len(names(view)),2),device=device,dtype=torch.double)
    for j,p in enumerate(PANELS):result[j]=tensor(p,scheme)
    ranks,effects,seeds=compare(view,tick,g,scheme,result)
    changes=[]
    if scheme==SCHEMES[0]:
        result[PANELS.index("Reaction")]=tensor("Reaction",SENSITIVITY)
        effects.extend(compare(view,tick,g,SENSITIVITY,result)[1])
        if view in VIEWS:
            for p in PANELS:changes.extend(influence(raw[p],view,tick,g,p,meta))
    return dict(ranks=ranks,effects=effects,seeds=seeds,influence=changes)


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    b.sealed(home,key)
    b.split(home)
    tick,g,scheme=JOBS[slot]
    meta=identities(home)
    raw={p:batch(home,p,tick,g,key) for p in PANELS}
    root=home/b.STATS/str(slot)
    files={}
    for view in VIEWS+NAMES:
        data=evaluate(raw,meta,tick,g,scheme,view)
        for category,rows in data.items():
            if rows:
                f=root/(view+"_"+category+".csv")
                b.table(f,rows)
                files[f.name]=ar.stamp(f)
        print("complete",slot,tick,g,scheme,view,len(data["effects"]),flush=True)
        del data
    ar.put(root/"proof.json",dict(slot=slot,seal=key,clock=tick,gap=g,scheme=scheme,files=files,
           seed=SEED,draws=DRAWS,parents=[ar.stamp(score.path(home,s)/"proof.json")for s in SLOTS]))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,home,key=sys.argv[1:]
    assert job==b.STATS
    run(Path(home),int(i),key)
