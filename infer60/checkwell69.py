"""Descriptive paired replay, after both development commitments."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from reach53.budget import configure
from . import replay69 as r,well69 as db,book69 as b
from .replay69 import ar,ACTIONS,READERS,FIXED,PLANS,ORD,FORE,CPU,AUDIT
from .report69 import archive
from .report68 import average
from .report import read

LABELS=("paid","decision","joint")
HEADS=("Transport","FitMeanShell","NoHistory","RidgeStack","ResidualMLP","NoFolds",
       "NoPhase","SwapHistory","OldScoreField","OldRecenter","OldTrace","OldAKR","OldZero")
DECISIONS=("Innovation","PilotMLP","ActionMLP","NoResidual","OldRegimeValue")
DRAWS=10000
SEED=691738


def centered(z):return z-z.mean(-1,keepdims=True)
def rms(z):return np.sqrt(np.mean(z*z,-1))
def divide(x,y):return float(x/y)if y>0 else ""


def fetch(home,key):
    forecast=r.stage(home,key,FORE)
    order=r.stage(home,forecast["parent"],ORD)
    assert forecast["inventory"]==order["inventory"]==order["parent"]
    return forecast,order,r.inventory(home,forecast["inventory"])


def values(home,seals,s,t,p,g):
    forecast,order,inv=seals
    tag=t+r.name(p,g)
    pred=ar.load(home/FORE/str(s)/(tag+".npz"),forecast["slots"][str(s)]["files"][tag])
    choices=ar.load(home/ORD/str(s)/(tag+".npz"),order["slots"][str(s)]["files"][tag])
    assert forecast["slots"][str(s)]["weights"]==order["slots"][str(s)]["weights"]
    a=choices["picks"].astype(int)
    assert np.array_equal(choices["cost"].argmax(1),a[:,0])
    control=[]
    for j in range(6):
        stem=r.name(p,g)+"_"+str(j)
        path=home/CPU/(stem+".npz")
        control.append(ar.load(path,forecast["controls"][stem])["field"])
    full=np.concatenate((pred["field"],np.stack(control,axis=1)),2)
    y=db.get(home,inv,p,g,"answer").reshape(-1,16)
    assert full.shape==(len(y),6,len(READERS),16)and np.isfinite(full).all()
    assert y.dtype==full.dtype==np.float64 and (a[:,FIXED]==np.arange(6)).all()
    assert np.all(full[:,:,READERS.index("OldZero")]==0.)
    return full,a,y,pred["confidence"]


def reduce(v,a,y,conf,ctx):
    n=len(y)//54
    q=np.arange(len(y))
    block=lambda z:z.reshape(n,54,*z.shape[1:]).sum(1)
    f=centered(y)
    goal=np.stack((rms(f),rms(y)),1)
    loss=v-y[:,None,None]
    err=np.stack((rms(centered(loss)),rms(loss)),-1)
    del loss
    grid=np.stack([block(err[q,col])for col in a.T],2)
    assert grid.shape==(n,len(READERS),len(ACTIONS),2)
    np.testing.assert_allclose(grid[:,0,FIXED],block(err[:,:,0]),rtol=1.e-13,atol=1.e-14)
    act=a[:,0]
    chosen=v[q,act]
    val=err[q,act,:,0]
    decision=err[:,:,0,0]
    base=val[:,0]
    zero=goal[:,0]
    den=zero.sum()
    assert den>0 and goal[:,1].sum()>0
    aligned=[]
    # Only this descriptive diagnostic conditions on activity measured inside.
    bounds=np.array_split(np.argsort(zero,kind="stable"),4)
    for name in HEADS:
        i=READERS.index(name)
        z=centered(chosen[:,i])
        scale=rms(z)
        dot=(z*f).mean(1)
        cosine=np.divide(dot,scale*zero,out=np.zeros_like(dot),where=scale*zero>0.)
        for band,ix in enumerate([q,*bounds]):
            valid=(scale[ix]*zero[ix])>0.
            aligned.append(dict(ctx,reader=name,activity=band,n=len(ix),nonzero=valid.sum(),
                  truth_rms=zero[ix].mean(),amplitude_rms=scale[ix].mean(),
                  aligned=np.mean(dot[ix]>0),alignment=divide(cosine[ix].sum(),valid.sum()),
                  skill=divide((zero[ix]-val[ix,i]).sum(),zero[ix].sum()),
                  center=divide(val[ix,i].sum(),zero[ix].sum()),
                  rms=val[ix,i].mean(),full=divide(err[ix,act[ix],i,1].sum(),goal[ix,1].sum())))
    freq=np.eye(6)[act]
    uniform=decision.mean(1)
    hindsight=decision.min(1)
    matched=decision@freq.mean(0)
    local=freq.reshape(-1,9,6).mean(1).repeat(9,0)
    within=(decision*local).sum(1)
    score=conf[q,act,0]
    selected=score.argsort(kind="stable")[len(score)//2:]
    flat_wins=base<zero
    u=1./(1.+np.exp(-np.clip(score.astype(float),-80.,80.)))
    summary=dict(ctx,n=len(q),center=base.sum()/den,uniform=uniform.sum()/den,
         anchor=val[:,READERS.index("FitMeanShell")].sum()/den,
         best_fixed=decision.sum(0).min()/den,matched=matched.sum()/den,within=within.sum()/den,
         oracle=hindsight.sum()/den,efficiency=divide((uniform-base).sum(),(uniform-hindsight).sum()),
         true_wins=flat_wins.mean(),forecast=u.mean(),brier=np.mean((u-flat_wins)**2),
         half=divide(base[selected].sum(),zero[selected].sum()),
         win_half=flat_wins[selected].mean(),active=(zero>0.).mean())
    for j,k in enumerate(b.NAMES):summary["rate_"+k]=freq[:,j].mean()
    for k in DECISIONS:summary["by_"+k]=decision[q,a[:,ACTIONS.index(k)]].sum()/den
    # Independent per-window lookup of the same choices.
    ref=np.stack([rms(centered(chosen[:,i])-f).sum() for i in range(len(READERS))])
    np.testing.assert_allclose(grid.sum(0)[:,0,0],ref,rtol=1.e-10,atol=1.e-11)
    return dict(grid=grid,goal=block(goal)),summary,aligned


def evaluate(home,slot,key):
    seals=fetch(home,key)
    root=home/AUDIT/str(slot)
    files={}
    rows=[]
    align=[]
    for t in b.TICKS:
        for p,g in PLANS:
            ctx=dict(panel=p,gap=g,clock=t,slot=slot)
            z,h,a=reduce(*values(home,seals,slot,t,p,g),ctx)
            tag=t+r.name(p,g)+".npz"
            files[tag]=b.save(root/tag,**z)
            rows.append(h)
            align.extend(a)
            print("complete",slot,tag,flush=True)
    for k,v in (("activity.csv",align),("checks.csv",rows)):
        b.table(root/k,v)
        files[k]=ar.stamp(root/k)
    ar.put(root/"proof.json",dict(files=files,slot=slot,parent=key))


def matrix(grid,view):
    if view=="paid":return grid[:,:,:,0],READERS
    if view=="decision":return grid[:,:,0],ACTIONS
    if view in b.NAMES:return grid[:,:,:,FIXED[b.NAMES.index(view)]],READERS
    assert view=="joint"
    return grid.reshape(*grid.shape[:2],-1,2),tuple(a+"+"+j for a,j in product(READERS,ACTIONS))


def candidates(view,names):
    groups=dict(Best=np.arange(1,len(names)))
    if view=="paid"or view in b.NAMES:
        same=b.CORE
        refs=HEADS[1:]
    elif view=="decision":
        same=b.policy.STRATEGIES
        refs=DECISIONS[1:]
        groups["Fixed"]=FIXED
    else:
        same=tuple(k+"+"+j for k,j in product(b.CORE,b.policy.STRATEGIES))
        refs=("OldScoreField+OldRegimeValue","NoHistory+PilotMLP",
              "FitMeanShell+PilotMLP","RidgeStack+ActionMLP")
    groups["Paired"]=[names.index(q)for q in same[1:]]
    for ref in refs:groups[ref]=[names.index(ref)]
    return groups


def comparisons(grid,goal,view,ctx,draws=DRAWS):
    z,names=matrix(grid,view)
    assert z.shape==(8,goal.shape[1],len(names),2)
    n=goal.shape[1]
    rng=np.random.default_rng(SEED)
    slots=rng.multinomial(8,np.ones(8)/8,draws)/8
    unit=rng.multinomial(n,np.ones(n)/n,draws)
    seed=z.sum(1)/goal.sum(1)[:,None]
    scores=seed.mean(0)
    ranks=[]
    for j in np.argsort(scores[:,0],kind="stable"):
        ranks.append(dict(ctx,view=view,name=names[j],center=scores[j,0],full=scores[j,1],
                    rank=1+int((scores[:,0]<scores[j,0]).sum()),
                    full_rank=1+int((scores[:,1]<scores[j,1]).sum()),
                    wins=int((seed[:,j,0]>seed[:,0,0]).sum())))
    groups=candidates(view,names)
    best={k:np.empty((draws,2))for k in groups}
    main=np.empty((draws,2))
    # Reoptimize over challengers inside each paired cluster draw.
    for lo in range(0,draws,256):
        sl=slice(lo,min(lo+256,draws))
        wt=unit[sl]
        norm=np.einsum("jn,snk->jsk",wt,goal)
        assert np.isfinite(norm).all()and (norm>0).all()
        costs=[]
        for h in range(2):
            coeff=slots[sl,:,None]*wt[:,None,:]/norm[:,:,h,None]
            costs.append(coeff.reshape(len(wt),-1)@z[:,:,:,h].reshape(8*n,-1))
        result=np.stack(costs,2)
        main[sl]=result[:,0]
        for key,ids in groups.items():best[key][sl]=result[:,list(ids)].min(1)
    out=[]
    for key,ids in groups.items():
        j=ids[scores[list(ids),0].argmin()]
        lo,hi=np.percentile(100.*(1.-main[:,0]/best[key][:,0]),[2.5,97.5])
        out.append(dict(ctx,view=view,reference=key,proposed=names[0],best=names[j],
                center=scores[0,0],other=scores[j,0],gain=100.*(1.-scores[0,0]/scores[j,0]),
                low=lo,high=hi,full=scores[0,1],rival_full=scores[list(ids),1].min(),
                high_ratio=np.quantile(main[:,1]/best[key][:,1],.975),
                rank=1+int((scores[:,0]<scores[0,0]).sum()),candidates=len(ids)))
    return out,ranks


def report(home,key):
    fetch(home,key)
    notes=[]
    sections=[]
    records=[]
    ranks=[]
    proofs=[]
    raw={}
    for s in b.SLOTS:
        root=home/AUDIT/str(s)
        f=root/"proof.json"
        h=ar.get(f)
        assert h["parent"]==key and h["slot"]==s
        proofs.append(ar.stamp(f))
        for name,sha in h["files"].items():
            if name=="checks.csv":notes.extend(read(root/name,sha))
            elif name=="activity.csv":sections.extend(read(root/name,sha))
            else:raw.setdefault(name,[]).append(ar.load(root/name,sha))
    assert len(notes)==64 and len(sections)==64*len(HEADS)*5
    for t in b.TICKS:
        for p,g in PLANS:
            rows=raw[t+r.name(p,g)+".npz"]
            goal=np.stack([d["goal"] for d in rows])
            grid=np.stack([d["grid"] for d in rows])
            for v in (*LABELS,*b.NAMES):
                res,ordering=comparisons(grid,goal,v,dict(clock=t,panel=p,gap=g))
                records.extend(res)
                ranks.extend(ordering)
                if v in LABELS:print("effect",t,p,g,v,res[0]["best"],res[0]["gain"],flush=True)
    dest=home/"dossier69b"
    obj=dict(effects=records,ranks=ranks,checks=notes,summary=list(average(notes,("panel","gap","clock"))),
             activity=list(average(sections,("panel","gap","clock","reader","activity"))))
    for label,val in obj.items():b.table(dest/(label+".csv"),val)
    ar.put(dest/"proof.json",dict(parent=key,scores=proofs,draws=DRAWS,seed=SEED,development=True,
             choices=ACTIONS,readers=READERS,panels=db.PANELS,counts=db.COUNTS))
    archive(home,dest,["proof.json"]+[k+".csv"for k in obj],"replay69_")


if __name__=="__main__":
    configure()
    task,s,home,key=sys.argv[1:]
    if task=="report":report(Path(home),key)
    else:
        assert task==AUDIT
        evaluate(Path(home),int(s),key)
        print("end",s,flush=True)
