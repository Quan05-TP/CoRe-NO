"""Crossed source-ID and training-seed resampling, matched across media and budgets."""
from pathlib import Path
import numpy as np
import csv,sys,torch
from . import score360 as s
from .registry import ar,table
from .report69 import archive
ROOT="boot361a"
LOCK="3510c99ead42f0923ae0982c75f702639a3f6300ef2238451c4519f33434a6ce"
SEED=776433
COUNT=10000
TESTS=16
SLICES=(slice(0,500),slice(500,550))
GPU=lambda v:torch.as_tensor(v,dtype=torch.float64,device="cuda")
def inputs(home,case):
    root=home/s.ROOT
    assert ar.stamp(root/"sealed.json")==LOCK
    a=ar.get(root/"sealed.json")
    assert a["known"]==s.KNOWN and a["held"]==s.UNKNOWN
    assert a["score"]==ar.stamp(root/"scores.csv")
    for i in range(8):
        assert a["errors"][f"{case}_{i}"]==ar.get(root/f"block{case}_{i}.json")["sha"]
    with (root/"scores.csv").open()as f:rows=list(csv.DictReader(f))
    return rows,s.stack(root,case)
def weights(n):
    g=np.random.default_rng(SEED+n)
    a=np.concatenate([np.ones((1,n)),g.multinomial(n,np.full(n,1./n),size=COUNT)])
    b=np.concatenate([np.ones((1,8)),g.multinomial(8,np.full(8,1./8),size=COUNT)])
    assert np.all(a.sum(1)==n)and np.all(b.sum(1)==8)
    return a,b/8
def draw(e,kind):
    # e: 8 seeds x 3 media x K estimators x N paired source images x 9 diagnostics
    D=e[0,0,0,:,3]
    n=len(D)
    assert (e[...,3]==D).all() and (D>0).all()
    w,u=weights(n)
    E=e[...,0]
    num=E/D if kind=="mean" else E
    den=np.ones(n)if kind=="mean"else D
    W,U=GPU(w),GPU(u)
    v=(W@GPU(np.ascontiguousarray(num.reshape(-1,n))).T)/(W@GPU(den))[:,None]
    byseed=v.reshape(COUNT+1,*num.shape[:-1])
    joint=(byseed*U[:,:,None,None]).sum(1)
    # Direct sum using duplicated source IDs and seeds, independently of the GPU matrix path.
    small=[]
    for j in range(7):
        idx=np.repeat(np.arange(n),w[j].astype(int))
        g=np.repeat(np.arange(8),(8*u[j]).astype(int))
        g1=E[g][...,idx]
        small.append(((g1/D[idx]).mean(-1)if kind=="mean"else g1.sum(-1)/D[idx].sum()).mean(0))
    assert np.allclose(np.stack(small),joint[:7].cpu().numpy(),atol=2e-12,rtol=2e-12)
    return joint,byseed[0],byseed.mean(1),(byseed[:1]*U[:,:,None,None]).sum(1)
def summary_stat(v,seeds,names,key,ours,which,group,macro_oracle=False):
    assert ours not in which
    if macro_oracle:
        sel=v[:,:,which]
        comp,idx=sel.min(2)
        rival="|".join(names[which[j]]for j in idx[0].tolist())
        delta=comp.mean(1)-v[:,:,ours].mean(1)
        per=seeds[:,:,which]
        matched=torch.stack([per[:,m,idx[0,m]]for m in range(3)],1).mean(1)
        wins=(seeds[:,:,ours].mean(1)<matched).sum()
        oracle=(seeds[:,:,ours].mean(1)<per.min(2).values.mean(1)).sum()
        moved=(idx[1:]!=idx[0]).any(1)
        anchor=v[0,:,ours].mean()
        alt=comp[0].mean()
    else:
        best,idx=v[:,which].min(1)
        delta=best-v[:,ours]
        b=which[int(idx[0])]
        rival=names[b]
        wins=(seeds[:,ours]<seeds[:,b]).sum()
        oracle=(seeds[:,ours]<seeds[:,which].min(1).values).sum()
        moved=(idx[1:]!=idx[0])
        anchor=v[0,ours]
        alt=best[0]
    q=delta.new_tensor([.025,.975,.025/TESTS,1-.025/TESTS])
    lo,hi,adj,top=torch.quantile(delta[1:],q).tolist()
    return dict(**key,method=names[ours],pool=group,rival=rival,primary=float(anchor),alternative=float(alt),
         gain=float(delta[0]),percent=float(delta[0]/alt*100),lower=lo,upper=hi,low16=adj,high16=top,
         fixed_wins=int(wins),per_seed_wins=int(oracle),positive=float((delta[1:]>0).double().mean()),
         change=float(moved.double().mean()))
def work(root,home,i):
    torch.set_num_threads(1)
    case=i//4
    part=i//2%2
    a=i%2
    scores,raw=inputs(home,case)
    e=raw[:,:,a,:,SLICES[part],:]
    names=s.NAMES[case]
    p=names.index(s.PRIMARY[case])
    alts=[k for k in range(len(names))if k!=p]
    neural=[k for k in alts if names[k]in s.TRAIN[case]]
    classical=[k for k in alts if k not in neural]
    subsets={"all":alts,"trained":neural,"classical":classical}
    contrasts=((("AdaptiveUNet","UNet"),("AdaptiveFNO","FNO"),("Soft","Free"),("Global","Soft")),
               (("Scaled","Fixed"),("Bank","Raw"),("Fourier","RawFNO"),("Fixed","Raw"),("Neural","Raw")))[case]
    main=[];pairs=[];sensitivity=[]
    core=dict(mode=s.MODES[case],part=s.SPLITS[part],axis=s.AXES[a])
    assert e.shape==(8,3,len(names),(500,50)[part],9)
    for kind in ("mean","ratio"):
        joint,seeds,only_source,only_seed=draw(e,kind)
        for m,medium in enumerate((*s.MEDIUM,"macro")):
            key=dict(**core,medium=medium)
            fun=lambda v:v[:,m]if m<3 else v.mean(1)
            v,u=fun(joint),fun(seeds)
            tab={r["method"]:float(r[kind])for r in scores if all(r[f]==a0 for f,a0 in key.items())}
            assert set(tab)==set(names)
            assert max(abs(float(v[0,j])-tab[k])for j,k in enumerate(names))<2.e-11
            key=dict(**key,metric=kind)
            for tag,ids in subsets.items():
                main.append(summary_stat(v,u,names,key,p,ids,tag))
            if m==3:
                main.append(summary_stat(joint,seeds,names,key,p,alts,"per_medium_oracle",True))
            for l,g in (("source",only_source),("seed",only_seed)):
                sensitivity.append(summary_stat(fun(g),u,names,key,p,alts,l))
            for j in alts:
                pairs.append(summary_stat(v,u,names,key,p,[j],"fixed"))
            for lhs,rhs in contrasts:
                pairs.append(summary_stat(v,u,names,key,names.index(lhs),[names.index(rhs)],"mechanism"))
    ar.put(root/f"job{i}.json",dict(job=i,score=LOCK,core=core,compare=main,details=pairs,confidence=sensitivity))
    print("end",i,len(main),len(pairs),flush=True)
def summary(root,home):
    jobs=[ar.get(root/f"job{i}.json")for i in range(8)]
    assert all(z["job"]==i and z["score"]==LOCK for i,z in enumerate(jobs))
    hashes={}
    for b in ("compare","details","confidence"):
        rows=[r for j in jobs for r in j[b]]
        f=root/(b+".csv")
        table(f,rows)
        hashes[f.name]=ar.stamp(f)
        if b=="compare":
            final=[r for r in rows if r["medium"]=="macro" and r["metric"]=="mean" and r["pool"]=="all"]
            assert len(final)==8
            for r in final:print(r["mode"],r["part"],r["axis"],r["rival"],*[round(r[k],6)for k in ("gain","lower","upper")],r["fixed_wins"])
    ar.put(root/"sealed.json",dict(score=LOCK,seed=SEED,count=COUNT,adjustment=TESTS,hashes=hashes))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*hashes,"sealed.json"],"pack361_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:work(root,home,int(job))
