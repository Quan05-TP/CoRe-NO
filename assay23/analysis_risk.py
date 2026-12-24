"""Curator reconstruction of public units and blind forecasts.

Nothing in the fit or prediction path imports this module. Require
the published forecast manifest and verify every fit before opening
the first reference. Preserve paired, unreduced seed and group axes.
"""
from pathlib import Path
import numpy as np
import json,time,sys,csv
from . import recipe as R,collect as K
from .recipe import C,L,B
from observatory.h21.panels import aligned
from observatory.h22.paired_risk import rms,gain,weights,resample,bands

MAIN=("Wave-Layer","Wave-Gauss","Forced")
PANEL=MAIN+("Mixing",)
SHAPES=((240,1),(240,1),(40,5),(5,6))
MASS=np.array([.25,.25,.50])
METHODS=(R.PRIMARY,)+tuple(v for v in R.ALL if v!=R.PRIMARY)
DESIGNS=("pilot",*R.MODES)
WORK=("timed","fixed")
CONTESTS=(*DESIGNS,"expanded")
REPS=10000
RNG=519621


def structure():
    order=K.perm()
    if not np.array_equal(np.sort(order),np.arange(R.N)):raise ValueError("permutation")
    index=order.argsort()
    result={k:[] for k in PANEL}
    pos=0
    for k,i,n in K.roster():
        result[k].append(index[pos:pos+n])
        pos+=n
    groups={k:np.stack(v)for k,v in result.items()}
    if pos!=R.N or tuple(t.shape for t in groups.values())!=SHAPES:raise ValueError("panels")
    if not np.array_equal(np.sort(np.concatenate([q.ravel()for q in groups.values()])),np.arange(R.N)):
        raise ValueError("partition")
    return groups


def read(root,pin,sim,pack):
    published=R.SOURCE/"PREDICTIONS_SHA256.txt"
    if not published.exists()or published.read_text().split()!=[pin,"seal.json"]:
        raise ValueError("missing or different prediction digest")
    first=(R.SOURCE/"INVENTORY_SHA256.txt").read_text().split()
    if first!=[R.sha(root/"inventory.json"),"inventory.json"]:raise ValueError("inventory digest")
    receipt=R.inspect(root,pin)
    blind=root.parent/"blind"
    sealed=root.parent/"sealed"
    if receipt!=R.inventory(sim,pack,blind):raise ValueError("inputs drifted")
    X=R.data_inputs(blind)
    rec=receipt["policy"]
    choice=np.asarray(rec["choice"],dtype=int)
    if choice.shape!=(R.N,) or not np.isin(choice,(0,1)).all():raise ValueError("policy")
    meta=sealed/"cohort.json"
    if R.sha(meta)!=R.doc(blind/"blind.json")["cohort"]:raise ValueError("curator digest")
    table=R.doc(meta)
    if table["counts"]!=[1816,1200,5]:raise ValueError("groups")
    q=table["entries"]
    if [(v["key"],v["index"],v["n"])for v in q]!=list(K.roster()):raise ValueError("members")
    a,b,t=np.transpose(K.R.S.GRID)
    ix=structure()
    xs=[]
    ys=[]
    for v in q:
        block=sealed/v["key"]
        stem=str(v["index"])
        x=block/"cache"/(stem+".npz")
        y=block/"reference"/(stem+".npz")
        s=R.doc(block/"proof"/(stem+".json"))
        if s!=v["meta"] or R.sha(x)!=s["input"]or R.sha(y)!=s["response"]:
            raise ValueError(("row digest",v["key"],stem))
        n=v["n"]
        with np.load(x,allow_pickle=False)as f:
            values=f["x"].reshape(n,13,20,20)
        if not np.isfinite(values).all()or values[:,:,5:15,5:15].any():raise ValueError("mask")
        xs.append(values[:,12+t,a,b])
        with np.load(y,allow_pickle=False)as f:field=aligned(f["delta"])
        if field.shape!=(n,500):raise ValueError("labels")
        ys.append(field)
    np.testing.assert_array_equal(X,np.vstack(xs)[K.perm()].astype("<f4"))
    Y=np.ascontiguousarray(np.vstack(ys)[K.perm()],dtype=np.float64)
    return X,Y,ix,choice,np.asarray(rec["score"],dtype=float)


def csvfile(f,rows):
    it=iter(rows)
    head=next(it)
    with f.open("x",encoding="utf8",newline="")as fp:
        writer=csv.DictWriter(fp,fieldnames=list(head),lineterminator="\n")
        writer.writeheader()
        writer.writerow(head)
        writer.writerows(it)


def load(root,arm,mode,seed,keys=None):
    a,b=R.handles(root,arm,mode,seed)
    r=R.doc(a)
    if r["sha"]!=R.sha(b):raise ValueError("prediction drift")
    with np.load(b,allow_pickle=False)as f:
        v={k:np.ascontiguousarray(f[k],dtype=np.float64)for k in (f.files if keys is None else keys)}
    return r,v


def route(stack,choice):
    if stack.shape[:2]!=(2,len(choice)):raise ValueError("layout")
    return stack[choice,np.arange(len(choice))]


def reader(root,arm,seed,choice,keys=None):
    x=[load(root,arm,m,seed,keys)[1]for m in R.MODES]
    return {k:route(np.stack([q[k]for q in x]),choice)for k in x[0]}


def compare_row(r):
    checks=r["checks"]
    find=lambda j: next(v[1]for v in checks if v[0]==j)
    return {k:r[k]for k in ("arm","seed","mode","slot","seconds","elapsed","thread",
                "step","cap","batch","warm","params","chosen","best","deploy","calibration","additional")}|dict(
           fixed_time=find(L.FIXED),chosen_time=find(r["chosen"]),checks=len(checks),
           last=checks[-1][0],last_time=checks[-1][1],over=max(0.,r["seconds"]-r["cap"]))


def gather(root,choice,target):
    # Shape [2 work points, 3 layouts, reader, seed, episode].
    out=np.full((len(WORK),len(DESIGNS),len(METHODS),len(R.SEEDS),R.N),np.nan)
    timings=[]
    closed=[]
    for j,m in enumerate(R.MODES):
        for arm in R.JOBS:
            r,data=load(root,arm,m,0)
            closed.append(dict(arm=arm,mode=m,seconds=r["seconds"],wall=r["elapsed"],
                over=max(0.,r["seconds"]-L.CAP),returns=len(data)))
            for name,z in data.items():
                if name not in R.CLOSED:raise ValueError(name)
                out[:,j+1,METHODS.index(name),:]=rms(target-z)
        for arm in L.NEURAL:
            mi=METHODS.index(arm)
            for h,seed in enumerate(R.SEEDS):
                r,data=load(root,arm,m,seed,WORK)
                timings.append(compare_row(r))
                for b,label in enumerate(WORK):out[b,j+1,mi,h]=rms(target-data[label])
    for i in (0,1):out[:,0,...,choice==i]=out[:,1+i,...,choice==i]
    ref=out[:,:,METHODS.index("Hold")]
    np.testing.assert_array_equal(ref,np.broadcast_to(rms(target),ref.shape))
    if not np.isfinite(out).all()or np.any(out<0.):raise ValueError("losses")
    return out,timings,closed


def compress(err,groups):
    if err.ndim!=5:raise ValueError("axes")
    return {key:err[...,idx].mean(-1)for key,idx in groups.items()}


def receipt_costs(err,groups,choice,advantage):
    for b,budget in enumerate(WORK):
        for key,ids in groups.items():
            ix=ids.ravel()
            preference=choice[ix].mean()
            ctl=METHODS.index("Hold")
            ref=err[b,0,ctl,0,ix].mean()
            for j,name in enumerate(METHODS):
                z=err[b,:,j][:,:,ix]
                gap=z[1]-z[2]
                best=np.minimum(z[1],z[2]).mean()
                fixed=min(z[1].mean(),z[2].mean())
                score=advantage[ix]
                v=gap.mean(0)
                corr=lambda a,c:np.dot(a,c)/max(np.linalg.norm(a)*np.linalg.norm(c),1.e-20)
                yield dict(budget=budget,panel=key,arm=name,short_fraction=preference,
                       short_better=(gap>0.).mean(),correlation=corr(score-score.mean(),v-v.mean()),
                       pilot=z[0].mean(),long=z[1].mean(),short=z[2].mean(),hold=ref,
                       vs_best_fixed_points=100.*(fixed-z[0].mean())/ref,
                       vs_hindsight_points=100.*(best-z[0].mean())/ref)


def publish(root,out,pin,costs):
    f=out/"cluster.npz"
    with f.open("xb")as h:
        np.savez_compressed(h,**costs,names=METHODS,design=DESIGNS,work=WORK,seeds=R.SEEDS,seal=pin)
    R.save(out/"design.json",dict(seal=pin,inventory=R.sha(root/"inventory.json"),
       nomination=R.sha(R.SOURCE/"NOMINATION.json"),sha=R.sha(f),primary=R.PRIMARY,
       mass=MASS.tolist(),budgets=WORK,designs=DESIGNS,readers=METHODS,seeds=R.SEEDS,
       sizes=dict(zip(PANEL,SHAPES)),axes=["budget","design","reader","seed","cluster"]))



def data_rows(costs):
    for key,a in costs.items():
        for b,budget in enumerate(WORK):
            for j,mode in enumerate(DESIGNS):
                z=a[b,j].mean(-1)
                mean=z.mean(1)
                hold=mean[METHODS.index("Hold")]
                trace=mean[METHODS.index("Trace")]
                for k,arm in enumerate(METHODS):
                    yield dict(budget=budget,design=mode,panel=key,arm=arm,
                            rank=1+int((mean<mean[k]).sum()),risk=mean[k],sd_seed=z[k].std(ddof=1),
                            hold_pct=gain(mean[k],hold),vs_Trace_pct=gain(mean[k],trace))


def select(v,i):
    # Values [...,design,reader], first entry of final axis is ResolvePath.
    if i==3:return v.reshape(*v.shape[:-2],-1)
    return v[...,i,:]


def names(i):
    if i!=3:return list(METHODS)
    return list(METHODS)+[f"{mode}::{arm}"for mode in R.MODES for arm in METHODS]


def stats(cell,i):
    titles=names(i)
    a=select(cell.mean(-1).transpose(2,0,1),i)
    risk=a.mean(0)
    k=1+int(np.argmin(risk[1:]))
    margins=gain(a[:,0],a[:,1:].min(1))
    return dict(estimate=float(gain(risk[0],risk[k])),rival=titles[k],
             own=float(risk[0]),risk=float(risk[k]),wins=int((margins>0.).sum()),
             rank=int((risk<risk[0]).sum()+1),margins=margins.tolist(),
             near=[titles[j]for j in np.argsort(risk,kind="stable")[:5]],
             restricted={v:float(gain(risk[0],risk[titles.index(v)]))for v in R.CONTROL})


def benefits(v):
    y=[]
    for i in range(len(CONTESTS)):
        col=select(v,i)
        y.append(gain(col[...,0],col[...,1:].min(-1)))
    return np.stack(y,-1)


def block_resample(cell,ws,wq,step=128):
    # Reuse the same reductions for all four contests. No reader chosen
    # on the observed study is treated as a fixed bootstrap competitor.
    a,b,m,s,n=cell.shape
    reduced=np.ascontiguousarray(cell.reshape(a*b*m,s,n))
    result=[]
    for j in range(0,len(wq),step):
        raw=resample(reduced,ws[j:j+step],wq[j:j+step])
        result.append(benefits(raw.reshape(-1,a,b,m)))
    return np.concatenate(result)


def intervals(costs,reps=REPS,step=128):
    # Draw all panels in the declared order. Fix the paired sequence of
    # groups for both seed regimes. The same seed draw is used everywhere.
    rng=np.random.default_rng(RNG)
    ws=weights(np.random.default_rng(RNG+37),reps,len(R.SEEDS))
    hold=weights(np.random.default_rng(RNG+37),reps,len(R.SEEDS),False)
    seq=[]
    for k in MAIN:
        cell=costs[k]
        w=weights(rng,reps,cell.shape[-1])
        raw=block_resample(cell,ws,w,step)
        # The fixed-seed bootstrap can integrate the seed axis before
        # applying the group weights. Check its algebra in unit tests.
        old=block_resample(cell.mean(-2,keepdims=True),hold.sum(1,keepdims=True),w,step)
        seq.append(np.stack([old,raw]))
    stack=np.stack(seq)
    macro=np.tensordot(MASS,stack,axes=(0,0))
    alldata=np.concatenate((stack,macro[None]),0)
    return np.quantile(alldata,[.025,.975],axis=2).transpose(1,2,3,4,0)


def inference(costs,reps=REPS,step=128):
    if tuple(costs)!=PANEL:raise ValueError("panel order")
    for k,shape in zip(PANEL,SHAPES):
        v=costs[k]
        if v.shape!=(2,3,len(METHODS),8,shape[0])or not np.isfinite(v).all()or np.any(v<0.):
            raise ValueError(("risks",k))
    ci=intervals(costs,reps,step)
    result={}
    for b,budget in enumerate(WORK):
        for i,cmp in enumerate(CONTESTS):
            d={k:stats(costs[k][b],i)for k in MAIN}
            d["macro"]=dict(estimate=float(MASS@np.asarray([d[k]["estimate"]for k in MAIN])))
            for j,k in enumerate(MAIN+("macro",)):
                t=d[k]
                t.update(fixed=ci[j,0,b,i].tolist(),joint=ci[j,1,b,i].tolist())
                t["stable"]=bool(t["estimate"]>0. and min(t["fixed"][0],t["joint"][0])>0.
                           and (k=="macro" or t["wins"]==len(R.SEEDS)))
            d["passes"]=all(t["stable"]for t in d.values())
            result[budget+"_"+cmp]=d
    return result


def summary(main):
    for b in WORK:
        for design in CONTESTS:
            for k in MAIN+("macro",):
                t=main[b+"_"+design][k]
                yield dict(budget=b,design=design,panel=k,readers=len(names(CONTESTS.index(design))),
                       rank=t.get("rank",""),wins=t.get("wins",""),pass_rule=int(t["stable"]),
                       rival=t.get("rival",""),risk=t.get("own",""),min_other=t.get("risk",""),
                       gain_pct=t["estimate"],fixed_low=t["fixed"][0],fixed_high=t["fixed"][1],
                       joint_low=t["joint"][0],joint_high=t["joint"][1],
                       **{a:t.get("restricted",{}).get(a,"")for a in R.CONTROL})


def replay(out,reps=REPS):
    meta=R.doc(out/"design.json")
    p=out/"cluster.npz"
    if R.sha(p)!=meta["sha"]:raise ValueError("risk digest")
    with np.load(p,allow_pickle=False)as f:
        if (tuple(f["names"])!=METHODS or tuple(f["design"])!=DESIGNS or tuple(f["work"])!=WORK
            or tuple(f["seeds"])!=R.SEEDS or str(f["seal"])!=meta["seal"]):raise ValueError("registration")
        costs={k:f[k]for k in PANEL}
    old=R.doc(out/"inference.json")
    new=inference(costs,reps,96)
    for mode,q in new.items():
        for k in MAIN+("macro",):
            for name in q[k]:
                a,b=old[mode][k][name],q[k][name]
                if isinstance(a,(float,list))and name!="near":
                    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-10)
                elif name=="restricted":
                    if set(a)!=set(b):raise ValueError("baseline labels")
                    np.testing.assert_allclose([a[v]for v in R.CONTROL],[b[v]for v in R.CONTROL],
                                               atol=1.e-9,rtol=1.e-10)
                elif a!=b:raise ValueError(("disagreement",mode,k,name))
        if q["passes"]!=old[mode]["passes"]:raise ValueError("unstable")
    print("replayed",reps,flush=True)


def score(root,pin,sim,pack,out):
    if out.exists() and list(out.iterdir()):raise FileExistsError("nonempty")
    X,Y,groups,choice,score=read(root,pin,sim,pack)
    out.mkdir(parents=True,exist_ok=True)
    target=np.ascontiguousarray(Y[:,B.CENTER])
    err,timed,classic=gather(root,choice,target)
    print("gathered",len(timed),len(classic),flush=True)
    costs=compress(err,groups)
    csvfile(out/"runtime.csv",timed)
    csvfile(out/"closed.csv",classic)
    csvfile(out/"acquire.csv",receipt_costs(err,groups,choice,score))
    del err
    publish(root,out,pin,costs)
    csvfile(out/"risk.csv",data_rows(costs))
    result=inference(costs)
    R.save(out/"inference.json",result)
    csvfile(out/"main.csv",summary(result))
    for label,d in result.items():
        print(label,*(round(d[k]["estimate"],4)for k in MAIN+("macro",)),d["passes"],flush=True)
    print("broad",all(result[b+"_"+c]["passes"]for b in WORK for c in ("pilot","expanded")),flush=True)


if __name__=="__main__":
    L.setup()
    if sys.argv[1]=="replay":replay(Path(sys.argv[2]))
    elif sys.argv[1]=="score":score(Path(sys.argv[2]),sys.argv[3],*map(Path,sys.argv[4:7]))
    else:raise ValueError("choose score or replay")
