"""Paired, group-balanced comparison on trajectory-level errors."""
from pathlib import Path
import time,sys,torch,numpy as np,csv
from . import score150 as s
from .registry import ar,table,SLOTS
from .report69 import archive

f=s.f
PANELS=s.PANELS
GROUPS=("Wake","Layer","Vorticity")
CONTROL=f.CONTROL
EXTRA=(f.MAIN,f.RAW)+CONTROL+f.MATCH+f.MATCHRAW+f.CHECKS+f.INTERVENTIONS
MECHANISM=(f.BASE,f.RAW)+f.MECHANISM
assert len(MECHANISM)==len(set(MECHANISM))==8
DRAWS=10000
SEED=14915073
STAGE="report150a"
JOBS=tuple((g,clk,k)for g in s.GAPS for clk in s.CLOCKS for k in s.STATS)


def read(path):
    with path.open()as u:return list(csv.DictReader(u))


def aggregate(x):
    assert x.shape[1]==4
    return np.stack([x[:,0],x[:,1],.5*(x[:,2]+x[:,3])],1)


def tags(g,clk,k):return dict(gap=g,clock=clk,metric=k)


def array(root,key,p,g,clock,metric):
    file=root/f"slot{s.ROWS.index((p,g))}"
    row=ar.get(file.with_suffix(".json"))
    assert (row["panel"],row["gap"],row["forecast"])==(p,g,key)
    x=ar.load(file.with_suffix(".npz"),row["sha"])
    i=s.STATS.index(metric)
    z=x["cube"][s.CLOCKS.index(clock),:,i]
    den=x["base"][i]
    assert z.ndim==3 and z.shape[:2]==(8,len(den))
    assert np.isfinite(z).all()and den.sum()>0.
    return z,den


def boot(values,d,repeat=DRAWS,device="cuda",seed=SEED):
    rng=np.random.default_rng(seed)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    def weights(n):
        return rng.multinomial(n,np.full(n,1./n),size=repeat)
    reps=tensor(weights(8))/8.
    out=[]
    roster=[]
    bad=[]
    for p,(z,y)in zip(PANELS,values):
        num=z.sum(1)/y.sum()
        roster.append(num)
        obs=num.mean(0,keepdims=True)
        Z=tensor(z.transpose(1,0,2).reshape(len(y),-1))
        denom=tensor(y)
        assert Z.size(1)==8*d
        selected=weights(len(y))
        parts=[obs]
        for a in range(0,repeat,500):
            W=tensor(selected[a:a+500])
            m=W@denom
            values0=W@Z
            r=reps[a:a+len(m)]
            v=torch.bmm(r[:,None],values0.view(len(m),8,d)).squeeze(1)
            u=v/torch.where(m>0,m,float("nan"))[:,None]
            parts.append(u.cpu().numpy())
        bad.append([p,int((selected@y<=0.).sum())])
        out.append(np.concatenate(parts))
    return np.stack(out,1),np.stack(roster,1),bad


def stats(names,scores,slots,tokens):
    n=len(names)
    ix=names.index(f.MAIN)
    group=aggregate(scores)
    macro=group.mean(1)
    by_run=aggregate(slots)
    primary=macro[:,ix]
    labels=GROUPS+("Macro","Vort","Ood")
    raw=np.concatenate([group,macro[:,None],scores[:,2:]],1)
    replica=np.concatenate([by_run,by_run.mean(1,keepdims=True),slots[:,2:]],1)
    output=[]
    intervals=[]
    for j,label in enumerate(labels):
        avg=raw[0,j]
        np.testing.assert_allclose(avg,replica[:,j].mean(0),atol=2.e-12,rtol=2.e-12)
        for z in np.argsort(avg,kind="stable"):
            seed=replica[:,j,z]
            output.append(dict(**tokens,population=label,method=names[z],
                 error=avg[z],rank=1+int((avg<avg[z]).sum()),
                 seed_sd=seed.std(ddof=1),best=seed.min(),worst=seed.max()))
    def row(target,level,measure,gain,a=1,against="",count=None):
        delta=gain[1:]
        finite=np.isfinite(delta)
        fraction=.025/a
        if finite.any():lo,hi=np.quantile(delta[finite],[fraction,1.-fraction])
        else:lo,hi=np.nan,np.nan
        intervals.append(dict(**tokens,method=target,population=level,comparison=measure,chosen=against,
               margin=gain[0],lower=lo,upper=hi,family=a,valid=int(finite.sum()),
               replicate_wins=""if count is None else int(count)))
    def universal(tag,keys,target,levels=True):
        cand=[names.index(k)for k in keys]
        t=names.index(target)
        assert len(cand)>0 and t not in cand
        local=raw[:,:,cand]
        benefit=local.min(2)-raw[:,:,t]
        wins=(replica[:,:,cand].min(2)>replica[:,:,t]).sum(0)
        if levels:
            for j,label in enumerate(labels):
                j0=local[0,j].argmin()
                row(target,label,tag,benefit[:,j],3 if j<3 else 1,names[cand[j0]],wins[j])
        compare=benefit[:,:3].mean(1)
        run_diff=replica[:,:3,cand].min(2).mean(1)-replica[:,:3,t].mean(1)
        row(target,"BestPerGroup",tag,compare,1,"adaptive minimum",(run_diff>0.).sum())
        per_panel=scores[:,:,cand].min(2)-scores[:,:,t]
        row(target,"BestPerPanel",tag,aggregate(per_panel).mean(1),1,"adaptive minimum")
    universal("all",[k for k in names if k!=f.MAIN],f.MAIN)
    universal("matched",f.MATCH,f.MAIN)
    universal("rawmatched",f.MATCHRAW,f.RAW)
    universal("both",f.MATCH+f.MATCHRAW,f.MAIN)
    for k in dict.fromkeys(EXTRA):
        if k==f.MAIN:continue
        j=names.index(k)
        for a,label in enumerate(labels):
            value=raw[:,a,j]-raw[:,a,ix]
            count=(replica[:,a,j]>replica[:,a,ix]).sum()
            row(f.MAIN,label,"direct",value,8 if label=="Macro"and k in MECHANISM else 1,k,count)
    # Matched within-reader gain of the identical deployment rule.
    for name in f.read.READERS:
        c="Current_"+name
        m="Trans_"+name
        j,k=names.index(c),names.index(m)
        row(m,"Macro","adaptation",macro[:,j]-macro[:,k],1,c)
    return output,intervals


def run(home,root,key,i):
    begin=f.b.timecheck()
    names=s.load(home,key)["names"]
    g,clk,k=JOBS[i]
    values=[array(home/s.STAGE,key,p,g,clk,k)for p in PANELS]
    z,slots,bad=boot(values,len(names))
    rank,bounds=stats(names,z,slots,tags(g,clk,k))
    table(root/f"rank{i}.csv",rank)
    table(root/f"interval{i}.csv",bounds)
    ar.put(root/f"job{i}.json",dict(forecast=key,request=JOBS[i],missing=bad,
                           rank=ar.stamp(root/f"rank{i}.csv"),bounds=ar.stamp(root/f"interval{i}.csv")))
    top=[(r["method"],round(r["error"],7))for r in rank if r["population"]=="Macro"and
          (r["rank"]<=3 or r["method"]in (f.MAIN,f.H,f.RAW,f.BASE))]
    print("done",i,g,clk,k,top,round(f.b.clock("cuda")-begin,2),bad,flush=True)


def summary(home,root,key):
    names=s.load(home,key)["names"]
    missing=[]
    rank=[]
    bounds=[]
    for i,args in enumerate(JOBS):
        d=ar.get(root/f"job{i}.json")
        assert args==tuple(d["request"])and d["forecast"]==key
        assert d["rank"]==ar.stamp(root/f"rank{i}.csv")and d["bounds"]==ar.stamp(root/f"interval{i}.csv")
        rank+=read(root/f"rank{i}.csv")
        bounds+=read(root/f"interval{i}.csv")
        missing+=d["missing"]
    assert len(rank)==len(names)*6*8
    table(root/"ranking.csv",rank)
    table(root/"intervals.csv",bounds)
    data=home/s.STAGE
    sizes={}
    for out in ("scores","diag","check","count"):
        vals=[]
        for i,(p,g)in enumerate(s.ROWS):
            file=data/f"slot{i}{out}.csv"
            note=ar.get(data/f"slot{i}.json")
            assert note["forecast"]==key and ar.stamp(file)==note["records"][out]
            items=read(file)
            assert all((v["panel"],int(v["gap"]))==(p,g)for v in items)
            vals+=items
        table(root/(out+".csv"),vals)
        sizes[out]=len(vals)
        if out=="scores":
            # Recreate point errors from the independent CSV summaries.
            book={}
            for v in vals:
                j=(v["gap"],v["clock"],v["metric"],v["method"],v["panel"])
                book.setdefault(j,[]).append(float(v["error"]))
            assert len(book)==len(names)*8*4 and all(len(v)==8 for v in book.values())
            for r in rank:
                setting=(r["gap"],r["clock"],r["metric"],r["method"])
                a=[np.mean(book[(*setting,p)])for p in PANELS]
                ref=dict(zip(PANELS,a))
                ref["Vorticity"]=.5*(a[2]+a[3])
                ref["Macro"]=(a[0]+a[1]+ref["Vorticity"])/3.
                assert abs(float(r["error"])-ref[r["population"]])<1.e-9
        if out=="check":worst=max(float(v["units"])for v in vals)
    assert sizes==dict(scores=128*len(names)*2,diag=128,check=128,count=8)
    def main(rows,clk="time"):
        return [v for v in rows if (v["gap"],v["clock"],v["metric"])==("14",clk,"shape")]
    def find(kind,clk="time"):
        return {v["population"]:v for v in main(bounds,clk)if v["comparison"]==kind}
    match=find("matched")
    results=find("all")
    fixed=find("all","fixed")
    valid=not any(v for k,v in missing)and all(int(v["valid"])==DRAWS for v in bounds)
    wins=[k for k in GROUPS if float(results[k]["lower"])>0. and int(results[k]["valid"])==DRAWS]
    both=all(float(results[k]["lower"])>0. for k in ("Macro","BestPerGroup"))
    confirm=all(float(fixed[k]["margin"])>0. for k in GROUPS)
    mechanism=[v for v in main(bounds)if v["population"]=="Macro"and v["comparison"]=="direct"and v["chosen"]in MECHANISM]
    assert len(mechanism)==len(MECHANISM)
    proof=dict(forecast=key,primary=f.MAIN,draws=DRAWS,seed=SEED,valid=valid,
               invalid_counts=missing,names=len(names),totals=sizes,orthogonal=worst,
               eligible=wins,confirm=confirm,macro=both,
               superiority=bool(valid and both and confirm and len(wins)==3),
               mechanism=bool(valid and all(float(r["lower"])>0. for r in mechanism)))
    ar.put(root/"proof.json",proof)
    keyrows=[]
    for clk in s.CLOCKS:
        comp=find("all",clk)
        for k in GROUPS+("Macro","Vort","Ood"):
            group=[v for v in main(rank,clk)if v["population"]==k]
            row={r["method"]:r for r in group}
            chosen=comp[k]["chosen"]
            cols={n:row[n]["error"]for n in (f.MAIN,f.RAW,f.BASE,f.H,"Lens_Anchor2","Legacy_Trace","Legacy_AKR")}
            a=comp[k]
            keyrows.append(dict(population=k,clock=clk,**cols,leader=chosen,best=row[chosen]["error"],
                         rank=row[f.MAIN]["rank"],margin=a["margin"],lower=a["lower"],upper=a["upper"]))
            if clk=="time":print(k,round(float(cols[f.MAIN]),6),row[f.MAIN]["rank"],chosen,
                round(float(row[chosen]["error"]),6),round(float(a["lower"]),6),round(float(a["upper"]),6))
    table(root/"primary.csv",keyrows)
    files=["ranking.csv","intervals.csv","scores.csv","diag.csv","check.csv","count.csv","proof.json","primary.csv"]
    print("verified",valid,wins,proof["superiority"],proof["mechanism"],worst)
    archive(home,root,files,"pack150_")


if __name__=="__main__":
    folder,path,index,key=sys.argv[1:]
    assert folder==STAGE
    if index=="summary":summary(Path(path),Path(folder),key)
    else:run(Path(path),Path(folder),key,int(index))
