"""H269. Open the H240 responses after commitment 320166165712673bd294d251d682ea350b42cd60.

Each row stores a numerator and mass before aggregation. Training seeds are
replicates of the method. Never choose the best seed or a per-record oracle.
"""
import torch,numpy as np,sys,math
from pathlib import Path
from . import predict268 as p,score235 as old,fetch239 as fetch
from .registry import ar,table,save,SLOTS
from .report69 import archive
from . import report150 as rep
m=p.m
d=m.d
c=m.legacy
CLOCKS=p.CLOCKS
PRIMARY=p.PRIMARY
METRICS=("shape","full","native")
STAGE="score269a"
KEY="4624998cfc77788734c0b3a98289a86d51b618dd1a6aa7f9262799f63132aa67"
PROOFS={p.STAGE:KEY,m.STAGE:p.LOCK[m.STAGE],p.sym.STAGE:p.LOCK[p.sym.STAGE],c.STAGE:m.LOCK[c.STAGE]}
SYSTEMS=d.data.TOP+d.data.SOURCE
POOLS=(*SYSTEMS,"Equal8")
GROUPS=("eligible","matched","direct","earlier","physics","old","expanded")


def file(root,k,clk):return root/f"{k}_{clk}.npz"


def validate(home):
    docs={k:m.load(home/k,h)for k,h in PROOFS.items()}
    assert docs[p.STAGE]["locks"]==p.LOCK and docs[m.STAGE]["locks"]==m.LOCK
    assert docs[c.STAGE]["history"]==d.KEY and docs[c.STAGE]["source"]==c.MAX
    assert docs[p.STAGE]["primary"]==PRIMARY
    cols=dict(legacy=docs[c.STAGE]["names"],policy=docs[m.STAGE]["rules"],
          raw=docs[m.STAGE]["names"],symbol=list(p.sym.NAMES[0]),new=docs[p.STAGE]["names"])
    assert cols["new"]==list(p.NAMES)and list(map(len,cols.values()))==[341,75,455,26,28]
    names=[(kind+"_"if kind!="new"else "")+name for kind in cols for name in cols[kind]]
    assert len(names)==len(set(names))==925
    return docs,names


def indices(names):
    legacy=list(range(341))
    older=list(range(341,416))
    physics=[j for j,v in enumerate(names)if v.startswith(("raw_","symbol_"))and not v.startswith("raw_sensitivity_")]
    matched=[names.index(v)for v in p.b.METHODS if v!=PRIMARY]
    direct=[names.index(v)for v in p.r.METHODS]
    expanded=[j for j,v in enumerate(names)if v!=PRIMARY]
    eligible=legacy+older+physics+matched+direct
    assert len(eligible)==len(set(eligible))==816 and len(physics)==387
    return dict(eligible=eligible,matched=matched,direct=direct,earlier=legacy,physics=physics,old=older,
                expanded=expanded)


def truth(home,k):
    root=home/d.INPUT
    assert ar.stamp(root/"inventory.json")==d.KEY
    doc=ar.get(root/"inventory.json")[k]
    tag=root/"metadata"/f"{k}.json"
    assert ar.stamp(tag)==doc["record"]
    info=ar.get(tag)
    values=ar.load(root/"answer"/f"{k}.npz",info["answer"])["z"]
    assert values.shape==(d.data.counts(k),2,16)and values.dtype==np.float64 and np.isfinite(values).all()
    assert [row["row"] for row in info["runs"]]==(list(range(50))*5 if k not in d.data.SOURCE else list(range(len(values))))
    if k not in d.data.SOURCE:assert [row["file"]for row in info["runs"]]==np.arange(5).repeat(50).tolist()
    return old.gpu(values)


def earlier(home,docs,k,i,clk):
    name=c.out(home/c.STAGE,k,14,clk,i)
    x,tag=m.check(name,docs[c.STAGE]["predictions"][name.name])
    assert tag["identity"]==c.identity(i,k,14,clk,c.MAX)and tag["names"]==docs[c.STAGE]["names"]
    return old.gpu(x["pred"]),old.gpu(x["level"])


def latest(home,docs,k,i,clk):
    name=p.file(home/p.STAGE,k,i,clk)
    x,tag=m.check(name,docs[p.STAGE]["files"][name.name])
    assert (tag["slot"],tag["panel"],tag["clock"],tag["locks"])==(i,k,clk,p.LOCK)
    return x


def common(home,docs,k):
    f=m.file(home/m.STAGE,k)
    q,tag=m.check(f,docs[m.STAGE]["files"][f.name])
    assert tag["metrics"]["panel"]==k and tag["locks"]==m.LOCK
    assert tag["names"]==docs[m.STAGE]["names"]and tag["rules"]==docs[m.STAGE]["rules"]
    symbol=m.collect(home,k,docs[p.sym.STAGE],p.sym)["symbol"]
    assert symbol["valid"].all()
    raw=torch.cat((old.gpu(q["raw"]),symbol["pred"].double()),2)
    return raw,q["policy"]


def slices(k):
    yield "pooled",slice(None)
    if k not in d.data.SOURCE:
        for j,name in enumerate(fetch.IC):yield name,slice(j*50,j*50+50)


def cell(u,v):
    return u.sum(1)/v.sum()if v.sum()>0.else np.full_like(u[:,0],np.nan)


def validmean(xs,axis=0):
    # No contribution from an undefined group. Never drop its records
    # from the pooled sensitivity analysis.
    x=np.stack(xs)
    ok=np.isfinite(x)
    n=ok.sum(axis=axis)
    r=np.where(ok,x,0.).sum(axis=axis)
    return np.divide(r,n,out=np.full_like(r,np.nan),where=n>0)


def fold(cube,base,k,metric):
    v=base[metric]
    u=cube[:,metric]
    strata={name:cell(u[:,sl],v[sl])for name,sl in slices(k)}
    return validmean(list(strata.values())[1:]if len(strata)>1 else list(strata.values())),strata


def read(root,k,clk,doc=None):
    path=file(root,k,clk)
    if doc is None:
        a=ar.get(path.with_suffix(".json"))
        x=ar.load(path,a["sha"])
    else:x,a=m.check(path,doc["files"][path.name])
    assert (a["key"],a["clock"],a["panel"])==(KEY,clk,k)
    return x["cube"],x["base"],a


def compare(values,names,groups,idx):
    assert values.shape==(8,len(names))
    if not np.isfinite(values).all():
        assert np.isnan(values).all()
        return {k:"" for k in ["error","sd","rank",*[x for g in GROUPS for x in (g,g+"_error")]]}
    v=values.mean(0)
    result=dict(error=v[idx],sd=values[:,idx].std(ddof=1),rank=1+int((v[groups["eligible"]]<v[idx]).sum()))
    for g,ids in groups.items():
        j=ids[int(v[ids].argmin())]
        result[g]=names[j]
        result[g+"_error"]=v[j]
    return result


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    docs,names=validate(home)
    groups=indices(names)
    idx=names.index(PRIMARY)
    D=p.f.r.dct("cuda")
    for k in d.PARTS[i::8]:
        y=truth(home,k)
        base,compute=old.scorers(y)
        raw,policy=common(home,docs,k)
        n=len(y)
        level0=None
        for ci,clk in enumerate(CLOCKS):
            path=file(root,k,clk)
            tag=path.with_suffix(".json")
            if tag.exists():
                assert ar.stamp(path)==ar.get(tag)["sha"]
                continue
            series=[]
            delta=0.
            for j in SLOTS:
                first,level=earlier(home,docs,k,j,clk)
                if level0 is None:level0=level
                assert torch.equal(level,level0)
                x=latest(home,docs,k,j,clk)
                add=(old.gpu(x["coef"])@D).unflatten(0,(-1,2))
                pred=torch.cat((first,old.gpu(policy[ci,j]),raw,add),2)
                assert pred.shape==(n,2,len(names),16)
                value,e=compute(pred,level)
                delta=max(e,delta)
                series.append(value)
            cube=np.stack(series)
            sha=save(path,cube=cube,base=base)
            ar.put(tag,dict(sha=sha,clock=clk,panel=k,key=KEY,delta=delta,
                     flat=int((old.norm(old.ctr(y))==0.).sum()),zero=int((base[0]==0.).sum())))
            main,_=fold(cube,base,k,0)
            s=compare(main,names,groups,idx)
            print(k,clk,s["error"],s["rank"],s["eligible"],s["eligible_error"],
                      s["matched"],s["matched_error"],flush=True)
    print("end",i,flush=True)


def seal(root,home):
    docs,names=validate(home)
    idx=names.index(PRIMARY)
    groups=indices(names)
    blocks=[]
    files={}
    rows=[]
    scores=[]
    checks=[]
    for clk in CLOCKS:
        vec={}
        for k in d.PARTS:
            cube,base,info=read(root,k,clk)
            file0=file(root,k,clk)
            files[file0.name]=dict(sha=info["sha"],metadata=ar.stamp(file0.with_suffix(".json")))
            checks.append(dict(panel=k,clock=clk,relative=info["delta"],flat=info["flat"],empty=info["zero"]))
            for t,metric in enumerate(METRICS):
                main,separate=fold(cube,base,k,t)
                vec[k,metric]=main
                for label,sl in slices(k):
                    u=separate[label]
                    a=compare(u,names,groups,idx)
                    blocks.append(dict(panel=k,clock=clk,metric=metric,group=label,
                                 n=len(base[t,sl]),mass=base[t,sl].sum(),
                                 absolute=cube[:,t,sl,idx].mean()*.5,**a))
                blocks.append(dict(panel=k,clock=clk,metric=metric,group="equal",
                      n=len(base[t]),mass=base[t].sum(),absolute=cube[:,t,:,idx].mean()*.5,
                      **compare(main,names,groups,idx)))
        for t,metric in enumerate(METRICS):
            systems={}
            for name in SYSTEMS:
                parts=[vec[k,metric]for k in d.PARTS if k==name or k[:-1]==name]
                systems[name]=validmean(parts)
            systems["Equal8"]=validmean([systems[k]for k in d.data.TOP])
            for name,a in systems.items():
                values=a.mean(0)
                summary=compare(a,names,groups,idx)
                rows.append(dict(system=name,clock=clk,metric=metric,**summary))
                if t==0:
                    print(clk,name,*[round(float(summary[key]),6)if summary[key]!=""else "-"
                        for key in ("error","matched_error","earlier_error","eligible_error")],
                        summary["rank"],summary["eligible"],flush=True)
                for j,col in enumerate(names):
                    scores.append(dict(system=name,clock=clk,metric=metric,method=col,
                              error=values[j],sd=a[:,j].std(ddof=1),low=a[:,j].min(),high=a[:,j].max(),
                              rank=1+int((values<values[j]).sum())))
    table(root/"scores.csv",scores)
    table(root/"systems.csv",rows)
    table(root/"groups.csv",blocks)
    table(root/"audit.csv",checks)
    emit=["systems.csv","scores.csv","groups.csv","audit.csv"]
    ar.put(root/"sealed.json",dict(locks=PROOFS,names=names,files=files,primary=PRIMARY,
                   reports={name:ar.stamp(root/name)for name in emit}))
    print("locked",ar.stamp(root/"sealed.json"),len(files))
    archive(home,root,["sealed.json",*emit],"pack269_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
