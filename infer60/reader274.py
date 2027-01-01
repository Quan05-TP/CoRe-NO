"""H274. Exploratory re-evaluation of H272 on an already opened source.

Each instance prediction is available as an audit record. No results
here amend the H269 decision. A separate reserve is used downstream.
"""
import torch,numpy as np,sys,time
from pathlib import Path
from . import budget272 as b,path272 as n,predict268 as orig,score269 as s,report150 as rep
from .registry import ar,save,table,SLOTS
from .report69 import archive
m=orig.m
STAGE="reader274a"
CLOCKS=b.CLOCKS
NAMES=(*b.METHODS,*[k+"Free"for k in n.GATE])


def locked(home):
    f=home/b.STAGE/"sealed.json"
    for it in range(1500):
        if f.exists():break
        time.sleep(2.)
    doc=ar.get(f)
    assert doc["input"]==b.LOCK and tuple(doc["methods"])==b.METHODS and len(doc["files"])==160
    return doc,ar.stamp(f)


def file(root,k,i,clk):return root/f"{k}_{i}_{clk}.npz"


def networks(home,doc,i,clk):
    return {key:b.load(home/b.STAGE,i,clk,key,doc)for key in b.METHODS}


def predict(src,models):
    v={}
    gain=[]
    for key in b.METHODS:
        pred=n.infer(models[key],src,key)[0]
        v[key]=pred
        if key in n.GATE:
            free=n.infer(models[key],src,key,"free")[0]
            v[key+"Free"]=free
            act=pred.norm(dim=1)/free.norm(dim=1).clamp_min(1.e-12)
            gain.append(act)
    return torch.stack([v[k]for k in NAMES],1).double(),torch.stack(gain,1)


@torch.no_grad()
def run(root,home,i):
    m.d.b.timecheck()
    doc,fit=locked(home)
    stats=b.normread(home/b.STAGE,doc)
    docs,labels=s.validate(home)
    docs[orig.f.STAGE]=m.load(home/orig.f.STAGE,b.LOCK)
    tick=m.timed
    nets={clk:networks(home,doc,i,clk)for clk in CLOCKS}
    for k in m.d.PARTS[i:]+m.d.PARTS[:i]:
        data=orig.inputs(home,k,docs)
        src=n.convert(data,stats)
        C=orig.f.r.dct("cuda")
        y=s.truth(home,k)
        actual=(s.old.ctr(y).flatten(0,1)@C.T)
        base=actual.norm(dim=-1).unflatten(0,(-1,2)).sum(1)
        for clk in CLOCKS:
            fn=file(root,k,i,clk)
            tag=fn.with_suffix(".json")
            if tag.exists():
                assert ar.stamp(fn)==ar.get(tag)["sha"]and ar.get(tag)["fit"]==fit
                continue
            start=tick()
            out,gains=predict(src,nets[clk])
            seconds=tick()-start
            out=out*data["scale"][:,None,None]
            ref=s.latest(home,docs,k,i,clk)
            old=s.old.gpu(ref["coef"])[:,orig.NAMES.index(orig.PRIMARY)]
            diff=float(((out[:,0]-old).abs()/(1.+old.abs())).max())
            # Repeat uses the same seed, data, schedule and unmodified objective.
            # Time-limited fits will not be identical, and some kernel choices
            # can depend on device and on the number of concurrent CPU workers.
            err=(out-actual[:,None]).norm(dim=-1).unflatten(0,(-1,2)).sum(1)
            olderr=(old-actual).norm(dim=-1).unflatten(0,(-1,2)).sum(1)
            sha=save(fn,coef=out.cpu().numpy(),error=err.cpu().numpy(),base=base.cpu().numpy(),
                       actions=gains.cpu().numpy(),previous=olderr.cpu().numpy())
            ar.put(tag,dict(sha=sha,slot=i,clock=clk,panel=k,fit=fit,seconds=seconds,reproduction=diff))
        print("done",i,k,round(seconds,3),flush=True)
    print("end",i,flush=True)


def scores(root,k,clk,fit,files,audit):
    rows=[]
    rates=[]
    for i in SLOTS:
        fn=file(root,k,i,clk)
        tag=fn.with_suffix(".json")
        item=ar.get(tag)
        assert (item["fit"],item["panel"],item["clock"],item["slot"])==(fit,k,clk,i)
        v=ar.load(fn,item["sha"])
        files[fn.name]=dict(sha=item["sha"],metadata=ar.stamp(tag))
        audit.append({key:item[key]for key in ("panel","clock","slot","seconds","reproduction")})
        ids=[sl for _,sl in s.slices(k)]
        u=np.column_stack((v["error"],v["previous"]))
        a=s.validmean([u[sl].sum(0)/v["base"][sl].sum()for sl in ids[int(len(ids)>1):] if v["base"][sl].sum()>0.])
        rows.append(a)
        rates.append(np.stack([v["actions"].mean(0),(v["actions"]>.0001).mean(0)]))
    return np.stack(rows),np.stack(rates)


def seal(root,home):
    doc,fit=locked(home)
    files={}
    audit=[]
    summary=[]
    for clk in CLOCKS:
        agg={}
        for k in m.d.PARTS:
            agg[k]=scores(root,k,clk,fit,files,audit)
        for name in s.POOLS:
            cells=[v for k,v in agg.items()if (name=="Equal8"and k not in m.d.data.SOURCE)or k==name or k[:-1]==name]
            a,w=[np.mean(z,axis=0)for z in zip(*cells)]
            for j,model in enumerate((*NAMES,"Modes")):
                dx=a[:,-1]-a[:,j]
                gate=model in n.GATE
                summary.append(dict(panel=name,clock=clk,model=model,error=a[:,j].mean(),std=a[:,j].std(ddof=1),
                   delta=dx.mean(),wins=int((dx>0).sum()),gain=w[:,0,n.GATE.index(model)].mean()if gate else "",
                   positive=w[:,1,n.GATE.index(model)].mean()if gate else ""))
            if name in ("Equal8","Forced"):
                print(clk,name,*[f"{q:.5f}"for q in a.mean(0)],flush=True)
    table(root/"overview.csv",summary)
    table(root/"timing.csv",audit)
    ar.put(root/"sealed.json",dict(files=files,training=fit,prior=s.KEY,methods=NAMES,panels=m.d.PARTS,
            timing=ar.stamp(root/"timing.csv"),summary=ar.stamp(root/"overview.csv")))
    print("locked",ar.stamp(root/"sealed.json"),"repeat",max(v["reproduction"]for v in audit if v["clock"]=="fixed"))
    archive(home,root,["overview.csv","timing.csv","sealed.json"],"pack274_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
