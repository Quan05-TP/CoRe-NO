"""H235. Open the locked responses and compare every frozen column.

PC: prediction commitment 934009693729d7bf6b36f6eae3101a9986bd9c5a.
The H234 diagnostic cannot affect any model or point comparison.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import predict233 as a,bank232 as z,base194 as sim,score150 as check
from . import select233 as rule,report150 as rep,control189 as c0,control191 as c1,control213 as c2
from .registry import ar,table,save,SLOTS
from .report69 import archive
STAGE="score235a"
LOCK="fb05004f67a1b5cf38706b81b984bb96df86dd4bd533ec64e0ee238c2ebfe756"
CONTROL=("98e7c7f6a19debd26e694650ad84f63b008c5c72a723ee6c87bd7f611ec9d71c","d6edcfe513fc05599ea1c7f71ff0c03d0d3b04c253b89f5493d27a9f996fddaa","69d21650c42347d1f0888b71a0cc13d778126cb4e06971fc2456262f9721f484")
H=a.PANELS
CLK=a.CLOCKS
PRIMARY=rule.PRIMARY
SETS=tuple(tuple(k for k in H if k.startswith(str(j)+"_"))for j in range(5))
assert tuple(map(len,SETS))==(4,4,4,3,8)
MATCH=("DirectTwin","RankTwin","SoftTwin","EvidenceTwin","UpperTwin","PriorTwin","SmoothTwin","ActiveTwin","DirectPair","TailTwin","PureTwin","FreeMix")
MECH=("NoMotion","NoRetreat","Neutral","Lean","Intersection","Direct","Rank","Screened","DirectAdapt","Ranked","Physics","Agreement","NoDynamics","Null")
METRICS=("shape","full","native")
H185="frozen_Coupled185"


def packet(home,k):
    if k in z.p.SYN:
        _,_,thunk=sim.get(home,z.p.SYN.index(k),z.p.SIM,z.p.SIMKEY)
        y,law,clock=thunk()
        return y.double(),None,clock
    base=z.p.native if k in z.p.native.PARTS else z.p.shifted
    parent=home/base.INPUT
    assert ar.stamp(parent/"inventory.json")==base.KEY
    record=ar.get(parent/"inventory.json")[k]
    f=parent/"metadata"/(k+".json")
    assert ar.stamp(f)==record["record"]
    meta=ar.get(f)
    value=ar.load(parent/"answer"/(k+".npz"),meta["answer"])
    assert set(value)=={"z"}and value["z"].shape==(record["n"],2,16)
    runs=meta["runs"]
    assert len(runs)==record["n"] and len(set(r["id"]for r in runs))==len(runs)
    if k in z.p.shifted.PARTS:assert [r["file"]for r in runs]==[0]*67+[1]*67+[2]*66
    a0=torch.as_tensor(value["z"],device="cuda",dtype=torch.double)
    return a0,runs,a0.new_tensor([13.,14.]).expand(len(runs),2)


def old(home,k):
    index=2 if k in z.p.SYN else 1 if k in z.p.native.PARTS else 0
    c=(c0,c1,c2)[index]
    d=z.load(home/c.STAGE,CONTROL[index])
    assert d["history"]==c.data.KEY and d["source"]==c.MAX and len(d["names"])==341
    def read(i,clk):
        f=c.out(home/c.STAGE,k,14,clk,i)
        x,tag=z.checked(f,d["predictions"][f.name])
        assert tag["identity"]==c.identity(i,k,14,clk,c.MAX)and tag["names"]==d["names"]
        return gpu(x["pred"]),gpu(x["level"])
    return d["names"],read


def gpu(x):return torch.as_tensor(x,device="cuda",dtype=torch.double)
def norm(x):return torch.linalg.vector_norm(x,dim=-1)*.25
def ctr(x):return x-x.mean(-1,True)
def expand(x,y):return x.repeat_interleave(2,1)if y.ndim==4 else x
def responses(y):return y.flatten(1,2)if y.ndim==4 else y
def file(root,k,clk):return root/(k+"_"+clk+".npz")


def scorers(y):
    true=responses(y)
    centered=ctr(true)
    t=torch.zeros((16,16),device=true.device,dtype=torch.double)
    for j in range(1,16):
        t[:j,j-1]=1./np.sqrt(j*(j+1))
        t[j,j-1]=-j/np.sqrt(j*(j+1))
    t[:,15]=.25
    torch.testing.assert_close(t.T@t,torch.eye(16,device=t.device,dtype=t.dtype),atol=1.e-14,rtol=1.e-14)
    rotated=true@t
    b=torch.stack([norm(e).sum(1)for e in (centered,true,true)])
    independent=torch.stack([norm(e).sum(1)for e in (rotated[...,:15],rotated,rotated)])
    assert b.sum(1).min()>0.
    ed=float((b-independent).abs().max()/norm(true).max())
    assert ed<2.e-11
    def compute(x,level):
        raw=expand(x,y)
        l=expand(level,y)
        v=ctr(raw)
        dif=(v-centered[:,:,None])
        shared=v+l[:,:,None,None]-true[:,:,None]
        own=raw-true[:,:,None]
        ratios=torch.stack([norm(e).sum(1)for e in (dif,shared,own)])
        diff=raw@t-rotated[:,:,None]
        shape=diff[...,:15].square().sum(-1)
        whole=shape+(4.*l[:,:,None]-rotated[:,:,None,15]).square()
        reference=torch.stack([w.sqrt().sum(1)*.25 for w in (shape,whole,diff.square().sum(-1))])
        assert ratios.isfinite().all()and reference.isfinite().all()
        scale=max(float(norm(raw).max()),float(norm(true).max()),float(l.abs().max()),1.e-30)*true.size(1)
        delta=float((ratios-reference).abs().max())/scale
        # Cross-check the first two records with the earlier CPU scorer.
        pred=raw[:2].cpu().numpy()
        u,x0,g=check.compute(pred,true[:2].cpu().numpy(),l[:2].cpu().numpy())
        assert np.max(abs(ratios[:2,:2].cpu().numpy()-u))<=2.e-11*scale
        assert max(ed,delta,g)<2.e-11
        return ratios.cpu().numpy(),max(ed,delta,g)
    return b.cpu().numpy(),compute


def groups(names):
    return dict(all=[i for i,k in enumerate(names)if k!=PRIMARY and not k.startswith("batch")],
        expanded=[i for i,k in enumerate(names)if k!=PRIMARY],classic=list(range(341)),
        matched=[names.index(k)for k in MATCH],
        direct=[names.index(k)for k in ("Direct","Rank","DirectTwin","RankTwin","DirectAdapt","Ranked")],
        engines=[i for i,k in enumerate(names)if i>=341 and "_"in k and not k.startswith("batch")])


def split(runs,n):
    yield "all",np.ones(n,dtype=bool)
    if runs is None:return
    for key in ("split","regime"):
        for v in dict.fromkeys(r[key]for r in runs):
            yield key+"_"+str(v),np.array([r[key]==v for r in runs])


def evaluate(root,home,k,doc,bank):
    models,load=old(home,k)
    _,_,raw,meta=z.read(home,k,bank)
    added=tuple(doc["names"])+tuple(meta["names"])
    names=tuple("Legacy341_"+m if m in added else m for m in models)+added
    assert len(names)==len(set(names))
    assert len(names)==(713 if k in z.p.native.PARTS else 799)
    primary=names.index(PRIMARY)
    if k not in z.p.native.PARTS:assert H185 in names
    branches=gpu(raw["raw"])
    valid=raw["valid"].all(1)
    truth,runs,age=packet(home,k)
    if k=="4_Hidden":
        assert truth.shape==(256,2,2,16)
        half=norm(ctr(truth[:,:,0]-truth[:,:,1]))/2.
        assert float((half-.025).abs().max())<1.e-10
    base,compute=scorers(truth)
    ids=groups(names)
    for clk in CLK:
        f=file(root,k,clk)
        if f.with_suffix(".json").exists():
            assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
            continue
        series=[]
        tests=[]
        ref=None
        for i in SLOTS:
            legacy,level=load(i,clk)
            if ref is None:ref=level
            assert torch.equal(ref,level)
            x=a.read(home/a.STAGE,doc,i,clk,k)
            pred=torch.cat((legacy,gpu(x["pred"]),branches),2)
            assert pred.shape==(len(truth),2,len(names),16)
            v,e=compute(pred,level)
            if k=="4_Hidden":assert (v[0]/4.>=.025-1.e-11).all()
            series.append(v)
            tests.append(dict(panel=k,clock=clk,slot=i,error=e,fail=int((~valid).sum()),records=len(truth),
                  candidates=len(names),raw_inc=float(base[1].mean()/truth.shape[1]/(2 if truth.ndim==4 else 1)),
                  raw_shape=float(base[0].mean()/truth.shape[1]/(2 if truth.ndim==4 else 1))))
        cube=np.stack(series)
        # The separately recomputed raw level metric for centered legacy
        # predictions is a zero-level diagnostic only.
        rows=[]
        sums=[]
        for label,mask in split(runs,len(valid)):
            for j,metric in enumerate(METRICS):
                if mask.sum()==0 or base[j,mask].sum()==0.:continue
                points=cube[:,j,mask].sum(1)/base[j,mask].sum()
                vals=points.mean(0)
                drop=cube[:,j,:,primary].mean(0)
                strict=np.where(valid,drop,base[j])
                other=lambda g:ids[g][np.argmin(vals[ids[g]])]
                record=dict(panel=k,clock=clk,subset=label,n=int(mask.sum()),metric=metric,
                     error=vals[primary],strict=strict[mask].sum()/base[j,mask].sum(),
                     rank=1+int((vals[ids["all"]]<vals[primary]).sum()),
                     h185=vals[names.index(H185)]if H185 in names else "",avg_mass=base[j,mask].mean())
                for key in ids:
                    h=other(key)
                    record[key]=names[h]
                    record[key+"_error"]=vals[h]
                sums.append(record)
                if label!="all":continue
                for idx,name in enumerate(names):
                    rows.append(dict(panel=k,clock=clk,metric=metric,method=name,
                        error=vals[idx],seed_sd=points[:,idx].std(ddof=1),seed_min=points[:,idx].min(),
                        seed_max=points[:,idx].max(),rank=1+int((vals<vals[idx]).sum())))
                if metric=="shape":print(k,clk,"%.6g"%vals[primary],record["rank"],record["classic"],
                                  "%.6g"%record["classic_error"],record["matched"],"%.6g"%record["matched_error"],
                                  record["all"],"%.6g"%record["all_error"],flush=True)
        for suffix,items in (("_audit",tests),("_scores",rows),("_groups",sums)):
            table(f.with_name(f.stem+suffix+".csv"),items)
        sha=save(f,cube=cube,base=base)
        ar.put(f.with_suffix(".json"),dict(sha=sha,panel=k,names=names,clock=clk,lock=LOCK))


@torch.no_grad()
def run(root,home,i):
    z.p.b.timecheck()
    doc=z.load(home/a.STAGE,LOCK)
    assert doc["primary"]==PRIMARY and doc["bank"]==a.BANK
    bank=z.load(home/z.STAGE,a.BANK)
    for k in H[i::8]:evaluate(root,home,k,doc,bank)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    for k in H:
        for clk in CLK:
            f=file(root,k,clk)
            v=ar.get(f.with_suffix(".json"))
            assert v["lock"]==LOCK and ar.stamp(f)==v["sha"]
            files[f.name]=dict(sha=v["sha"],metadata=ar.stamp(f.with_suffix(".json")))
    outs=[]
    for suffix in ("scores","audit","groups"):
        rows=[r for k in H for c in CLK for r in rep.read(root/f"{k}_{c}_{suffix}.csv")]
        table(root/(suffix+".csv"),rows)
        if suffix=="audit":print("independent",max(float(x["error"])for x in rows))
        if suffix=="groups":
            for q,ks in enumerate(SETS):
                for c in CLK:
                    x=[v for v in rows if v["clock"]==c and v["panel"]in ks and v["metric"]=="shape" and v["subset"]=="all"]
                    assert len(x)==len(ks)
                    print("set",q,c," ".join("%.6g"%np.mean([float(v[m])for v in x])for m in
                          ("error","classic_error","matched_error","all_error")),flush=True)
        outs.append(suffix+".csv")
    ar.put(root/"sealed.json",dict(files=files,decision=LOCK,controls=CONTROL,reports={k:ar.stamp(root/k)for k in outs}))
    print("locked",ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["sealed.json",*outs],"pack235_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
