"""H292. Open H284 after H291 commitment 6106674b530bd0fb6b72d13641322fd11c740c0c.

No model selection here. Resample matched seeds and trajectory groups
with replacement and reselect the best alternative within every draw.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import forecast288 as p,boot270 as b,score235 as s
from .registry import ar,table,save,SLOTS
from .report69 import archive
from . import predict287 as am,predict289 as src,predict290 as var,predict291 as cone
EXTRA=(am,src,var,cone)
EXTRAKEY=("fa2929c0b199753e8d9ae7d124879828140747ec0a8acef2380b0810fca20cfc","b4c3678554799ba7e72148328792af53bce014359a27e5df4b636be6bd31e939","74009c33a9b48f0b5b6fb3b6fda46801f1561acad35aa74cdc01c907be12aa62","2c195ec3450ecc7171361387462d99ddc86155708fb16800ee55c1a01aa4059b")
m=p.m
d=p.d
c=p.legacy
bank=p.bank
PRIMARY="Minimax_Robust"
STAGE="score292a"
KEY="382c3f75344d884ef49e1cc5f9dd8a24891c8bc94eb4b14d520302414e3a5479"
TASKS=[(k,clk)for k in d.PARTS for clk in p.CLOCKS]
METRICS=("shape","full","native")


def validate(home):
    docs={k:m.load(home/k,v)for k,v in {p.STAGE:KEY,**p.LOCK}.items()}
    for t,sha in zip(EXTRA,EXTRAKEY):
        x=m.load(home/t.STAGE,sha)
        assert x["names"]==list(t.NAMES)and x["input"]==d.KEY
        docs[t.STAGE]=x
    assert docs[p.STAGE]["locks"]==p.LOCK and docs[p.STAGE]["primary"]==p.PRIMARY
    assert docs[p.STAGE]["history"]==d.KEY==docs[c.STAGE]["history"]==docs[bank.STAGE]["input"]
    assert docs[p.STAGE]["names"]==list(p.NAMES)
    col=dict(legacy=docs[c.STAGE]["names"],policy=docs[m.STAGE]["rules"],raw=bank.NAMES)
    names=[t+"_"+key for t in col for key in col[t]]+list(p.NAMES)+["ExactZero"]
    assert len(set(names))==len(names)==833
    names.extend(v for mod in EXTRA for v in mod.NAMES)
    assert len(set(names))==len(names)==929,(len(names),len(set(names)))
    return docs,names


def groups(names):
    direct=p.p.r.METHODS
    eligible=[i for i,t in enumerate(names)if t!=PRIMARY]
    def cols(items):return [names.index(t)for t in items if t!=PRIMARY]
    return dict(eligible=eligible,matched=cols(cone.NAMES),prior=list(range(833)),legacy=list(range(341)),
          readers=cols(p.NAMES),direct=cols(direct),physical=list(range(416,803)),new=cols(am.NAMES),
          boundary=cols([z for z in am.NAMES if z.startswith("Boundary")]),compact=cols(src.NAMES),
          refine=cols(var.NAMES),all_source=cols([*src.NAMES,*var.NAMES,*cone.NAMES]))


def observations(home,k,docs):
    parent=home/d.INPUT
    tag=parent/"inventory.json"
    assert ar.stamp(tag)==d.KEY
    record=ar.get(tag)[k]
    tag=parent/"metadata"/(k+".json")
    assert ar.stamp(tag)==record["record"]
    meta=ar.get(tag)
    y=ar.load(parent/"answer"/(k+".npz"),meta["answer"])["z"]
    assert y.shape==(d.data.counts(k),2,16)and y.dtype==np.float64 and np.isfinite(y).all()
    assert [v["row"]for v in meta["runs"]]==list(range(d.data.counts(k)))
    assert len(set(v["initial"]for v in meta["runs"]))==len(y)
    return s.gpu(y)


def prior(home,k,i,clk,docs):
    path=c.out(home/c.STAGE,k,14,clk,i)
    x,tag=m.check(path,docs[c.STAGE]["predictions"][path.name])
    assert tag["identity"]==c.identity(i,k,14,clk,c.MAX)and tag["names"]==docs[c.STAGE]["names"]
    return s.gpu(x["pred"]),s.gpu(x["level"])


def recent(home,k,i,clk,docs):
    path=p.file(home/p.STAGE,k,i,clk)
    v,t=m.check(path,docs[p.STAGE]["files"][path.name])
    assert (t["panel"],t["clock"],t["slot"],t["locks"])==(k,clk,i,p.LOCK)
    return v


def file(root,k,clk):return root/f"{k}_{clk}.npz"


def evidence(v,y,t,clock,k,i):
    a=s.gpu(v["coef"])[:,t]
    y=s.ctr(y).flatten(0,1)@p.p.f.r.dct(y.device).T
    amp=a.norm(dim=1)
    norm=y.norm(dim=1)
    err=(a-y).norm(dim=1)
    improve=norm>err
    oracle=(a*y).sum(1).clamp_min(0.)/amp.square().clamp_min(1.e-30)
    best=(a*oracle[:,None]-y).norm(dim=1)
    factor=s.gpu(v["factor"])[:,t]
    scatter=s.gpu(v["radius"])[:,t]
    for j,name in enumerate(("pooled","worst")):
        for u,profile in enumerate(p.PROFILES):
            r=factor[j,u]*scatter[:,u]
            hit=(err<=r)
            accept=amp>2.*r
            assert not (hit&accept&~improve).any()
            yield dict(panel=k,clock=clock,slot=i,group=name,profile=profile,hit=int(hit.sum()),
                covered=int(hit.view(-1,2).all(1).sum()),total=len(err),declared=int(accept.sum()),
                useful=int((improve&accept).sum()),better=int(improve.sum()),mass=float(norm.sum()),
                oracle=float(best.sum()),gated=float(torch.where(accept,err,norm).sum()),raw=float(err.sum()),
                negative=int(((a*y).sum(1)<0).sum()),truth_zero=int((norm==0).sum()))


def calculate(home,k,clk,docs,names):
    y=observations(home,k,docs)
    base,measure=s.scorers(y)
    raw=torch.cat([bank.read(home,k,docs[bank.STAGE],key)["pred"].double()for key,_ in bank.RAW],2)
    extra=torch.cat([t.read(home,k,docs[t.STAGE])["pred"].double()for t in EXTRA],2)
    null=torch.zeros_like(y)[:,:,None]
    D=p.p.f.r.dct("cuda")
    level0=None
    cube=[]
    guard=[]
    gap=0.
    for i in SLOTS:
        early,level=prior(home,k,i,clk,docs)
        if level0 is None:level0=level
        assert torch.equal(level,level0)
        v=recent(home,k,i,clk,docs)
        coef=s.gpu(v["coef"])
        policy=s.gpu(v["policy"])
        pred=torch.cat((early,policy,raw,(coef@D).unflatten(0,(-1,2)),null,extra),2)
        assert pred.shape==(d.data.counts(k),2,len(names),16)
        numerator,e=measure(pred,level)
        np.testing.assert_allclose(numerator[0,:,names.index('ExactZero')],base[0],rtol=1.e-12,atol=1.e-13)
        gap=max(gap,float(e))
        cube.append(numerator)
        guard.extend(evidence(v,y,p.NAMES.index(p.PRIMARY),clk,k,i))
    return np.stack(cube),base,gap,guard


def boot(k,cube,base):
    weights=b.replace(8,819)/8.
    traj=b.replace(d.data.counts(k),8784+d.PARTS.index(k))
    a,z=[],[]
    for j in range(2):
        value,per=b.group(s.gpu(cube[:,j]),s.gpu(base[j]),traj,weights)
        a.append(value.cpu().numpy())
        z.append(per.cpu().numpy())
    return np.stack(a),np.stack(z)


@torch.no_grad()
def run(root,home,i):
    d.b.timecheck()
    docs,names=validate(home)
    idx=names.index(PRIMARY)
    for k,clk in TASKS[i::8]:
        fn=file(root,k,clk)
        tag=fn.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(fn)==ar.get(tag)["sha"]
            continue
        cube,base,delta,guard=calculate(home,k,clk,docs,names)
        values,seeds=boot(k,cube,base)
        assert np.isfinite(seeds).all()
        sha=save(fn,cube=cube,base=base,values=values,seed=seeds)
        ar.put(tag,dict(sha=sha,source=KEY,panel=k,clock=clk,error=delta,guard=guard,
            missing=int(np.isnan(values[:,1:,idx]).sum())))
        a=values[0,0]
        print(k,clk,a[idx],names[a.argmin()],a.min(),flush=True)
    print("end",i,flush=True)


def compare(rows,k,clk,metric,names,group,values,seed,full=None):
    pos=names.index(PRIMARY)
    def add(tag,name,other,per):
        diff=other-values[:,pos]
        assert np.isfinite(diff[0])
        good=diff[1:][np.isfinite(diff[1:])]
        assert len(good)>0
        r=dict(panel=k,clock=clk,metric=metric,pool=tag,rival=name,ours=values[0,pos],other=other[0],
            gain=diff[0],seed_wins=int((per>seed[:,pos]).sum()),valid=len(good),positive=(good>0).mean())
        for q,suffix in ((1,""),(4,"4"),(6,"6")):
            r["low"+suffix],r["high"+suffix]=np.quantile(good,[.025/q,1.-.025/q])
        rows.append(r)
    for label,ids in group.items():
        j=ids[values[0,ids].argmin()]
        add(label,names[j],values[:,ids].min(1),seed[:,j])
        if full is not None:
            mats,individuals=full
            chosen=[ids[x[0,ids].argmin()]for x in mats]
            add(label+"_separate","+".join(names[z]for z in chosen),
               np.mean([x[:,ids].min(1)for x in mats],0),
               np.mean([x[:,j]for x,j in zip(individuals,chosen)],0))
    for tag in ("Modes","Evidence","Local","PathLocal","legacy_Legacy_Trace","legacy_Legacy_AKR","legacy_Lens_H53",
                 "raw_phase_Weak","ExactZero","PathLocalFree","Dispersion_Projected","Dispersion_Evidence",
                 "Boundary_Profile","Source_Resolve","Refine_Constrained","Refine_Unit","Minimax_Ball","Minimax_Soft",
                 "Minimax_Tight","Minimax_Residual","Minimax_Best"):
        j=names.index(tag)
        add("fixed_"+tag,tag,values[:,j],seed[:,j])


def seal(root,home):
    docs,names=validate(home)
    panels=(*d.PARTS,"Equal2")
    pools=groups(names)
    files={}
    scores=[]
    audit=[]
    cmp=[]
    guard=[]
    for clk in p.CLOCKS:
        mats=[]
        seeds=[]
        for k in d.PARTS:
            f=file(root,k,clk)
            tag=f.with_suffix(".json")
            meta=ar.get(tag)
            assert (meta["source"],meta["panel"],meta["clock"])==(KEY,k,clk)
            x=ar.load(f,meta["sha"])
            files[f.name]=dict(sha=meta["sha"],metadata=ar.stamp(tag))
            guard.extend(meta["guard"])
            audit.append(dict(panel=k,clock=clk,count=len(x["base"][0]),error=meta["error"],
                zero=int((x["base"][0]==0).sum()),missing=meta["missing"]))
            val=x["values"]
            per=x["cube"].sum(2)/x["base"].sum(1)[None,:,None]
            per=per.transpose(1,0,2)
            np.testing.assert_allclose(val[:,0],per[:2].mean(1),rtol=1.e-10,atol=1.e-12)
            mats.append(val)
            seeds.append(per)
        for index,k in enumerate(panels):
            v=mats[index]if index<2 else np.mean(mats,0)
            a=seeds[index]if index<2 else np.mean(seeds,0)
            for u,metric in enumerate(METRICS):
                point=a[u].mean(0)
                order=np.argsort(point)
                rank=np.empty_like(order)
                rank[order]=np.arange(1,len(order)+1)
                for j,name in enumerate(names):
                    scores.append(dict(panel=k,clock=clk,metric=metric,method=name,error=point[j],rank=rank[j],
                      std=a[u,:,j].std(ddof=1),**{f"seed{i}":z for i,z in enumerate(a[u,:,j])}))
                if u<2:
                    other=([x[u]for x in mats],[x[u]for x in seeds])if index==2 else None
                    compare(cmp,k,clk,metric,names,pools,v[u],a[u],other)
                if u==0:print(k,clk,round(point[names.index(PRIMARY)],6),names[order[0]],round(point[order[0]],6))
    files_out=[]
    for key,rows in dict(scores=scores,audit=audit,compare=cmp,calibration=guard).items():
        table(root/(key+".csv"),rows)
        files_out.append(key+".csv")
    ar.put(root/"sealed.json",dict(files=files,names=names,primary=PRIMARY,source=KEY,
           scores={key:ar.stamp(root/key)for key in files_out}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files_out,"sealed.json"],"pack292_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
