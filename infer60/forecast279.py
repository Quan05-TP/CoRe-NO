"""H279. Seal DyMixOp reader predictions without a test-answer interface.

All model fitting, objective definitions, clocks and calibration data
are unchanged. No use of public responses. The trajectory is the unit
of reference for the optional empirical uncertainty information.
"""
from pathlib import Path
import torch,numpy as np,sys,math
from . import bank276 as bank,control277 as legacy,predict268 as p,reader274 as t
from .registry import ar,table,save,SLOTS
from .report69 import archive
m=bank.prior
d=bank.d
old=bank.old
fit=old.p.fit
STAGE="forecast279a"
LOCK={**p.LOCK,t.b.STAGE:"bf2a64e5b4aa246b8904cb26e77ba9f6a69d3d27482950eda6c24457308dfc3e",bank.STAGE:"7c458ca8c69d9394c4ab95c5f3d23925a5d247820b964b940a6bdb42c883da94",
    legacy.STAGE:"0700af89ff07f8001a0e3bb4f864c826cf8be7ff1862cf54b4e9f5c46d2c17c7",fit.STAGE:old.p.TRAIN}
CLOCKS=p.CLOCKS
NAMES=(*p.MODELS,*t.NAMES)
PRIMARY="PathLocalFree"
assert len(set(NAMES))==len(NAMES)==29
PROFILES=("residual","signal","exterior")


def file(root,k,i,clk):return root/f"{k}_{i}_{clk}.npz"


def evidence(data,norm,nets,paths):
    v,dev,cost=p.estimate(data,norm,nets)
    tick=m.timed
    src=t.n.convert(data,norm)
    pred={}
    spread={}
    for name in t.b.METHODS:
        start=tick()
        out,rad,_=t.n.infer(paths[name],src,name)
        pred[name]=out.double()
        spread[name]=rad.double()
        cost.append(tick()-start)
    for name in t.n.GATE:
        start=tick()
        out,rad,_=t.n.infer(paths[name],src,name,"free")
        pred[name+"Free"]=out.double()
        spread[name+"Free"]=rad.double()
        cost.append(tick()-start)
    assert tuple(pred)==t.NAMES
    scale=data["scale"][:,None]
    a=torch.cat([v,torch.stack(tuple(pred.values()),1)*scale[...,None]],1)
    z=torch.cat([dev,torch.stack(tuple(spread.values()),1)*scale],1)
    r=torch.stack([z,a.norm(dim=2),scale.expand_as(z)],2).clamp_min(1.e-13)
    assert r.isfinite().all()and a.isfinite().all()
    return a,r,cost


def calibrate(data,v,r):
    ratio=(v-data["y"][:,None]).norm(dim=2)[...,None]/r
    pair=ratio.unflatten(0,(-1,2)).amax(1)
    quant=lambda x:x.kthvalue(math.ceil((len(x)+1)*.90),dim=0).values
    return torch.stack((quant(pair),torch.stack([quant(v)for v in pair.chunk(8)]).amax(0)))


def past(q,x):
    return old.b.build(q,{key:x[key]for key in old.BRANCHES})


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    docs={key:m.load(home/key,sha)for key,sha in LOCK.items()}
    norm=p.b.normread(home/p.b.STAGE,docs[p.b.STAGE])
    for sub in (t.b,p.r):
        check=sub.normread(home/sub.STAGE,docs[sub.STAGE])
        for k in norm:
            for a,b in zip(norm[k],check[k]):assert torch.equal(a,b)
    cal=p.inputs(home,"Calibration",docs)
    cfg={}
    for clk in CLOCKS:
        nets=p.models(home,docs,clk,i)
        paths=t.networks(home,docs[t.b.STAGE],i,clk)
        v,r,_=evidence(cal,norm,nets,paths)
        factor=calibrate(cal,v,r)
        prior=fit.restore(home/fit.STAGE,i,clk,docs[fit.STAGE])
        cfg[clk]=(nets,paths,prior,factor)
        print("ready",i,clk,flush=True)
    for k in d.PARTS:
        h,q=d.get(home,k,14)
        data=bank.read(home,k,docs[bank.STAGE])
        x={s:bank.read(home,k,docs[bank.STAGE],s)for s,lab in bank.RAW}
        assert all(v["valid"].all()for v in x.values())
        ref=p.f.extract(h,q,x)
        err=max(float(((v.double()-data[key].double()).abs()/(1.+v.double().abs())).max())for key,v in ref.items())
        assert err<.00002,err
        before=m.timed()
        inputs,extra=past(q,x)
        common=m.timed()-before
        for clk in CLOCKS:
            fn=file(root,k,i,clk)
            tag=fn.with_suffix(".json")
            if tag.exists():
                assert ar.stamp(fn)==ar.get(tag)["sha"]and ar.get(tag)["locks"]==LOCK
                continue
            nets,paths,prior,factor=cfg[clk]
            a,r,cost=evidence(data,norm,nets,paths)
            begin=m.timed()
            y,labels,_,_=old.p.rule.infer(inputs,extra,prior)
            seconds=m.timed()-begin
            assert a.shape==(len(h)*2,len(NAMES),15)and y.shape==(len(h)*2,75,16)
            assert y.isfinite().all()and tuple(labels)==tuple(docs[m.STAGE]["rules"])
            repeat=float(((a[:,NAMES.index("Modes")]-a[:,NAMES.index("Repeat")]).abs()/
                      (1.+a[:,NAMES.index("Modes")].abs())).max())
            if clk=="fixed":assert repeat<1.e-5,repeat
            rev={key:v.flip(0)for key,v in data.items()}
            check=evidence(rev,norm,nets,paths)[0].flip(0)
            diff=float(((a-check).abs()/(1.+a.abs())).max())
            assert diff<.0001,diff
            sha=save(fn,coef=a.cpu().numpy(),policy=y.unflatten(0,(-1,2)).cpu().numpy(),
                     radius=r.cpu().numpy(),factor=factor.cpu().numpy())
            ar.put(tag,dict(sha=sha,panel=k,clock=clk,slot=i,locks=LOCK,seconds=cost,
                controls=seconds,shared=common,order=diff,layout=err,repeat=repeat))
            print("finished",k,i,clk,diff,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    timing=[]
    for k in d.PARTS:
        for i in SLOTS:
            for clk in CLOCKS:
                fn=file(root,k,i,clk)
                tag=fn.with_suffix(".json")
                r=ar.get(tag)
                assert (r["panel"],r["slot"],r["clock"],r["locks"])==(k,i,clk,LOCK)
                assert ar.stamp(fn)==r["sha"]
                files[fn.name]=dict(sha=r["sha"],metadata=ar.stamp(tag))
                timing.append({**{s:r[s]for s in ("panel","clock","slot","controls","shared","order","layout","repeat")},
                                **dict(zip(NAMES,r["seconds"]))})
    table(root/"timing.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,history=d.KEY,locks=LOCK,names=NAMES,primary=PRIMARY,
                     timing=ar.stamp(root/"timing.csv"),profiles=PROFILES))
    print("locked",ar.stamp(root/"sealed.json"),len(files),max(v["order"]for v in timing))
    archive(home,root,["sealed.json","timing.csv"],"pack279_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
