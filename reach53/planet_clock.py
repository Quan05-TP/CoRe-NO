"""Isolate the effect of fractional durations on the registered Planet task.

No fitting. The nominal counterfactual preserves all 75 values, the sample
pattern, average native interval and forecast lead. Both predictions are
verified and reduced by the same units used in the original test.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from . import protocol as p
from .archive import put,get,stamp,load,pack
from .budget import configure
from .graph import Forward
from .policy_fit import restored
from .revisit import MAIN,RECORD,packets,reduce_y,reference,CHECKS,H
from .kernel import predict
from .span_score import rows
from .evaluate import await_fit

PANEL="Planet"
VARIANTS=("measured","nominal")


def nominal(a):
    assert a.shape[-1]==84
    x=a.clone()if isinstance(a,torch.Tensor)else a.copy()
    x[...,77:]=1.
    return x


def emit(dest,slot,tag,tick,f,sig,d):
    item=dest/str(slot)/(tick+tag+".npz")
    meta=item.with_suffix(".json")
    d=np.asarray(d,dtype="f")
    assert d.shape==(2,12,840,16)and np.isfinite(d).all()
    h=pack(item,forecast=d)
    put(meta,dict(slot=slot,reader=tag,tick=tick,file=h,src=sig,net=f))


def cpu(dest,src):
    (a,b,c),sig=packets(src,PANEL,"cpu")
    actual=a.numpy().reshape(12,840,84)
    mask=b.numpy().reshape(12,840,75)
    values={}
    for label,u in zip(VARIANTS,(actual,nominal(actual))):
        d=[predict(x,m)for x,m in zip(u,mask)]
        for k in p.KINDS:
            values.setdefault(k,[]).append(np.stack([v[k][:,0]for v in d]))
    for k,q in values.items():emit(dest,"cpu",k,"static",None,sig,q)
    time=actual[...,77:]
    put(dest/"intervals.json",dict(low=float(time.min()),high=float(time.max()),
                                   obs=int((time[...,:4]!=1.).sum()),
                                   target=int((time[...,4]!=1.).sum())))
    print("end cpu",flush=True)


@torch.no_grad()
def lane(dest,i,prev,src,primary,more):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prev/f"lane{i}.log",i,timeout=27000)
    (a,b,c),sig=packets(src,PANEL,"cuda")
    other=nominal(a)
    for m in p.NEURAL:
        base=more if m in p.TRIALS else primary
        f=stamp(base/"models"/f"{m}_{i}.pt")
        for t in p.MILESTONES:
            path=dest/str(i)/(t+m+".json")
            if path.exists():
                rec=get(path)
                assert rec["net"]==f and rec["file"]==stamp(path.with_suffix(".npz")) and rec["src"]==sig
                continue
            net=restored(base,m,i,t,"cuda")
            fn=Forward(net,False)
            vals=[fn.run(x,b,c)[0].reshape(12,840,16).cpu().numpy()for x in(a,other)]
            emit(dest,i,m,t,f,sig,vals)
            del fn,net
        print("predicted",i,m,flush=True)
    print("end",i,flush=True)


def check_scores(pred,ans,archive):
    from .inference import design,panel_risks
    from .catalogue import SIZES
    assert stamp(archive/"record.json")==RECORD
    rec=get(archive/"record.json")
    assert rec["seal"]==H
    y,idx,proof=reference(ans,PANEL)
    n=SIZES[PANEL]
    plan=design()
    target=reduce_y(y,idx[:,1],np.zeros((len(MAIN),len(y),16)),n)
    trace={}
    result=[]
    for tick in p.MILESTONES:
        path="paired/"+tick+"/"+PANEL+".npz"
        old=load(archive/path,rec["files"][path])
        for j,m in enumerate(p.ALL):
            u=np.empty((8,2,*target.shape))
            for i in range(1 if m in p.KINDS else 8):
                slot,t=("cpu","static")if m in p.KINDS else (i,tick)
                q=pred/str(slot)/(t+m+".npz")
                meta=get(q.with_suffix(".json"))
                assert (meta["reader"],meta["slot"],meta["tick"])==(m,slot,t)
                z=load(q,meta["file"])["forecast"]
                assert z.shape==(2,len(MAIN),len(y),16)
                trace[f"{slot}/{q.name}"]=meta["file"]
                for h,a in enumerate(z):u[i,h]=reduce_y(y,idx[:,1],a,n)
            if m in p.KINDS:u[1:]=u[0]
            for k,e in enumerate(("main","far","d4","d8")):
                r=CHECKS.index(e)
                np.testing.assert_allclose(old["unit_ref"][r],target[k],rtol=1.e-10,atol=1.e-13)
                delta=np.abs((u[:,0,k]-old["unit"][:,j,r]).sum(1)/target[k].sum(0)).max()
                assert delta<1.e-5,(tick,e,m,delta)
                x=panel_risks(plan,PANEL,u[:,:,k],target[k])
                for ix,metric in enumerate(("spatial","full")):
                    d=x[:,1,ix]-x[:,0,ix]
                    lo,hi=np.quantile(d[9:],[.025,.975])
                    result.append(dict(tick=tick,endpoint=e,reader=m,metric=metric,
                              measured=x[0,0,ix],nominal=x[0,1,ix],change=d[0],
                              lower=lo,upper=hi,max_replay_error=delta))
        print("checked",tick,flush=True)
    return result,trace,proof


def report(out,pred,ans,archive):
    result,trace,ref=check_scores(pred,ans,archive)
    f=out/"durations.csv"
    rows(f,result)
    put(out/"analysis.json",dict(retrospective=True,reference=ref,signature=H,
         record=RECORD,inputs=trace,intervals=get(pred/"intervals.json"),
         tables=dict(durations=stamp(f))))
    print("checked",max(r["max_replay_error"]for r in result),flush=True)


if __name__=="__main__":
    if sys.argv[2]=="cpu":cpu(Path(sys.argv[1]),Path(sys.argv[3]))
    elif sys.argv[2]=="report":report(Path(sys.argv[1]),*map(Path,sys.argv[3:]))
    else:lane(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
