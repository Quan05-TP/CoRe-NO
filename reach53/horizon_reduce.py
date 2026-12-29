"""A800 per-seed, per-action paired costs. Only after publishing the prediction hashes."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.stats import rankdata
from . import archive as ar
from .aperture import NAMES,GAPS,N
from .aperture_fit import CLOCKS,SEEDS
from .budget import configure
from .metrics import loss,keep_weights,corr,RETAIN,dct
from .horizon_policy import ORDERS,POLICY
from .horizon_orders import rule_names
from .horizon_forecast import file,shape,READERS,STANDARD,LINEAR
from .horizon_data import PANELS,COUNTS,UNITS,WINDOWS
from .span_score import rows


CHOICES=ORDERS+rule_names()
EXTRA=("Uniform","Matched","Hindsight")
POLICIES=CHOICES+EXTRA
PICKS=("Both","Even")
SEAL="485cee5f1d832c0c556c450ff5bc1159ecac20894c71f4d6623f68195a2e880f"
LOCK="ebcdf44bee9ba1a5f7c7427d3791502385d045e141dc7749217fea48a072f9a1"
SPLIT="a70a03703fceda91998925f78f1adaa2ec1d57e489a3babf20ffabc52620f1c6"


def require(fore,orders,curation,seal=SEAL,lock=LOCK,split=SPLIT,study=STANDARD):
    f=fore/"sealed.json"
    o=orders/"locked.json"
    c=curation/"manifest.json"
    assert ar.stamp(f)==seal and ar.stamp(o)==lock and ar.stamp(c)==split
    s,b,m=map(ar.get,(f,o,c))
    assert s["split"]==split and s["locked"]==lock and b["pilot"]==m["pilot"]
    assert s["readers"]==list(study.readers)and tuple(b["orders"])==study.choices
    assert len(s["files"])==len(study.panels)*(16*len(study.models)+len(LINEAR)) and tuple(b["variance"])==rule_names()
    return s,b,m


def read(fore,orders,answers,docs,p,tick,slot,study=STANDARD,counts=COUNTS,units=UNITS):
    choices_all=study.choices+rule_names()
    s,b,m=docs
    md=m["panels"][p]
    n=md["windows"]
    answer=ar.load(answers/(p+".npz"),md["answer"])
    assert answer["y"].shape==(n,16)
    idx=study.panels.index(p)
    assert np.array_equal(np.unique(answer["record"]),np.arange(counts[idx]))
    assert np.array_equal(np.unique(answer["unit"]),np.arange(units[idx]))
    key=b["runs"][slot]["stage"][tick]["files"][p]
    d=ar.load(orders/tick/str(slot)/(p+".npz"),key)
    fixed=ar.load(orders/"variance"/(p+".npz"),b["rule"][p])
    choices=np.concatenate((d["choice"],fixed["choice"]),axis=2)
    assert choices.shape==(3,n,len(choices_all))and choices.max()<N
    assert np.all(choices[:,:,choices_all.index("Even")]==0)
    def lookup(name):
        path=file(fore,slot,tick,name,p,study)
        assert ar.stamp(path)==s["files"][path.relative_to(fore).as_posix()]
        a=np.load(path,allow_pickle=False)
        assert a.shape==shape(p,study)and a.dtype==np.float32 and np.isfinite(a).all()
        return torch.from_numpy(a).to("cuda",dtype=torch.float64)
    return answer,choices,d["risk"],torch.stack([lookup(name)for name in study.readers],3)


def rms(a):return a.square().mean(-1).sqrt()


def raw(a):
    b=a-a.mean(-1,keepdim=True)
    return torch.stack((rms(b),rms(a)),-1)


def stats(y,p):
    # Each selected prediction has two risks and a signed projection on two low modes.
    b=torch.as_tensor(np.linalg.qr(dct().astype(float))[0][:,1:3],device=p.device)
    def project(x):return (x-x.mean(-1,keepdim=True))@b
    a,c=project(y),project(p)
    return torch.stack((a.square().sum(-1).expand_as(c[...,0])/16.,c.square().sum(-1)/16.,
                        (a*c).sum(-1)/16.,(a-c).norm(dim=-1)/4.,a.norm(dim=-1).expand_as(c[...,0])/4.),-1)


def costs(y,pred,choices,methods=READERS,actions=CHOICES,picks=PICKS):
    g,n,k,m,_=pred.shape
    assert pred.dtype==torch.float64 and y.dtype==torch.float64
    target=raw(y)
    errors=raw(pred-y[None,:,None,None])
    zero=methods.index("Zero")
    torch.testing.assert_close(errors[:,:,:,zero],target[None,:,None].expand(g,n,k,2),atol=0.,rtol=0.)
    j=torch.arange(g,device=y.device)[:,None]
    w=torch.arange(n,device=y.device)[None]
    idx=torch.as_tensor(choices,dtype=torch.long,device=y.device)
    init=0
    opts=errors[:,:,:,init]
    moves=opts[j[:,:,None],w[:,:,None],idx]
    chosen=idx[:,:,actions.index(picks[0])]
    freq=torch.nn.functional.one_hot(chosen,k).to(y.dtype)
    a=opts.mean(2)
    h=opts[j,w,opts[:,:,:,0].argmin(-1)]
    # The matched-frequency estimate is recomputed with cluster counts in each resample.
    policy=torch.cat((moves,a[:,:,None],opts.mul(freq.mean(1,True)[...,None]).sum(2)[:,:,None],
                      h[:,:,None]),2)
    cols,align=[],[]
    for key in picks:
        ix=idx[:,:,actions.index(key)]
        cols.append(errors[j,w,ix])
        align.append(stats(y[None,:,None],pred[j,w,ix]))
    result=dict(target=target,full=errors,reader=torch.stack(cols,2),projection=torch.stack(align,2),
                policy=policy,freq=freq)
    return {name:v.cpu().numpy()for name,v in result.items()}


def reliability(score,choices,risk,tick,p,slot,picks=PICKS,actions=CHOICES,methods=POLICY):
    d=np.arange(len(score["target"]))
    target=score["target"][:,0]
    for j,g in enumerate(GAPS):
        true=score["full"][j,:,:,0,0]
        for consumer in picks+("Summary",):
            chosen=choices[j,:,actions.index(consumer)]
            err=true[d,chosen]
            for estimator in (picks[0],"Summary","Direct"):
                learned=risk[j,d,methods.index(estimator),chosen].astype("d")
                assert np.isfinite(learned).all()and (learned>=0).all()
                ok=target>0
                rank=corr(rankdata(learned[ok]),rankdata(err[ok]/target[ok]))
                for rate in RETAIN:
                    a=keep_weights(-learned,rate)
                    avg=lambda v:float(a@v/a.sum())
                    e,t=avg(err),avg(target)
                    yield dict(panel=p,tick=tick,slot=slot,gap=g,consumer=consumer,risk=estimator,
                               coverage=rate,retained=float(a.sum()),zero=int((~ok).sum()),
                               forecast=avg(learned),rank=rank,relative=e/t if t else None,
                               error=e,signal=t,beat_zero=avg((err<target).astype(float)))


def budget_panel(score,choices,x,tick,p,slot,actions=CHOICES):
    n=len(x["y"])
    z=score["target"]
    tags=[0]+sorted(set(map(int,x["scale"])))
    for j,g in enumerate(GAPS):
        for pitch in tags:
            ix=np.ones(n,bool)if not pitch else x["scale"]==pitch
            y=z[ix].sum(0)
            idx=choices[j,ix]
            for name in actions:
                k=actions.index(name)
                a=np.bincount(idx[:,k],minlength=N)
                b=score["policy"][j,ix,k].sum(0)
                yield dict(tick=tick,slot=slot,panel=p,gap=g,pitch=pitch,decision=name,
                           windows=int(ix.sum()),spatial=b[0]/y[0],full=b[1]/y[1],**dict(zip(NAMES,a)))


@torch.no_grad()
def run(dest,slot,fore,orders,answers,curation,*,study=STANDARD,counts=COUNTS,units=UNITS,
        seal=SEAL,lock=LOCK,split=SPLIT):
    actions=study.choices+rule_names()
    picks=(study.policies[0],"Even")
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.42)
    docs=require(fore,orders,curation,seal,lock,split,study)
    for tick in CLOCKS:
        out=dest/tick/str(slot)
        files={}
        tab=[]
        stats=[]
        for p in study.panels:
            x,choices,risk,pred=read(fore,orders,answers,docs,p,tick,slot,study,counts,units)
            y=torch.from_numpy(x["y"]).double().cuda()
            score=costs(y,pred,choices,study.readers,actions,picks)
            np.testing.assert_allclose(score["target"],loss(x["y"])[:,:2],rtol=1.e-12,
                                       atol=1.e-14*abs(x["y"]).max())
            for k,which in enumerate(picks):
                np.testing.assert_array_equal(score["reader"][:,:,k,0],score["policy"][:,:,actions.index(which)])
            tab.extend(reliability(score,choices,risk,tick,p,slot,picks,actions,study.policies))
            stats.extend(budget_panel(score,choices,x,tick,p,slot,actions))
            subset={name:x[name]for name in ("scale","record","unit","row")}
            files[p]=ar.pack(out/(p+".npz"),**score,**subset)
            print(tick,slot,p,files[p][:12],flush=True)
            del pred,score
        rows(out/"coverage.csv",tab)
        rows(out/"counts.csv",stats)
        ar.put(out/"unit.json",dict(seal=seal,cost=files,coverage=ar.stamp(out/"coverage.csv"),
                                   counts=ar.stamp(out/"counts.csv")))
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
