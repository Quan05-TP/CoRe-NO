"""Signed-span diagnostics. Use only after both prediction and choice commitments."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from . import horizon_forecast as hf,horizon_reduce as hr
from . import horizon_stats as hs
from .aperture_fit import CLOCKS
from .aperture import GAPS,N
from .budget import configure
from .census import query_grid,centered,dct,COST
from .census_study import DESIGN,PANELS,PICKS,POLICIES,CONTRAST,PRNG,UNITS
from .census_train import reader
from .evaluate import await_fit
from .horizon_report import table,grouped,mean
from .span_score import rows

KEYS=("base","signed","positive","tied","grid","actual","wrong_sign","grid_loss","selection",
      "opportunity","gain","expected","advantage","retained_signal","retained_error")
RATES=("empty","unequal","correct","keep","low","high")


def norm(x):return x.square().mean(-1).sqrt()


def envelope(y,u,grid):
    # Reproject in double precision to avoid roundoff in the DCT subspace.
    low=torch.as_tensor(np.linalg.qr(dct().astype(float))[0][:,1:3],device=y.device)
    x=centered(u)
    a=(x@low)@low.T
    v=torch.stack((a,x-a),1)
    scale=norm(v)
    axis=v/scale.clamp_min(1.e-36)[...,None]
    proj=(axis*y[:,None]).mean(2)
    def error(coeff):return norm((axis*coeff[...,None]).sum(1)-y)
    opts=norm(torch.einsum("is,bsk->bik",grid,v)-y[:,None])
    signed=error(proj)
    positive=error(proj.clamp_min(0.))
    tied=opts[:,grid[:,0]==grid[:,1]].amin(1)
    full=opts.amin(1)
    base=norm(x-y)
    ref=norm(y)
    for lhs,rhs in ((signed,positive),(positive,full),(full,tied),(tied,base),(tied,ref)):
        assert (lhs<=rhs+(base+ref)*1.e-8+1.e-20).all()
    return dict(base=base,signed=signed,positive=positive,tied=tied,grid=full,
                wrong_sign=positive-signed,grid_loss=full-positive)


def extract(net,t):
    raw,q,u,curve,n2=net.components(t)
    k=((curve+COST)*n2.sqrt()).argmin(1)
    a=net.grid.index_select(0,k)
    coef=(a[:,:,None]*q).sum(1)
    pred=(raw.mean(-1,True)+coef)*u
    delta=(curve*n2.sqrt()).gather(1,k[:,None])*u
    return torch.cat((pred,raw*u,a,delta),1)


def describe(y,result,truth,grid):
    y=centered(y)
    pred,base,step,diff=result.split((16,16,2,1),-1)
    # Check the same batch evaluation against the exact committed array.
    torch.testing.assert_close(pred,truth,rtol=1.e-5,atol=1.e-8)
    e=norm(y-centered(truth))
    signal=norm(y)
    d=envelope(y,base,grid)
    empty=(step==0.).all(1)
    use=~empty
    e0=d["base"]
    assert (d["grid"]<=e+(e0+signal)*2.e-5+1.e-15).all()
    d.update(actual=e,selection=e-d["grid"],opportunity=signal-d["grid"],gain=signal-e,
       expected=-diff[:,0],advantage=e0-e,retained_signal=signal*use,retained_error=e*use,
       empty=empty.double(),unequal=(step[:,0]!=step[:,1]).double(),correct=(e<signal).double(),
       keep=use.double(),low=step[:,0],high=step[:,1],signal=signal)
    torch.testing.assert_close(d["signed"]+d["wrong_sign"]+d["grid_loss"]+d["selection"],e,
                               atol=2.e-13,rtol=2.e-10)
    return torch.stack([d[k]for k in KEYS+RATES+("signal",)],1)


def condensed(a,unit,j,k):
    x=a.cpu().numpy()
    assert np.isfinite(x).all()
    count=np.bincount(unit,minlength=k)
    assert len(count)==k and count.min()>0
    out=np.zeros((k,x.shape[-1]))
    np.add.at(out,unit,x)
    return np.column_stack((out,count))


@torch.no_grad()
def run(root,out,slot,split,lock,seal):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.39)
    fp=root/"fore55a"
    pilot=root/"pilot55a"
    orders=root/"orders55a"
    s,orders_doc,m=hr.require(fp,orders,root/"split55a",seal,lock,split,DESIGN)
    guide=orders_doc["runs"][slot]
    grid=query_grid().cuda().double()
    effects=[]
    files={}
    for tick in CLOCKS:
        net,doc=reader(root,"Census",slot,tick)
        assert guide["reader"]["Census"]["file"]==doc["file"]
        for p,nunit in zip(PANELS,UNITS):
            info=m["panels"][p]
            a,b,key=hf.inputs(pilot,root/"extra55a",p,DESIGN)
            assert key==info["extra"]
            v=torch.from_numpy(hf.packets(a,b)).cuda()
            q=torch.cat([extract(net,t)for t in v.split(768)]).reshape(3,len(a[0]),N,35)
            z=hf.file(fp,slot,tick,"Census",p,DESIGN)
            assert ar.stamp(z)==s["files"][z.relative_to(fp).as_posix()]
            truth=torch.from_numpy(np.load(z,allow_pickle=False)).cuda()
            torch.testing.assert_close(q[:,:,:,:16],truth,atol=1.e-8,rtol=1.e-5)
            choices=ar.load(orders/tick/str(slot)/(p+".npz"),guide["stage"][tick]["files"][p])
            ans=ar.load(root/"answer55a"/(p+".npz"),info["answer"])
            y=torch.tensor(ans["y"],device="cuda",dtype=torch.float64)
            x=torch.arange(len(y),device="cuda")
            for j,g in enumerate(GAPS):
                for h in PICKS:
                    idx=torch.as_tensor(choices["choice"][j,:,DESIGN.choices.index(h)],device="cuda").long()
                    win=describe(y,q[j,x,idx].double(),truth[j,x,idx].double(),grid)
                    f=out/tick/str(slot)/f"{p}_{h}_{g}.npz"
                    files[f.relative_to(out).as_posix()]=ar.pack(f,totals=condensed(win,ans["unit"],j,nunit))
                    for k in [0]+sorted(np.unique(ans["scale"]).tolist()):
                        use=ans["scale"]==k if k else np.ones(len(y),bool)
                        t=win[torch.as_tensor(use,device="cuda")].sum(0).cpu().numpy()
                        r={name:t[i]/(t[-1] if name in KEYS else use.sum())for i,name in enumerate(KEYS+RATES)}
                        effects.append(dict(panel=p,clock=tick,gap=g,plan=h,pitch=k,slot=slot,**r))
            print("done",tick,p,flush=True)
    path=out/f"stage{slot}.csv"
    rows(path,effects)
    ar.put(path.with_suffix(".json"),dict(files=files,sha=ar.stamp(path),seal=seal))
    print("end",slot,flush=True)


def summarize(samples,plan,p,device="cuda"):
    # samples [paired seed, unit, sums incl. signal and count].
    sums=np.stack(samples)
    n=len(KEYS)
    assert sums.shape==(8,UNITS[PANELS.index(p)],n+len(RATES)+2)
    assert np.all(sums[:,:,-2:]==sums[:1,:,-2:])
    def double(v):return torch.as_tensor(v,dtype=torch.float64,device=device)
    records=[]
    flat=double(sums.reshape(-1,sums.shape[-1]))
    for s in range(0,len(plan.seeds),1024):
        sel=slice(s,s+1024)
        b=double(plan.panels[p][sel])
        w=double(plan.seeds[sel])
        z=(w[:,:,None]*b[:,None]).flatten(1)@flat
        assert (z[:,-2:]>0.).all()
        pooled=torch.cat((z[:,:n]/z[:,[-2]],z[:,n:-2]/z[:,[-1]]),1)
        records.append(pooled.cpu().numpy())
    result=np.concatenate(records)
    x=sums.sum(1)
    expected=np.concatenate((x[:,:n]/x[:,[-2]],x[:,n:-2]/x[:,[-1]]),1)
    np.testing.assert_allclose(result[1:9],expected,rtol=1.e-9,atol=1.e-12)
    np.testing.assert_allclose(result[0],expected.mean(0),rtol=1.e-9,atol=1.e-12)
    return result


def export(x,p,tick,g,policy):
    gains=KEYS+RATES
    v=dict(zip(gains,x.T))
    v["tied_gap"]=v["tied"]-v["grid"]
    v["hindsight_gap"]=v["actual"]-v["grid"]
    if (v["retained_signal"]>0).all():
        v["retained_relative"]=v["retained_error"]/v["retained_signal"]
    for name,a in v.items():
        lo,hi=np.quantile(a[9:],[.025,.975])
        yield dict(clock=tick,gap=g,plan=policy,panel=p,metric=name,estimate=a[0],lo=lo,hi=hi,
                   positive=int((a[1:9]>0).sum()))


def collect(out,seal):
    configure()
    data=[]
    all_files={}
    for i in range(8):
        await_fit(out/f"lane{i}.log",i,timeout=9800)
        path=out/f"stage{i}.json"
        doc=ar.get(path)
        assert doc["seal"]==seal
        assert all_files.keys().isdisjoint(doc["files"].keys())
        all_files.update(doc["files"])
        data.extend(table(out,path.stem,doc["sha"]))
    stats=[]
    grouped_data=grouped(data,("panel","clock","gap","plan","pitch"))
    for label,part in grouped_data:
        assert len(part)==8 and {int(v["slot"])for v in part}==set(range(8))
        stats.append(dict(**label,**mean(part,KEYS+RATES)))
    plan=hs.design(hs.DRAWS,PRNG,count=8,sizes=dict(zip(PANELS,UNITS)))
    checks=[]
    for tick in CLOCKS:
        for g in GAPS:
            for h in PICKS:
                macro={name:0. for name in CONTRAST}
                for j,p in enumerate(PANELS):
                    def one(slot):
                        k=f"{tick}/{slot}/{p}_{h}_{g}.npz"
                        return ar.load(out/k,all_files[k])["totals"]
                    x=summarize([one(slot)for slot in range(8)],plan,p)
                    checks.extend(export(x,p,tick,g,h))
                    for name,weight in CONTRAST.items():macro[name]+=weight[j]*x
                for name,x in macro.items():checks.extend(export(x,name,tick,g,h))
                print("bootstrap",tick,g,h,flush=True)
    rows(out/"span.csv",stats)
    rows(out/"scores.csv",checks)
    ar.put(out/"summary.json",dict(files={"span":ar.stamp(out/"span.csv"),"scores":ar.stamp(out/"scores.csv")},
            seal=seal,prng=PRNG,draws=hs.DRAWS))
    print("complete",len(stats),len(checks),ar.stamp(out/"summary.json"),flush=True)


if __name__=="__main__":
    op,root,split,lock,seal=sys.argv[1:]
    home=Path(root)
    out=home/"span55a"
    if op=="collect":collect(out,seal)
    else:run(home,out,int(op),split,lock,seal)
