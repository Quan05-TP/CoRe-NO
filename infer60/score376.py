"""Score predictions committed before this script reads T_common and archived score tables."""
import sys,csv,json
from pathlib import Path
import numpy as np
import torch
from . import thermal375 as t, heat372 as h
from .registry import ar,save,table
from .report69 import archive
ROOT="score376a"
LOCK="fccb3e44ea3b06e10cbd907569363a2ffdc7be225fabeeb3f83e5389f57c8b7d"
WINDOWS=("within","hot","august","transfer")
REGIMES=("nominal","alternate","source_mismatch")
LAY=("one_hot","two_clustered","two_spread","four_spread")
def csvread(path):
    with path.open(encoding="utf-8-sig")as f:return list(csv.DictReader(f))
def ledger(home):
    p=home/t.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    se=ar.get(p)
    assert se["primary"]==t.PRIMARY and se["methods"]==list(t.NAMES) and se["atlas"]==t.LOCK
    f=p.parent/"ledger.csv"
    assert ar.stamp(f)==se["pred"]
    return csvread(f)
def trials(home):
    return [json.loads(r)for r in h.checked(home,"data/calibration.jsonl").read_text().splitlines()]
def targets(home):
    with np.load(h.checked(home,"data/reference_fields.npz"),allow_pickle=False)as f:
        def cast(v):
            return [x.decode()if isinstance(x,bytes)else str(x)for x in v]
        ref=cast(f["reference_id"])
        day=cast(f["window_start_utc"])
        names=cast(f["regime"])
        bias=f["imposed_offset_K"]
        y=f["T_common"].astype(float)
        assert y.shape==(60,97,216)and len(set(ref))==60 and (np.abs(y[:,0]-20)<1.e-7).all()
        xx,yy=np.meshgrid((np.arange(12)+.5)*.8/12,(np.arange(18)+.5)*1.2/18)
        assert np.allclose(np.stack([xx.ravel(),yy.ravel()],1),f["common_points_m"])
        assert np.allclose(f["sensor_points_m"],np.asarray(h.SENS))and np.allclose(f["times_h"],np.arange(97))
        amb=h.weather(home).cpu().numpy()
        for j,z in enumerate(day):
            assert np.allclose(amb[h.DATES.index(z[:10]),:,0],f["ambient_grid_C"][j],atol=1.e-5)
    keys=[(r,float(q),d[:10])for r,q,d in zip(names,bias,day)]
    assert len(set(keys))==60
    return ref,y,{k:i for i,k in enumerate(keys)}
def measure(p,y):
    assert p.shape==(len(y),len(t.NAMES),216,216)
    e=p-y[:,None]
    peak=p.amax(3)-y[:,None].amax(3)
    scores=[]
    for sl in (slice(0,24),slice(24,120),slice(120,216)):
        d=e[:,:,sl]
        z=peak[:,:,sl]
        scores.append(torch.stack([d.square().mean((2,3)).sqrt(),d.abs().mean((2,3)),z.square().mean(2).sqrt(),
                  d.abs().amax((2,3))],-1))
    return torch.stack([*scores,(scores[1]+scores[2])*.5],1)
def work(root,home,i):
    entries=ledger(home)
    rec=trials(home)
    ref,y,keys=targets(home)
    blocks=[];allrows=[];qa=[];diag=[]
    case=i%4;day=i//4
    for l in range(4):
        r=next(r for r in entries if int(r["slot"])==i and int(r["layout"])==l)
        f=home/t.ROOT/r["file"]
        assert ar.stamp(f)==r["sha"]
        with np.load(f,allow_pickle=False)as data:
            ids=data["index"].tolist()
            p=h.gpu(data["pred"]).reshape(len(ids),len(t.NAMES),216,216)
            qa.append(data["qa"]);diag.append(data["diag"])
        full=[]
        for j in ids:
            v=rec[j]
            block=(v["regime"],float(v["imposed_offset_K"]))
            assert h.DATES[day]==v["calibration_date"][:10]and v["layout"]==LAY[l]
            n=keys[block+(h.DATES[day],)]
            assert v["reference_id"]==ref[n]
            full.append(np.concatenate([y[n,73:],y[keys[block+(h.DATES[2],)],1:],y[keys[block+(h.DATES[3],)],1:]]))
        m=measure(p,h.gpu(np.stack(full)))
        assert torch.isfinite(m).all()
        blocks.append(m.cpu().numpy())
        allrows.extend(ids)
    assert len(set(allrows))==len(allrows)==600
    f=root/f"unit{i}.npz"
    tag=save(f,index=np.array(allrows),err=np.concatenate(blocks),qa=np.concatenate(qa),diag=np.concatenate(diag))
    ar.put(root/f"r{i}.json",dict(slot=i,sha=tag))
    print("end",i,flush=True)
def stack(root,j):
    parts=[]
    for i in (j,j+4):
        p=root/f"unit{i}.npz"
        assert ar.stamp(p)==ar.get(root/f"r{i}.json")["sha"]
        with np.load(p,allow_pickle=False)as f:parts.append({k:f[k]for k in f.files})
    vals={k:np.concatenate([t[k]for t in parts],0)for k in parts[0]}
    sel=np.argsort(vals["index"])
    assert np.array_equal(vals["index"][sel],np.arange(1200))
    return {k:v[sel]for k,v in vals.items()}
def groups(raw):
    values=[]
    for x in raw:
        values.append((h.DATES.index(x["calibration_date"][:10]),REGIMES.index(x["regime"]),
             float(x["imposed_offset_K"]),float(x["noise_sigma_K"]),LAY.index(x["layout"]),int(x["seed"])))
    idx=np.asarray(values)
    assert len(set(values))==1200
    return idx
def make_rows(case,group,level,x):
    num=len(x)
    means=x.mean(0)
    ans=[]
    for j,w in enumerate(WINDOWS):
        for u,k in enumerate(t.NAMES):
            a=means[j,u]
            ans.append(dict(grid=case,group=group,level=level,window=w,n=num,method=k,
                field=a[0],mae=a[1],peak=a[2],max_abs=a[3],rank=int((means[j,:,0]<a[0]).sum())+1))
    return ans
def summarize(case,values,idx):
    tab=[];diag=[];cells=[]
    x=values["err"]
    assert x.shape==(1200,4,len(t.NAMES),4)
    k=t.NAMES.index(t.PRIMARY)
    assert np.allclose(.5*(x[:,1]+x[:,2]),x[:,3])
    selections=[("all","all",np.ones(len(x),bool))]
    for j,tag in enumerate(("day","regime","offset","noise","layout","seed")):
        for val in sorted(set(idx[:,j])):
            name={0:h.DATES,1:REGIMES,4:LAY}.get(j)
            name=name[int(val)]if name else str(val)
            selections.append((tag,name,idx[:,j]==val))
    for tag,name,sel in selections:
        tab+=make_rows(case,tag,name,x[sel])
        q=values["qa"][sel]
        for j,win in enumerate(WINDOWS[:3]):
            info=values["diag"][sel,j]
            err=x[sel,j,k,0]
            gap=x[sel,j,t.NAMES.index("Mean"),0]-err
            spread=info[:,3]
            bound=info[:,4]
            cor=lambda u,v:float(np.corrcoef(u,v)[0,1])if min(np.std(u),np.std(v))>1.e-13 else 0.
            diag.append(dict(grid=case,group=tag,level=name,window=win,n=len(q),
               source_mass=q[:,0].mean(),median_ess=np.median(q[:,1:3]),ess_min=q[:,1:3].min(),
               ess_below32=int((q[:,1:3].min(1)<32).sum()),condition=np.median(q[:,3]/q[:,4].clip(1.e-12)),
               median_least_sv=np.median(q[:,4]),field=err.mean(),expected=info[:,2].mean(),actual=gap.mean(),
               gain_corr=cor(info[:,2],gap),spread=spread.mean(),sensitivity=bound.mean(),
               spread_corr=cor(spread,err),sensitivity_corr=cor(bound,err),
               low_spread=float(err[np.argsort(spread)[:len(err)//4]].mean()),
               high_spread=float(err[np.argsort(spread)[-len(err)//4:]].mean())))
    if case==1:
        for key in np.unique(idx[:,:5],axis=0):
            sel=(idx[:,:5]==key).all(1)
            assert sel.sum()==5
            for j,win in enumerate(WINDOWS):
                means=x[sel,j,:,0].mean(0)
                cells.append(dict(day=int(key[0]),regime=REGIMES[int(key[1])],offset=key[2],
                   noise=key[3],layout=LAY[int(key[4])],window=win,**dict(zip(t.NAMES,means))))
    return tab,diag,cells
def summary(root,home):
    rows=[];diag=[];cells=[]
    idx=groups(trials(home))
    for j in range(4):
        vals=stack(root,j)
        tab,b,d=summarize(j,vals,idx)
        rows+=tab;diag+=b;cells+=d
        sub=sorted([r for r in tab if r["group"]=="all"and r["window"]=="transfer"],key=lambda r:r["rank"])
        print(j,[(r["method"],round(r["field"],6))for r in sub])
        if j==1:
            for name in (*REGIMES,*LAY):
                print(name,*[(r["method"],round(r["field"],6))for r in tab
                       if r["window"]=="transfer"and r["level"]==name and(r["method"]==t.PRIMARY or r["rank"]==1)])
    names={}
    for name,tab in (("report",rows),("recovery",diag),("cells",cells)):
        p=root/f"{name}.csv"
        table(p,tab)
        names[p.name]=ar.stamp(p)
    tags=[ar.get(root/f"r{i}.json")["sha"]for i in range(8)]
    ar.put(root/"sealed.json",dict(predictions=LOCK,hashes=names,blocks=tags))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*names,"sealed.json"],"pack376_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:work(root,home,int(job))
