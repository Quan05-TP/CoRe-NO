"""Exploratory replay on already opened H53 cases. Never a fresh test.

The predictor loads only frozen parameters and the original 75 measurements.
The reducer compares its unit totals with the original reports, and includes
two old readers as numerical checks on every seed, tick, panel and endpoint.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from . import protocol as p
from .archive import get,stamp,load,put,pack
from .catalogue import SIZES
from .budget import configure,clock
from .measure import machine_batches
from .policy_fit import restored
from .predict import MAIN,bundle
from .center_plan import ARMS,NOMINEE
from .witness import NAMES as INNOVATION
from .evaluate import await_fit
from .graph import Forward
from .metrics import loss,units
from .inference import aggregate,panel_risks,design,comparison
from .reduce import CHECKS,reference
from .span_score import rows
from .release import H

NEW=INNOVATION+ARMS
CHECK=("RelayPlain","NoProduct")
METHODS=p.ALL+NEW
ENDPOINTS=("main","far","d4","d8")
BASELINE=p.BENCHMARKS+("DeepONet","DeepOdd")
RECORD="b3380883ced76676b2f4c5c5c70194c838178b92a489c39612b399ffca4d60f5"
assert len(METHODS)==len(set(METHODS))==70


def packets(src,panel,device):
    x,t,sig=bundle(src,panel)
    groups=list(machine_batches(x,t,panel,indices=MAIN,limit=10**6))
    assert len(groups)==1 and np.array_equal(groups[0][0],MAIN)
    a,b,c=groups[0][1:]
    assert b.all() and not c.any() and a.shape==(len(MAIN)*len(x),84)
    return tuple(torch.as_tensor(q,device=device)for q in (a,b,c)),sig


@torch.no_grad()
def lane(dest,i,previous,src,base,witness,center,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(previous/f"lane{i}.log",i,timeout=27000)
    packed={k:packets(src,k,device) for k in p.NAMES}
    for m in CHECK+NEW:
        home=base if m in CHECK else witness if m in INNOVATION else center
        h=stamp(home/"models"/f"{m}_{i}.pt")
        for tick in p.MILESTONES:
            q=dest/str(i)/(tick+m+".npz")
            f=q.with_suffix(".json")
            src_ids={k:packed[k][1]for k in p.NAMES}
            if f.exists():
                z=get(f)
                assert z["inputs"]==src_ids and z["weights"]==h and z["data"]==stamp(q)
                continue
            net=restored(home,m,i,tick,device)
            fn=Forward(net,False)
            arrays={}
            costs={}
            for k in p.NAMES:
                start=clock(device)
                y,_=fn.run(*packed[k][0])
                costs[k]=clock(device)-start
                arrays[k]=y.cpu().numpy().reshape(len(MAIN),-1,16)
            d=pack(q,**arrays)
            put(f,dict(inputs=src_ids,weights=h,seconds=costs,data=d,method=m,slot=i,tick=tick))
            del fn,net
        print("predicted",i,m,flush=True)
    print("end",i,flush=True)


def groups():
    out=[list(range(len(MAIN)))]
    out.extend([j for j,r in enumerate(MAIN)if p.CELLS[r][0].gap==gap]for gap in (14,4,8))
    assert [len(x)for x in out]==[12,4,4,4]
    return out


def reduce_y(y,idx,out,count):
    err=loss(out-y)
    total=units(err,idx,count)
    return np.stack([total[js].sum(0)for js in groups()])


def collect(pred,ans,archive,tick):
    assert stamp(archive/"record.json")==RECORD
    record=get(archive/"record.json")
    assert record["seal"]==H
    totals={}
    target={}
    truth={}
    saved={}
    proofs={}
    for k in p.NAMES:
        path="paired/"+tick+"/"+k+".npz"
        old=load(archive/path,record["files"][path])
        y,idx,ref=reference(ans,k)
        ids=[CHECKS.index(name)for name in ENDPOINTS]
        totals[k]=old["unit"][:,:,ids]
        target[k]=old["unit_ref"][ids]
        truth[k]=y,idx[:,1]
        np.testing.assert_allclose(reduce_y(y,idx[:,1],np.zeros((len(MAIN),len(y),16)),SIZES[k]),
                                   target[k],rtol=1.e-11,atol=1.e-13)
        saved[k]=np.empty((8,len(NEW)+len(CHECK),*target[k].shape),float)
        proofs[k]=ref
    for i in range(8):
        for j,m in enumerate(CHECK+NEW):
            f=pred/str(i)/(tick+m+".json")
            s=get(f)
            assert s["slot"]==i and s["method"]==m and s["tick"]==tick
            data=load(f.with_suffix(".npz"),s["data"])
            assert set(data)==set(p.NAMES)
            for k in p.NAMES:
                y,idx=truth[k]
                assert data[k].shape==(len(MAIN),len(y),16)and np.isfinite(data[k]).all()
                saved[k][i,j]=reduce_y(y,idx,data[k],SIZES[k])
            proofs[f"{i}/{m}"]=stamp(f)
    checks=[]
    for k in p.NAMES:
        for j,m in enumerate(CHECK):
            x=totals[k][:,p.ALL.index(m)]
            z=saved[k][:,j]
            # Hardware and CUDA graph batch boundaries need not be bitwise identical.
            diff=np.max(np.abs((z-x).sum(2)/target[k].sum(1)))
            assert diff<1.e-5,(k,m,diff)
            checks.append(dict(panel=k,method=m,tick=tick,max_abs_risk_delta=diff))
        totals[k]=np.concatenate([totals[k],saved[k][:,len(CHECK):]],1)
    return totals,target,checks,proofs


def describe(a,b,tick,plan):
    scores=[]
    changes=[]
    for j,tag in enumerate(ENDPOINTS):
        small=[panel_risks(plan,k,a[k][:,:,j],b[k][j])for k in p.NAMES]
        v=np.stack(small)
        assert np.isfinite(v).all()
        for panel,x in zip(p.NAMES+("Macro",),small+[aggregate(v)]):
            for i,m in enumerate(METHODS):
                q=x[0,i]
                scores.append(dict(tick=tick,subset=tag,panel=panel,method=m,
                    spatial=q[0],full=q[1],rank=int((x[0,:,0]<q[0]).sum())+1,
                    **{str(n):d for n,d in zip(p.SEEDS,x[1:9,i,0])}))
        for m in (p.NOMINEE,"Witness",NOMINEE,"NoProductFocus","FlowFocus","RelayFocus"):
            groups={"Readers20":BASELINE,"FullSet":tuple(k for k in METHODS if k!=m),
                    "Original48":tuple(k for k in p.ALL if k!=m)}
            for k in ("DeepONet","DeepOdd","NoProduct","Flow","RelayPlain","Partition","NoProductFocus"):
                if k!=m:groups[k]=(k,)
            for name,comp in groups.items():
                z=comparison(v,METHODS,m,comp,"spatial")
                changes.append(dict(tick=tick,subset=tag,method=m,reference=name,
                                    gain_pc=z["point"],lo_pc=z["lo"],hi_pc=z["hi"],wins=z["positive"],
                                    spatial=z["left"],rival=z["right"],best="|".join(z["winners"])))
        del v,small
    return scores,changes


def report(out,pred,ans,archive):
    scores=[]
    changes=[]
    checks=[]
    proofs={}
    for tick in p.MILESTONES:
        a,b,q,r=collect(pred,ans,archive,tick)
        checks.extend(q)
        proofs[tick]=r
        u,v=describe(a,b,tick,design())
        scores.extend(u)
        changes.extend(v)
        print("done",tick,flush=True)
    files={}
    for n,z in (("scores",scores),("contrasts",changes),("checks",checks)):
        f=out/(n+".csv")
        rows(f,z)
        files[n]=stamp(f)
    put(out/"analysis.json",dict(retrospective=True,signature=H,record=RECORD,inputs=proofs,tables=files))
    print("checked",max(v["max_abs_risk_delta"]for v in checks),flush=True)


if __name__=="__main__":
    if sys.argv[2]=="report":report(Path(sys.argv[1]),*map(Path,sys.argv[3:]))
    else:lane(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
