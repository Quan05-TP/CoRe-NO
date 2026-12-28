"""Reduce committed forecasts into paired, physical-unit error totals.

A separate process calls this module only after committing the prediction
digest. Neither training nor prediction imports the reference reader.
"""
from pathlib import Path
import sys
import numpy as np
from . import protocol as p
from .archive import get,load,stamp,pack,put
from .catalogue import SIZES,PITCHES,CODES,expected
from .geometry import ACTIVE,GAPS
from .measure import observe
from .predict import verified,MAIN,RISK
from .audit import protocol_digest
from .acquire import DETERMINISTIC
from .metrics import (loss,units,decompose,reliability,BANDS,RISK_FIELDS,
                      BINS,SELECT_FIELDS,RETAIN)

CHECKS=tuple(p.CHECKS)+("d4","d8","visible")
GAP_NAMES=("main",)+tuple("d"+str(g)for g in GAPS)
GAP_CELLS=(MAIN,)+tuple(tuple(j for j in MAIN if p.CELLS[j][0].gap==g)for g in GAPS)
ACTIVE_COMPARE=tuple(p.POLICIES)+("ReaderFixed","Hindsight")
MATCHED=[p.CELLS.index((layout,0,"clean"))for layout in ACTIVE]
assert set(MATCHED)<=set(MAIN)


def reference(folder,panel):
    r=get(folder/f"{panel}Output.json")
    assert r["file"]==panel+"Answers.npz" and r["records"]==expected(panel)
    assert r["source"]==stamp(folder/f"{panel}Sources.json")
    d=load(folder/r["file"],r["sha"])
    assert set(d)=={"y","index"}
    y,idx=d["y"].astype(float),d["index"].astype(np.int64)
    assert np.isfinite(y).all()and y.shape==(expected(panel),16)
    assert idx.shape==(len(y),5)and len(np.unique(idx,axis=0))==len(y)
    assert (idx[:,0]==CODES[panel]).all()
    assert np.array_equal(np.unique(idx[:,1]),np.arange(SIZES[panel]))
    assert tuple(np.unique(idx[:,2]))==PITCHES[panel]
    return y,idx,r["sha"]


def committed(path,seal,panel,keys):
    f=path.parent.name+"/"+path.name
    assert path.parent.name==panel and seal["predictions"]["files"][f]==stamp(path)
    meta=get(path)
    assert meta["source"]==seal["predictions"]["inputs"][panel]
    return [verified(path.parent,meta["values"][k])for k in keys]


def per_unit(errors,idx,groups,count,contrast):
    # Dotting sums separately over cells and units is exact for our
    # pooled estimand because every row is present in every cell.
    u=units(errors,idx,count)
    totals=[u[v].sum(0)for v in groups.values()]
    totals.append(units(errors[MAIN,:].sum(0)*contrast[:,None],idx,count))
    return np.stack(totals)


def split_by_pitch(errors,pitches,levels):
    v=np.stack([errors[list(js)].sum(0) for js in GAP_CELLS])
    return np.stack([v[:,pitches==pitch].sum(1)for pitch in levels],axis=1)


def summarize(y,idx,panel,predictions):
    """A single seed and clock. Every numerical control is broadcast identically."""
    count=SIZES[panel]
    levels=PITCHES[panel]
    g=p.groups()
    g.update(d4=list(GAP_CELLS[1]),d8=list(GAP_CELLS[2]))
    assert tuple(g)==CHECKS[:-1]
    true=loss(y)
    keep=(true[:,1]>0.)&(true[:,0]>=.1*true[:,1])
    ref=np.broadcast_to(true,(len(p.CELLS),len(y),3))
    def simple(v):
        return (per_unit(v,idx[:,1],g,count,keep),
                split_by_pitch(v,idx[:,2],levels),v.sum(1))
    unit,pitch,cell=simple(ref)
    scores=[]
    bypitch=[]
    bycell=[]
    terms=[]
    for name in p.ALL:
        prediction=predictions[name]
        assert prediction.shape==(len(p.CELLS),len(y),16)
        values=loss(prediction-y)
        a,b,c=simple(values)
        scores.append(a)
        bypitch.append(b)
        bycell.append(c)
        v=decompose(y,prediction[list(MAIN)])
        m=v.sum(1)
        terms.append(np.stack([m[[MAIN.index(i)for i in js]].sum(0)for js in GAP_CELLS]))
    all_units=np.stack(scores)
    np.testing.assert_array_equal(all_units[p.ALL.index("Zero")],unit)
    return dict(unit_ref=unit,unit=all_units,pitch_ref=pitch,pitch=np.stack(bypitch),
                cell_ref=cell,cell=np.stack(bycell),moments=np.stack(terms),
                counts=np.array([len(y),keep.sum(),(true[:,0]==0.).sum(),(true[:,1]==0.).sum()]))


def calibration(y,predictions,risks):
    # The norm of each projection is the final column in decompose.
    tables=[]
    for method in RISK:
        v=decompose(y,predictions[method][list(MAIN)])
        r=risks[method].astype(float)
        row=[]
        for js in GAP_CELLS:
            cells=[MAIN.index(j)for j in js]
            for band in range(len(BANDS)):
                s=v[cells,:,band,4]
                e=v[cells,:,band,3]
                info=r[cells,:,band,:]
                row.append(reliability(s,e,info))
        tables.extend(row)
    def block(i,*shape):
        arr=np.stack([q[i]for q in tables]).reshape(len(RISK),len(GAP_CELLS),len(BANDS),*shape)
        assert not np.isinf(arr).any()
        return arr
    return dict(reliability=block(0,len(RISK_FIELDS)),bins=block(1,BINS,4),
                selective=block(2,len(RETAIN),len(SELECT_FIELDS)))


def exact_actions(y,table):
    # Mixed loss per action before either minimization or marginalization.
    assert table.shape==(len(ACTIVE),45,len(y),16)
    return np.stack([loss(v-y)for v in table])


def price(costs,order,matched,idx,count):
    n=len(idx)
    where=np.arange(n)
    values=[]
    for k in ACTIVE_COMPARE:
        if k=="Uniform":v=costs.mean(1)
        elif k=="Hindsight":v=costs.min(1)
        else:
            act=matched[DETERMINISTIC.index("Fixed")] if k=="ReaderFixed"else order[DETERMINISTIC.index(k)]
            assert act.shape==(len(ACTIVE),n)
            v=costs[np.arange(len(ACTIVE))[:,None],act,where[None]]
        values.append(units(v,idx,count))
    return np.stack(values)


def action_summary(y,idx,panel,predictions,policies,paid):
    count=SIZES[panel]
    ref=units(np.broadcast_to(loss(y),(len(ACTIVE),len(y),3)),idx[:,1],count)
    out=[]
    hist=[]
    for reader in p.READERS:
        arr=paid[reader]
        expected_zero=predictions[reader][MATCHED]
        scale=np.max(abs(expected_zero),axis=-1,keepdims=True).clip(min=1.e-12)
        error=float(np.max(abs(arr[:,0]-expected_zero)/scale))
        # The same row can be in a differently sized final GPU microbatch.
        # Compare absolute as well as relative error for near-zero increments.
        if error>2.e-3 and not np.allclose(arr[:,0],expected_zero,atol=1.e-9,rtol=1.e-4):
            raise ValueError(("action zero is not the original layout",panel,reader,error))
        costs=exact_actions(y,arr)
        out.append(np.stack([price(costs,policies[m],policies[reader],idx[:,1],count)for m in p.READERS]))
        hist.append(np.stack([[np.bincount(c,minlength=45)for c in row]for row in policies[reader]]))
    return dict(action_ref=ref,action=np.stack(out),histogram=np.stack(hist))


def panel_data(panel,slot,tick,y,idx,seal,nominal,active,static):
    pred={}
    risk={}
    for m in p.NEURAL:
        keys=["pred"]+(["risks"]if m in RISK else [])
        f=nominal/panel/f"{m}_{slot}_{tick}.json"
        values=committed(f,seal,panel,keys)
        pred[m]=values[0]
        if m in RISK:risk[m]=values[1]
    cpu=committed(static/panel/"classical.json",seal,panel,p.KINDS)
    pred.update(zip(p.KINDS,cpu))
    legacy,=committed(static/panel/f"legacy_{slot}_{tick}.json",seal,panel,["pred"])
    data=summarize(y,idx,panel,pred)
    data["legacy"]=units(loss(legacy-y),idx[:,1],SIZES[panel])
    data.update(calibration(y,pred,risk))
    orders={}
    values={}
    for reader in p.READERS:
        key=f"{reader}_{slot}_{tick}.json"
        orders[reader],=committed(active/panel/("order_"+key),seal,panel,["actions"])
        values[reader],=committed(active/panel/("pay_"+key),seal,panel,["table"])
    data.update(action_summary(y,idx,panel,pred,orders,values))
    return data


def save(path,data,seal,reference):
    # Undefined ratios and correlations have an explicit, separate mask.
    save={}
    for name,x in data.items():
        if np.isnan(x).any():
            assert name in ("reliability","selective")
            save[name+"_undefined"]=np.isnan(x)
        if np.isinf(x).any():raise ValueError(name)
        save[name]=np.nan_to_num(x)
    digest=pack(path,**save)
    put(path.with_suffix(".json"),dict(sha=digest,seal=seal,reference=reference))


def read(path,signature):
    d=get(path.with_suffix(".json"))
    assert d["seal"]==signature
    data=load(path,d["sha"])
    for k in list(data):
        if k.endswith("_undefined"):
            data[k[:-10]][data.pop(k)]=np.nan
    return data


def run(dest,slot,seal_path,signature,answers,nominal,active,static):
    import time
    assert stamp(seal_path)==signature
    seal=get(seal_path)
    assert seal["protocol"]==protocol_digest()
    assert len(seal["predictions"]["files"])==4518
    for panel in p.NAMES:
        y,idx,ref=reference(answers,panel)
        for tick in p.MILESTONES:
            start=time.monotonic()
            out=dest/panel/f"{slot}_{tick}.npz"
            if not out.with_suffix(".json").exists():
                scores=panel_data(panel,slot,tick,y,idx,seal,nominal,active,static)
                save(out,scores,signature,ref)
            assert get(out.with_suffix(".json"))["reference"]==ref
            read(out,signature)
            print("reduced",slot,panel,tick,round(time.monotonic()-start,2),flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks require assertions enabled")
    run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],*map(Path,sys.argv[5:]))
