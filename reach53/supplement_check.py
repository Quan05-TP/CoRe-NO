"""Seal and score extra controls separately from the original manifest."""
from pathlib import Path
import sys
import numpy as np

from . import protocol as p
from .auxiliary import READOUT,CHOOSER
from .archive import stamp,get,put
from .schedule import search_schedule,label,validate_record,seal_search
from .audit import same,protocol_digest
from .policy_fit import POLICY_LR,POLICY_STEPS,POLICY_TIME
from .predict import verified
from .catalogue import expected,SIZES
from .reduce import (CHECKS,per_unit,loss,units,exact_actions,
                     reference,committed,read,save)
from .inference import comparison,criterion,design,panel_risks,aggregate
from .tables import safe,export,summaries,contrasts,flat
from .metrics import METRICS

READERS=p.ALL+READOUT
ACTIONS=p.POLICIES+CHOOSER


def seal(dest,primary,signature,extra,design_folder):
    assert stamp(primary)==signature
    base=get(primary)
    assert base["protocol"]==protocol_digest()
    rates=seal_search(extra,READOUT,save=False)
    assert rates==get(extra/"rates.json")
    logs={}
    models={}
    files={}
    for i,agenda in enumerate(search_schedule(READOUT)):
        finished=get(extra/"search"/f"finished{i}.json")
        assert finished==dict(slot=i,count=len(agenda))
        for m,r,lr in agenda:
            f=extra/"search"/(label(m,r,lr)+".json")
            row=get(f)
            assert row["training"]==base["tuning"]["training"]
            assert row["validation"]==base["tuning"]["validation"]
            assert row["stats"]["draw"]==base["tuning"]["draws"][str(r)]
            logs[f.stem]=stamp(f)
    for slot,seed in enumerate(p.SEEDS):
        for m in READOUT:
            f=extra/"models"/f"{m}_{slot}.json"
            row=get(f)
            assert row["training"]==base["fits"]["training"]
            assert row["stats"]["draw"]==base["fits"]["draws"][str(seed)]
            validate_record(row,m,seed,rates[m]["lr"],135.,16384)
            assert row["file"]==stamp(f.with_suffix(".pt"))
            models[f.stem]=dict(meta=stamp(f),file=row["file"])
        for tick in p.MILESTONES:
            tag=f"{p.NOMINEE}_{tick}"
            orig=design_folder/tag/f"source{slot}.json"
            assert stamp(orig)==base["policies"]["banks"][tag+"/"+orig.stem]
            source=get(extra/tag/orig.name)
            assert source["input"]==stamp(orig)and get(orig)["train"]==source["bank"]
            controls={}
            for k in CHOOSER:
                f=extra/tag/f"{k}{slot}.json"
                q=get(f)
                validate_record(q,k,seed+30000,POLICY_LR,POLICY_TIME,POLICY_STEPS)
                assert q["stats"]["draw"]==base["policies"]["draws"][str(seed)]
                assert q["bank"]==source["bank"]and q["file"]==stamp(f.with_suffix(".pt"))
                controls[k]=q["file"]
                models[tag+"/"+f.stem]=dict(meta=stamp(f),file=q["file"])
            for panel in p.NAMES:
                for m in READOUT+("order",):
                    f=extra/panel/f"{m}_{slot}_{tick}.json"
                    q=get(f)
                    assert q["source"]==base["predictions"]["inputs"][panel]
                    if m=="order":
                        assert q["weights"]==controls and q["policies"]==list(CHOOSER)
                        key,shape="actions",(len(CHOOSER),6,expected(panel))
                    else:
                        assert q["weights"]==models[f"{m}_{slot}"]["file"]
                        key,shape="pred",(len(p.CELLS),expected(panel),16)
                    item=q["values"][key]
                    assert item["file"]==f.stem+"_"+key+".npy"
                    a=verified(f.parent,item)
                    assert a.shape==shape and np.isfinite(a).all()
                    if m=="order":assert a.dtype==np.uint8 and a.max()<45
                    else:assert a.dtype==np.float32
                    files[panel+"/"+f.name]=stamp(f)
    assert (len(logs),len(models),len(files))==(12,80,288)
    put(dest,dict(primary=signature,search=logs,rates=rates,models=models,
                  predictions=dict(files=files,inputs=base["predictions"]["inputs"])))
    print("auxiliary seal",stamp(dest),flush=True)


def combine(y,idx,panel,readers,order,paid):
    count=SIZES[panel]
    groups=p.groups()
    target=loss(y)
    keep=(target[:,1]>0.)&(target[:,0]>=.1*target[:,1])
    keys=list(groups)
    assert keys[:3]==["main","far","shift"]
    q=[]
    for m in READOUT:
        v=loss(readers[m]-y)
        q.append(per_unit(v,idx[:,1],groups,count,keep))
    cash=exact_actions(y,paid)
    out=[]
    for act in order:
        v=cash[np.arange(6)[:,None],act,np.arange(len(y))[None]]
        out.append(units(v,idx[:,1],count))
    return dict(unit=np.stack(q),action=np.stack(out))


def reduce(folder,slot,primary,supp,signature,extra,active,labels):
    assert stamp(supp)==signature
    aux=get(supp)
    assert stamp(primary)==aux["primary"]
    base=get(primary)
    for panel in p.NAMES:
        y,idx,ref=reference(labels,panel)
        for tick in p.MILESTONES:
            key=f"_{slot}_{tick}.json"
            vals={m:committed(extra/panel/(m+key),aux,panel,["pred"])[0]for m in READOUT}
            order,=committed(extra/panel/("order"+key),aux,panel,["actions"])
            cache,=committed(active/panel/("pay_"+p.NOMINEE+key),base,panel,["table"])
            out=combine(y,idx,panel,vals,order,cache)
            f=folder/panel/f"{slot}_{tick}.npz"
            save(f,out,signature,ref)
            print("supplement",panel,tick,slot,flush=True)


def compare_supplement(x,models,nominee,others,extra):
    compare={}
    for name,pool in [("original",others),("augmented",others+extra)]+[(m,(m,))for m in extra]:
        compare[name]={q:comparison(x,models,nominee,pool,q)for q in METRICS}
    out={nominee:compare}
    if models==READERS:
        out["PatchTeacher"]={"PatchDirect":{q:comparison(x,models,"PatchTeacher",("PatchDirect",),q)
                                           for q in METRICS}}
    return dict(scores=summaries(x,models),comparisons=out)


def tables(dest,root,extra,primary,signature):
    plan=design()
    results={}
    for tick in p.MILESTONES:
        items={k:[]for k in ("main","far","shift","paired")}
        for panel in p.NAMES:
            s=[]
            t=[]
            for slot in range(len(p.SEEDS)):
                f=Path(panel)/f"{slot}_{tick}.npz"
                a,b=root/f,extra/f
                assert get(a.with_suffix(".json"))["reference"]==get(b.with_suffix(".json"))["reference"]
                s.append(read(a,primary))
                t.append(read(b,signature))
            for key in ("main","far","shift"):
                j=CHECKS.index(key)
                x=np.stack([np.concatenate((a["unit"][:,j],b["unit"][:,j]))for a,b in zip(s,t)])
                y=s[0]["unit_ref"][j]
                items[key].append(panel_risks(plan,panel,x,y))
            v=np.stack([np.concatenate((a["action"][0,0,:len(p.POLICIES)],b["action"])).sum(1)
                        for a,b in zip(s,t)])
            items["paired"].append(panel_risks(plan,panel,v,s[0]["action_ref"].sum(0)))
        reports={}
        for key in ("main","far","shift"):
            reports[key]=compare_supplement(np.stack(items[key]),READERS,p.NOMINEE,p.OTHERS,READOUT)
        out=tuple(x for x in p.POLICIES if x!=p.DECISION)
        reports["paired"]=compare_supplement(np.stack(items["paired"]),ACTIONS,p.DECISION,out,CHOOSER)
        results[tick]=reports
        export(dest/tick/"risks.csv",("endpoint","panel","model",*METRICS),flat(reports))
        export(dest/tick/"contrasts.csv",("endpoint","nominee","reference","metric","panel",
               "loss","rival","gain_pc","lo_pc","hi_pc","wins","undefined","winners",*p.SEEDS),
               contrasts(reports))
    put(dest/"additional.json",safe(dict(primary=primary,supplement=signature,results=results)))
    print("tables",stamp(dest/"additional.json"),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    task=sys.argv[1]
    args=sys.argv[2:]
    if task=="seal":seal(Path(args[0]),Path(args[1]),args[2],*map(Path,args[3:]))
    elif task=="reduce":reduce(Path(args[0]),int(args[1]),Path(args[2]),Path(args[3]),
                               args[4],*map(Path,args[5:]))
    elif task=="tables":tables(*map(Path,args[:3]),*args[3:])
    else:raise ValueError(task)
