"""Check a sealed inventory and score per trajectory and parameter group."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from . import query, stats, distribution, posterior
from evolve import panel
from latent import diagnostics


POST = tuple("Post"+a for a in posterior.ARMS)
NETWORK = query.PRIMARY + query.PAIRED
BASES = query.HISTORY + query.physics.ARMS + ("Hold",) + NETWORK
ALL = query.ALL+POST+tuple(a+"Updated" for a in POST)
SLOTS=tuple(range(8))


def receipt(base,task,slot,folder="pred"):
    path=base/folder/f"{task}.{slot}.npz"
    obj=json.loads(path.with_suffix(".json").read_bytes())
    fold=task if task in panel.TASKS else "RB"
    if (obj["sha"]!=panel.sha(path) or obj["task"]!=task or obj["fold"]!=fold or
        obj["slot"]!=slot or obj["pin"]!=panel.sha(base/"public"/(task+".test.npz"))):
        raise ValueError(path)
    return path,obj


def seal(base):
    pins={}
    for t in query.TASKS:
        for side,slots in (("pred",SLOTS+("cpu",)),("postpred",SLOTS)):
            for s in slots:
                p,obj=receipt(base,t,s,side)
                pins[side+"/"+p.name]=[obj["sha"],panel.sha(p.with_suffix(".json"))]
    for folder,n in (("models",288),("paired",216),("post",144)):
        if len(list((base/folder).glob("*.json")))!=n:
            raise ValueError(folder)
    path=base/"sealed.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(pins,f,indent=2,sort_keys=True)
    if json.loads(path.read_bytes())!=pins:
        raise ValueError("changed seal")
    return panel.sha(path)


def load(base,t):
    rows,records={},[]
    for side in ("pred","postpred"):
        for s in SLOTS:
            p,m=receipt(base,t,s,side)
            with np.load(p) as z:
                for key in z.files:
                    rows.setdefault(key,[]).append(z[key])
            for key,item in m["weights"].items():
                if t in panel.TASKS:
                    records.append(dict(task=t,name=key,**item))
    pred = {k:np.stack(v) for k,v in rows.items()}
    with np.load(receipt(base,t,"cpu")[0]) as z:
        for name in z.files:
            pred[name]=np.broadcast_to(z[name],(8,)+z[name].shape)
    if set(k for k in pred if not k.endswith(("_p","_w")))!=set(ALL):
        raise ValueError("prediction inventory")
    for name in ("NewBranch","PlusBranch","NewNoProbe","PlusNoProbe"):
        for suff in ("Initial","Updated"):
            w=pred[name+suff+"_w"]
            b=pred[name+suff+"_p"]
            np.testing.assert_allclose(pred[name+suff],(b*w[...,None,None]).sum(2),atol=1e-10)
        for kind in ("_w","_p"):
            pred[name+kind]=np.stack([pred[name+("Updated" if
                receipt(base,t,s)[1]["weights"][name]["selected_step"] else "Initial")+kind][s] for s in SLOTS])
    return pred,records


def table(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def comparisons(a):
    union=[k for k in BASES if k!=a]
    choices={"Trace":["Trace"],"previous":list(query.HISTORY),"union":union,"full":union+[k for k in POST if k!=a]}
    if a in query.HISTORY:
        choices["previous"].remove(a)
    if a.startswith(("New","Plus")):
        prefix="New" if a.startswith("New") else "Plus"
        choices.update(matched=[prefix+b for b in query.common.CONTROLS],
                       point=[prefix+"Point"],probe=[prefix+"NoProbe"])
    if a.startswith("Post"):
        choices.update(initial=["Physics"],matched=[k for k in POST if k.startswith("PostSame")],
                       features=["PostUniformEvidence","PostRiskOnly"])
    if a=="Physics":
        choices["shrinkage"]=["PhysBase","PhysPlain"]
    return choices


def score(base,out,pin):
    if seal(base)!=pin:
        raise ValueError("missing trusted seal")
    out.mkdir(parents=True,exist_ok=False)
    errors,contrasts,dist,ledger,ids=[],[],[],[],[]
    for t in query.TASKS:
        pred,compute=load(base,t)
        ledger.extend(compute)
        raw=base/"labels"/(t+".test.npz")
        source=json.loads((base/"labels"/(t+".source.json")).read_bytes())
        if source["splits"]["test"]["sha256"]!=panel.sha(raw):
            raise ValueError(t)
        with np.load(raw) as z,np.load(base/"public"/raw.name) as q:
            if not np.array_equal(z["x"][:,:,panel.MASK],q["readings"]):
                raise ValueError("different query")
            y=z["y"].astype(float)
            groups=z["group"].tolist()
        ids.extend(dict(task=t,group=g,raw_sha256=source["splits"]["test"]["ranges"][g]) for g in groups)
        motion=y[:,1]-y[:,0]
        bymetric={"field":{},"change":{}}
        for arm in ALL:
            p=pred[arm]
            if p.shape!=(8,)+y.shape or not np.isfinite(p).all():
                raise ValueError(arm)
            diff=p-y
            field=np.sqrt(np.mean(diff**2,(2,3)))
            d=p[:,:,1]-p[:,:,0]
            delta=np.sqrt(np.mean((d-motion)**2,2))
            bymetric["field"][arm]=field
            bymetric["change"][arm]=delta
            errors.append(dict(task=t,arm=arm,field=field.mean(),change=delta.mean(),
                       core=np.sqrt(np.mean(diff.reshape(8,len(y),2,10,10)[:,:,:,2:8,2:8]**2,(2,3,4))).mean(),
                       **diagnostics._pooled(d,motion)))
        for name in ("NewBranch","PlusBranch","NewNoProbe","PlusNoProbe"):
            for suff in ("","Updated","Initial"):
                a=name+suff
                dist.append(dict(task=t,arm=a,**distribution.diagnostics(pred[a+"_p"],pred[a+"_w"],y)))
        for metric,vals in bymetric.items():
            for a in ("NewBranch","PlusBranch","Physics","PostPosterior"):
                for label,controls in comparisons(a).items():
                    r=stats.compare(t,groups,vals,a,controls)
                    contrasts.append(dict(task=t,metric=metric,primary=a,comparison=label,**r))
            for a in ("NewBranchUpdated","PlusBranchUpdated","PostPosteriorUpdated"):
                for ref in (["Trace","Physics"] if a.startswith("Post") else ["Trace"]):
                    contrasts.append(dict(task=t,metric=metric,primary=a,comparison=ref,
                        **stats.compare(t,groups,vals,a,[ref])))
        print("evaluated",t,len(groups),len(pred),flush=True)
    if len(ledger)!=1200 or len(ids)!=282 or len(set(r["raw_sha256"] for r in ids))!=282:
        raise ValueError((len(ledger),len(ids)))
    for k,v in dict(errors=errors,contrasts=contrasts,distribution=dist,compute=ledger,ids=ids).items():
        table(out/(k+".csv"),v)
    meta=dict(seal=pin,arms=ALL,trajectories=len(ids),
              code={k:panel.sha(p) for k,p in dict(score=__file__,stats=stats.__file__,distribution=distribution.__file__).items()},
              outputs={p.name:panel.sha(p) for p in out.glob("*.csv")})
    (out/"audit.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    print("complete",pin,flush=True)


if __name__=="__main__":
    if len(sys.argv)==2:
        print(seal(Path(sys.argv[1])))
    else:
        score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
