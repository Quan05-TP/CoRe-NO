"""Report the complete comparison. Run on reduced records with their seal."""
from pathlib import Path
import io
import json
import csv
import sys
import time
import math
import numpy as np

from . import protocol as p
from .archive import get,stamp,put,write,pack
from .reduce import (read,CHECKS,ACTIVE_COMPARE,GAP_NAMES,DETERMINISTIC,
                     PITCHES,ACTIVE,MAIN,RISK,BINS)
from .metrics import (ratios,METRICS,BANDS,COMPONENTS,MOMENTS,align,
                      RISK_FIELDS,SELECT_FIELDS)
from .inference import design,aggregate,panel_risks,report,criterion,ci


def export(f,header,rows):
    buf=io.StringIO(newline="")
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        if len(row)!=len(header):raise ValueError((header,len(row)))
        writer.writerow([display(z)for z in row])
    write(f,buf.getvalue().encode())


def display(x):
    if isinstance(x,(float,np.floating)):
        return format(float(x),".12g") if math.isfinite(x)else ""
    return x


def safe(x):
    if isinstance(x,(float,np.floating)):
        return float(x)if np.isfinite(x)else None
    if isinstance(x,np.ndarray):return safe(x.tolist())
    if isinstance(x,(list,tuple)):return [safe(q)for q in x]
    if isinstance(x,dict):return {k:safe(v)for k,v in x.items()}
    if isinstance(x,np.integer):return int(x)
    return x


def average(x,axis=0):
    good=np.isfinite(x)
    return ratios(np.where(good,x,0.).sum(axis),good.sum(axis))


def collect(root,signature,tick):
    results={}
    for panel in p.NAMES:
        items=[]
        refs=set()
        for slot in range(len(p.SEEDS)):
            f=root/panel/f"{slot}_{tick}.npz"
            d=read(f,signature)
            refs.add(get(f.with_suffix(".json"))["reference"])
            items.append(d)
        assert len(refs)==1
        out={}
        for k in items[0]:
            x=np.stack([v[k]for v in items])
            if k in ("counts","unit_ref","action_ref","pitch_ref","cell_ref"):
                assert np.all(x==x[0])
                x=x[0]
            out[k]=x
        results[panel]=out
    return results


def arrays(data,check=None,active=None):
    assert (check is None)!=(active is None)
    for panel in p.NAMES:
        v=data[panel]
        if active is None:
            j=CHECKS.index(check)
            a=v["unit"][:,:,j]
            b=v["unit_ref"][j]
        else:
            i,j=map(p.READERS.index,active)
            a=v["action"][:,i,j].sum(axis=2)
            b=v["action_ref"].sum(0)
        yield panel,a,b


def summaries(x,models):
    """List all point estimates. Average over seeds before ranking."""
    point=np.concatenate([x[:,0],aggregate(x[:,0])[None]],axis=0)
    panels=p.NAMES+("Macro",)
    return {panel:{m:q.tolist()for m,q in zip(models,y)}for panel,y in zip(panels,point)}


def union(data,key,plan,active=None,short=False):
    z=arrays(data,key,active)
    x=np.stack([panel_risks(plan,n,a,b)for n,a,b in z])
    if active is not None:
        models=ACTIVE_COMPARE
        focuses=(p.DECISION,)
    else:
        models=p.ALL
        focuses=(p.NOMINEE,p.CHALLENGER)
    comparisons={k:report(x,models,k,active is not None,short=short)for k in focuses}
    return dict(scores=summaries(x,models),comparisons=comparisons)


def save_units(folder,tick,items):
    for panel,v in items.items():
        q={k:v[k]for k in ("unit_ref","unit","action_ref","action","counts","legacy")}
        pack(folder/tick/(panel+".npz"),**q)


def cell_table(data):
    for name,d in data.items():
        # Include all lags, long and cross even when not a named contrast.
        q=ratios(d["cell"].mean(0),d["cell_ref"])
        for j,cell in enumerate(p.CELLS):
            desc=p.descriptor(*cell)
            for m,v in zip(p.ALL,q[:,j]):
                yield (name,j,*desc,m,*v)


def pitch_table(data):
    for name,d in data.items():
        r=ratios(d["pitch"].mean(0),d["pitch_ref"])
        for h,group in enumerate(GAP_NAMES):
            for i,level in enumerate(PITCHES[name]):
                for m,v in zip(p.ALL,r[:,h,i]):
                    yield (name,group,level,m,*v)


def historical(data):
    for name,d in data.items():
        denom=d["unit_ref"][CHECKS.index("cross")].sum(0)
        old=d["legacy"].sum(1)
        fresh=d["unit"][:,:,CHECKS.index("cross")].sum(2)
        for j,seed in enumerate(p.SEEDS):
            yield (name,seed,"HistoricalLift",*ratios(old[j],denom))
            for m in ("Lift","RelayPlain","Resolve"):
                yield (name,seed,m,*ratios(fresh[j,p.ALL.index(m)],denom))


def spatial_table(data,keys):
    for name,d in data.items():
        # Report pooled moments and oracle, not a fitted new predictor.
        s=d["moments"].mean(0)
        r=align(s)
        for i,group in enumerate(GAP_NAMES):
            for j,mode in enumerate(COMPONENTS):
                for k,m in enumerate(p.ALL):
                    yield (name,group,mode,m,*s[k,i,j],*(r[a][k,i,j]for a in keys))


def confidence_rows(data,key):
    for name,d in data.items():
        vals=d[key]
        for i,m in enumerate(RISK):
            for j,group in enumerate(GAP_NAMES):
                for k,mode in enumerate(BANDS):
                    prefix=(name,m,group,mode)
                    for seed,array in zip(p.SEEDS,vals[:,i,j,k]):
                        if key=="reliability":yield (*prefix,seed,*array)
                        else:
                            for h,row in enumerate(array):
                                yield (*prefix,seed,h,*row)


def purchases(data):
    for n,d in data.items():
        h=d["histogram"].sum(0)
        for j,r in enumerate(p.READERS):
            for k,m in enumerate(DETERMINISTIC):
                for i,l in enumerate(ACTIVE):
                    a=h[j,k,i]
                    yield (n,r,m,l.gap,l.step,int(a.argmax()),float(a.max()/a.sum()),
                           int(np.count_nonzero(a)),*a)


def active_by_gap(data):
    for name,d in data.items():
        arr=d["action"].mean(0).sum(-2)
        ref=d["action_ref"].sum(-2)
        for i,r in enumerate(p.READERS):
            for j,c in enumerate(p.READERS):
                for k,m in enumerate(ACTIVE_COMPARE):
                    for l,layout in enumerate(ACTIVE):
                        yield (name,r,c,m,layout.gap,layout.step,*ratios(arr[i,j,k,l],ref[l]))


def diagnostics(folder,data):
    write_csv=lambda k,h,r:export(folder/(k+".csv"),h,r)
    write_csv("cell",("panel","cell","layout","gap","spacing","step","lag",
                      "condition","model",*METRICS),cell_table(data))
    write_csv("pitch",("panel","group","pitch","model",*METRICS),pitch_table(data))
    write_csv("legacy",("panel","seed","model",*METRICS),historical(data))
    keys=("reduction","cosine","amplitude","slope","corrected","gain_penalty","unaligned","risk")
    write_csv("modes",("panel","group","band","model",*MOMENTS,*keys),spatial_table(data,keys))
    h=("panel","model","group","band","seed")
    write_csv("reliability",(*h,*RISK_FIELDS),confidence_rows(data,"reliability"))
    write_csv("selective",(*h,"index",*SELECT_FIELDS),confidence_rows(data,"selective"))
    write_csv("bins",(*h,"bin","count","sum_prob","wins","covered"),confidence_rows(data,"bins"))
    write_csv("orders",("panel","selector_reader","policy","gap","step","mode","share","unique",
                        *["a"+str(i)for i in range(45)]),purchases(data))
    write_csv("swap",("panel","reader","selector_reader","policy","gap","step",*METRICS),
              active_by_gap(data))
    write_csv("counts",("panel","n","visible","constant","zero"),
              [(n,*v["counts"])for n,v in data.items()])


def flat(rows):
    for condition,item in rows.items():
        for panel,scores in item["scores"].items():
            for method,values in scores.items():
                yield (condition,panel,method,*values)


def contrasts(rows):
    for condition,item in rows.items():
        for focus,tags in item["comparisons"].items():
            for tag,metrics in tags.items():
                for key,report in metrics.items():
                    assert key==report["metric"]and focus==report["focus"]
                    yield (condition,focus,tag,key,"Macro",report["left"],report["right"],
                           report["point"],report["lo"],report["hi"],report["positive"],
                           report["undefined"]," ".join(report["winners"]),*report["seed"])
                    for j,name in enumerate(p.NAMES):
                        r=report["panel"][name]
                        yield (condition,focus,tag,key,name,report["panel_left"][j],
                               report["panel_right"][j],r["point"],r["lo"],r["hi"],
                               r["positive"],r["undefined"],report["winners"][j],*r["seed"])


def outcomes(rows):
    verdicts={}
    for focus in (p.NOMINEE,p.CHALLENGER,p.DECISION):
        labels=("main","far","shift")if focus!=p.DECISION else ("RelayPlain.RelayPlain",)
        result={}
        for k in labels:
            item=[rows[t][k]["comparisons"][focus]for t in p.MILESTONES]
            checks=("envelope","application","benchmarks","global_best")if focus!=p.DECISION else (
                    "envelope","fixed","uniform","original")
            result[k]={h:criterion(item[0][h],item[1][h])for h in checks}
        verdicts[focus]=result
    order=[]
    eligible=True
    for focus,items in ((p.NOMINEE,("main","far","shift")),(p.DECISION,("RelayPlain.RelayPlain",))):
        for k in items:
            passed=verdicts[focus][k]["envelope"]["passed"]
            order.append(dict(focus=focus,endpoint=k,eligible=eligible,passed=passed))
            eligible=eligible and passed
    return dict(protocol=verdicts,hierarchy=order)


def one(folder,root,tick,signature,plan,detail=True):
    d=collect(root,signature,tick)
    # All paired data retained for replication or alternative analyses.
    save_units(folder/"paired",tick,d)
    out=folder/tick
    if detail:diagnostics(out,d)
    rows={}
    for name in CHECKS:
        start=time.monotonic()
        rows[name]=union(d,name,plan,short=name not in ("main","far","shift"))
        print(tick,name,round(time.monotonic()-start,2),flush=True)
    for reader in p.READERS:
        for chooser in p.READERS:
            rows[reader+"."+chooser]=union(d,None,plan,(reader,chooser))
    export(out/"risks.csv",("endpoint","panel","model",*METRICS),flat(rows))
    header=("endpoint","nominee","reference","metric","panel","loss","rival",
            "gain_pc","lo_pc","hi_pc","wins","undefined","winners",*p.SEEDS)
    export(out/"contrasts.csv",header,contrasts(rows))
    put(out/"comparison.json",safe(rows))
    return rows


def complete(folder,root,signature):
    plan=design()
    rows={t:one(folder,root,t,signature,plan)for t in p.MILESTONES}
    results=outcomes(rows)
    put(folder/"verdict.json",safe(results))
    files={k.relative_to(folder).as_posix():stamp(k)for k in sorted(folder.rglob("*"))
           if k.is_file()and k!=folder/"record.json"and k.suffix in (".npz",".csv",".json")}
    put(folder/"record.json",dict(seal=signature,seed=p.RESAMPLE,draws=p.REPLICATES,files=files))
    print("summary",stamp(folder/"record.json"),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks require assertions enabled")
    complete(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
