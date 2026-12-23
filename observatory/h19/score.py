"""Offline matched-budget analysis with a publishable risk replay."""
from pathlib import Path
import sys,json
import numpy as np
from observatory.h15.score import csvfile,flatten
from observatory.h15.ranges import sha,write
from observatory.h15 import resample as R
from . import matrix as B,seal,outcomes as O,tournament as T,assess

def computers(root):
    data=dict(training=[],pilot=[],analytic=[])
    for (stage,key),v in seal.inventory().items():
        p=seal.doc(root/f"pred/{stage}/{key}.json")
        if stage=="classical":
            data["analytic"].append({k:p[k]for k in ("mode","method","layout","seconds")})
            continue
        s=seal.doc(root/f"weights/{stage}/{key}.json")
        if stage=="policy":
            data["pilot"].append(dict(mode=s["mode"],slot=s["slot"],seed=s["seed"],
                proxies=sum(a["funding"]for a in s["records"].values()),
                survey=sum(a["survey"]for a in s["records"].values()),
                seconds=s["seconds"],inference=p["seconds"]))
            continue
        entry={k:s[k]for k in ("mode","stage","slot","layout","arm","seed","cap","funding",
               "chosen","steps","updates","dev","cal_seconds","peak","params","cal_n","aux")}
        times={a[0]:a[1]for a in s["checks"]}
        entry.update(training=sum(s["counts"]["fit"]),accepted=max(times.values()),
                     fixed_seconds=times[B.FIXED],chosen_time=times[s["chosen"]],
                     cost=p["seconds"],full_cost=p["full"])
        data["training"].append(entry)
    return data

def flatten_reports(dest,ranking,quality):
    def put(key,rows):
        if not rows:return
        keys=list(dict.fromkeys(k for r in rows for k in r))
        csvfile(dest/(key+".csv"),[{k:row.get(k)for k in keys}for row in rows])
    put("comparisons",[dict(test=k,race=r,**flatten(a))for k,v in ranking["tests"].items()
                          for r,a in v["comparisons"].items()])
    put("rankings",[dict(test=k,index=i+1,**flatten(a))for k,v in ranking["tests"].items()
                    for i,a in enumerate(v["full"])])
    put("macro",[dict(setting=k,race=r,**flatten(a))for k,v in ranking["macro"].items()
                          for r,a in v.items()])
    for field in ("signal","value"):
        put(field,[dict(mode=k,panel=panel,method=arm,**flatten(result[field]))
              for k,v in quality.items()for panel,rows in v["methods"].items()
              for arm,result in rows.items()if result[field]is not None])
    for name in ("bins","thresholds"):
        put(name,[dict(mode=k,panel=panel,method=arm,**value)
              for k,v in quality.items()for panel,rows in v["methods"].items()
              for arm,result in rows.items()if result["value"]is not None for value in result["value"][name]])
    put("neighbors",[dict(mode=k,panel=panel,plan=name,**flatten(row))for k,v in quality.items()
              for panel,rows in v["details"].items()for name,row in rows["neighbors"].items()])
    put("acquisition",[dict(mode=k,panel=panel,**flatten(rows["action"]))for k,v in quality.items()
              for panel,rows in v["details"].items()])

def conditions(join,risks,primary):
    meta=T.metadata(join)
    rows=[]
    for mode,tab in risks.items():
        rivals=T.library(mode,primary)["all"][1]
        for panel in T.panels(mode):
            if panel not in T.TRANSFER:continue
            ix=O.split()[panel]
            col="shard" if panel in ("Pressure","Forced") else "unit"
            unique,ids=np.unique(meta[col][ix],return_inverse=True)
            single=min(rivals,key=lambda k:tab[k][:,ix].mean())
            for j in range(len(unique)):
                idx=ix[ids.ravel()==j]
                r={k:tab[k][:,idx].mean(1)for k in (primary,*rivals)}
                best=min(rivals,key=lambda k:r[k].mean())
                a=r[primary].mean()
                rows.append(dict(mode=mode,panel=panel,material=join["block"][idx[0]],group=j,
                    n=len(idx),rmse=float(a),hold=float(r["Hold"].mean()),
                    vs_hold=float(R.ratio(a,r["Hold"].mean())),opponent=single,
                    global_risk=float(r[single].mean()),vs_global=float(R.ratio(a,r[single].mean())),
                    group_best=best,local_risk=float(r[best].mean()),vs_local=float(R.ratio(a,r[best].mean())),
                    seeds=int((r[primary]<np.min([r[k] for k in rivals],axis=0)).sum())))
    return rows

def material(join,dest,reps=10000):
    primary=join["proof"]["primary"]
    risks={}
    quality={}
    for mode in B.REGIMES:
        table,diagnosis=assess.pool(join,mode)
        risks[mode]=table
        quality[mode]=diagnosis
        T.tensor(dest/"risk"/(mode+".npz"),table,T.metadata(join))
        print("evaluated",mode,len(table),flush=True)
    ranking=T.competition(risks,primary,T.metadata(join),reps)
    trace=assess.propagation(join,reps)
    for name in ("lag","depth","phase","scale"):csvfile(dest/(name+".csv"),trace.pop(name))
    if trace["scenarios"]:
        details=trace.pop("scenarios")
        keys=list(dict.fromkeys(k for t in details for k in t))
        csvfile(dest/"scenarios.csv",[{k:t.get(k,"")for k in keys}for t in details])
    csvfile(dest/"conditions.csv",conditions(join,risks,primary))
    write(dest/"propagation.json",trace)
    write(dest/"tournament.json",ranking)
    write(dest/"diagnostics.json",quality)
    flatten_reports(dest,ranking,quality)
    for k,v in ranking["tests"].items():
        t=v["comparisons"]["all"]
        print(k,t["opponent"],round(t["gain"],4),t["wins"],round(t["min_lower"],4),flush=True)
    return ranking

def transfer(risks,meta,reps):
    details={}
    for name,mode in zip(T.TRANSFER,("flow","flow","wave","wave","flow")):
        ids=O.split()[name]
        tab={}
        groups={}
        for arm in B.REF:
            for lay in ("",*B.PLANS):
                key=(lay+"/"if lay else "")+arm
                for kind in ("both","original",mode):
                    tab[kind+"/"+key]=risks[kind][key][:,ids]
                for k,a,b in (("expansion","both","original"),("omission","both",mode)):
                    groups[k+"/"+key]=(a+"/"+key,[b+"/"+key])
        output,_=T.contest(tab,groups,meta,name,reps)
        details[name]=output
    return details

def main(root,replay,pin,dest):
    cohort=O.load(root,replay,pin)
    print("Verified",pin,cohort["proof"]["primary"],flush=True)
    timing=computers(replay)
    for name,t in timing.items():csvfile(dest/(name+".csv"),t)
    stats=material(cohort,dest)
    from . import uncertainty as U
    from ..h15.ranges import npfile
    samples=U.runs(replay)
    npfile(dest/"stress.npz",trace=samples,methods=np.asarray(B.MAIN))
    stress=U.record(samples,B.MAIN)
    csvfile(dest/"guarantee.csv",stress)
    from . import separation
    fields=separation.read_fields(replay)
    methods=separation.subset()
    npfile(dest/"patch.npz",pred=fields,methods=np.asarray(methods))
    csvfile(dest/"patch.csv",separation.results(fields,methods))
    from observatory.h15.ranges import read
    cache={}
    for mode in B.REGIMES:
        data=read(dest/"risk"/(mode+".npz"))
        cache[mode]={k:r for k,r in zip(data["methods"],data["rmse"])}
    change=transfer(cache,T.metadata(cohort),stats["draws"])
    write(dest/"ablation.json",change)
    rows=[dict(test=k,comparison=v,**flatten(u))
          for k,m in change.items()for v,u in m.items()]
    keys=list(dict.fromkeys(key for row in rows for key in row))
    csvfile(dest/"ablation.csv",[{k:row.get(k,"")for k in keys}for row in rows])
    entries={f.relative_to(dest).as_posix():sha(f.read_bytes())for f in sorted(dest.rglob("*"))
                if f.is_file()and f.name!="summary.json"}
    write(dest/"summary.json",dict(primary=stats["primary"],pin=pin,files=entries,
             verdict=stats["verdict"],draws=stats["draws"]))
    print("REPORT",sha((dest/"summary.json").read_bytes()),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
