"""Offline matched-budget analysis with a publishable risk replay."""
from pathlib import Path
import sys,json
import numpy as np
from observatory.h15.score import csvfile,flatten
from observatory.h15.ranges import sha,write
from observatory.h15 import ops,resample as R
from . import blind_protocol as B,seal,outcomes as O,tournament as T,assess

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
               "chosen","steps","updates","dev","cal_seconds","peak","params","cal_n")}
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
    put("neighbors",[dict(mode=k,panel=panel,plan=name,**flatten(row))for k,v in quality.items()
              for panel,rows in v["details"].items()for name,row in rows["neighbors"].items()])
    put("acquisition",[dict(mode=k,panel=panel,**flatten(rows["action"]))for k,v in quality.items()
              for panel,rows in v["details"].items()])
    put("sensitivity",[dict(mode=k,panel=panel,**flatten(row))for k,v in quality.items()
              for panel,rows in v["details"].items()for row in rows.get("sensitivity",[])])

def material(join,dest,reps=10000):
    primary=join["proof"]["primary"]
    risks={}
    quality={}
    for mode in B.REGIMES:
        table,diagnosis=assess.pool(join,mode)
        risks[mode]=table
        quality[mode]=diagnosis
        T.tensor(dest/"risk"/(mode+".npz"),table,join["block"])
        print("evaluated",mode,len(table),flush=True)
    ranking=T.competition(risks,primary,join["subsets"],join["block"],reps)
    write(dest/"tournament.json",ranking)
    write(dest/"diagnostics.json",quality)
    flatten_reports(dest,ranking,quality)
    for k,v in ranking["tests"].items():
        t=v["comparisons"]["all"]
        print(k,t["opponent"],round(t["gain"],4),t["wins"],round(t["min_lower"],4),flush=True)
    return ranking

def transfer(risks,primary,reps):
    details={}
    for name,mode in zip(T.SYSTEMS,("flow","wave")):
        ix=slice(800)if name=="Pressure"else slice(800,1000)
        ids=np.arange(1000)[ix]
        blocks=np.array(["a"]*400+["b"]*400+["c"]*200)[ix]
        tab={}
        groups={}
        for arm in B.ORIGINAL:
            for lay in ("",*B.PLANS):
                key=(lay+"/"if lay else "")+arm
                for kind in ("both","original"):
                    tab[kind+"/"+key]=risks[kind][key][:,ix]
                groups["new_source/"+key]=("both/"+key,["original/"+key])
                if arm in B.STRICT:
                    tab[mode+"/"+key]=risks[mode][key][:,ix]
                    groups["same_family/"+key]=("both/"+key,[mode+"/"+key])
        output,_=R.tournament(tab,groups,"independent",blocks,ids,reps)
        details[name]=output
    return details

def main(root,replay,pin,dest):
    cohort=O.load(root,replay,pin)
    print("Verified",pin,cohort["proof"]["primary"],flush=True)
    timing=computers(replay)
    for name,t in timing.items():csvfile(dest/(name+".csv"),t)
    stats=material(cohort,dest)
    from observatory.h15.ranges import read
    cache={}
    for mode in B.REGIMES:
        data=read(dest/"risk"/(mode+".npz"))
        cache[mode]={k:r for k,r in zip(data["methods"],data["rmse"])}
    change=transfer(cache,stats["primary"],stats["draws"])
    write(dest/"ablation.json",change)
    csvfile(dest/"ablation.csv",[dict(test=k,comparison=v,**flatten(u))
                  for k,m in change.items()for v,u in m.items()])
    entries={f.relative_to(dest).as_posix():sha(f.read_bytes())for f in sorted(dest.rglob("*"))
                if f.is_file()and f.name!="summary.json"}
    write(dest/"summary.json",dict(primary=stats["primary"],pin=pin,files=entries,
             verdict=stats["verdict"],draws=stats["draws"]))
    print("REPORT",sha((dest/"summary.json").read_bytes()),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
