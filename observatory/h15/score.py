"""Run on an offline curator after publishing the immutable prediction digest."""
import csv,io,sys,json
from pathlib import Path
import numpy as np
from . import panels_score as ps,contest,scores_diagnostics as diag,ops,seal,protocol as P,resample as rs
from .ranges import put,write,sha

def csvfile(path,rows):
    if not rows:raise ValueError(path)
    data=io.StringIO(newline="")
    writer=csv.DictWriter(data,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    put(path,data.getvalue().encode())

def flatten(row):
    out={}
    for k,v in row.items():
        if isinstance(v,dict):
            for j,w in flatten(v).items():out[k+"_"+j]=w
        elif isinstance(v,list):
            out[k]=json.dumps(v,separators=(",",":"),allow_nan=False)
        else:out[k]=v
    return out

def verdict(ranking):
    output={}
    for groups in ("both","excluded"):
        key=("both","both")if groups=="both"else("flow","wave")
        for race in ("all","full_budget","standard","same_updates","with_calibration","static","decision"):
            macro=ranking["macro"][groups][race]
            details=[ranking["details"][k+"/"+n]["comparisons"][race]for k,n in zip(key,("Pressure","Thermal"))]
            lower=min(v[0]for v in macro.values()if isinstance(v,list))
            output[groups+"/"+race]=dict(
                gain=macro["gain"],lower=lower,
                both=bool(all(x["stable"]for x in details)and macro["gain"]>0. and lower>0.),
                pressure=details[0]["stable"],thermal=details[1]["stable"])
    return output

def tables(path,ranking,quality,budget):
    ranks=[]
    contests=[]
    bygroup=[]
    for key,d in ranking["details"].items():
        for n,row in enumerate(d["full"],1):
            ranks.append(dict(test=key,index=n,**flatten(row)))
        for row in d["blocks"]:
            bygroup.append(dict(test=key,**{k:v for k,v in row.items()if k!="risks"}))
        for tag,row in d["comparisons"].items():
            q=dict(test=key,race=tag)
            for k in ("method","opponent","competitors","risk","other","gain","wins","fixed_wins",
                      "min_lower","stable","trajectory","trajectory_seed","parameters","parameters_seed",
                      "cross","cross_seed","seed_gain","fixed_seed_gain"):
                v=row.get(k)
                q[k]=json.dumps(v,separators=(",",":")) if isinstance(v,list) else v
            contests.append(q)
    csvfile(path/"comparisons.csv",contests)
    csvfile(path/"rankings.csv",ranks)
    csvfile(path/"blocks.csv",bygroup)
    for key in ("neural","analytic","policy"):csvfile(path/(key+".csv"),budget[key])
    for field in ("modal","signal","acquisition","neighbors"):
        rows=[]
        for test,detail in quality["quality"].items():
            if field in ("modal","signal"):
                groups={name:record[field]for name,record in detail.get("methods",{}).items()if field in record}
            else:groups=detail.get(field,{})
            for arm,d in groups.items():
                rows.append(dict(test=test,reader=arm,**flatten(d)))
        csvfile(path/(field+".csv"),rows)
    csvfile(path/"temporal.csv",[dict(test=k,**flatten(d))for k,d in quality["motion"].items()])

def score(curator,replay,pin,dest):
    join=ps.load(curator,replay,pin)
    print("Matched all inputs, predictions and outcomes",pin,flush=True)
    budget=ops.compute(replay)
    write(dest/"costs.json",budget)
    rankings=contest.short(join)
    write(dest/"tournament.json",rankings)
    result=verdict(rankings)
    print(json.dumps(result,indent=1),flush=True)
    quality=diag.full(join)
    write(dest/"diagnostics.json",quality)
    tables(dest,rankings,quality,budget)
    files={p.name:sha(p.read_bytes())for p in sorted(dest.iterdir())if p.name!="summary.json"}
    write(dest/"summary.json",dict(seal=pin,primary=P.PRIMARY,verdict=result,files=files,
          resamples=rs.REPS,trajectories=len(join["response"]),independent=len(set(join["initial"]))))
    print("Report",sha((dest/"summary.json").read_bytes()),flush=True)

if __name__=="__main__":
    if len(sys.argv)!=5:raise SystemExit("CURATOR REPLAY SEAL_SHA256 NEW_OUTPUT_DIR")
    score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
