"""Publish all small-bank screening trajectories without examples or weights."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np

SEARCH=("small26","contrast26","pencil26","clock26","bridge26","powers26",
        "passage26","conditional26","ordered26","oriented26","retro26","product26")
OVERLAP=("Layer","Gauss","Plate","Pulse","PulseSign","strata1","bumps1","plume1",
         "OldLayer","OldGauss","OldDedalus","OldLayer_phase","OldGauss_phase",
         "OldDedalus_native","OldDedalus_brier","OldDedalus_law",
         "OldDedalus_diagonal","speed0","speed1","speed2","speed3","speed4","speed5")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def write(path,rows):
    with path.open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def release(base,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    counts=[]
    for run in SEARCH:
        files=sorted((base/run).glob("*.json"))
        assert files
        counts.append((run,len(files)))
        for file in files:
            t=json.loads(file.read_bytes())
            for step in t["trajectory"]:
                row=dict(screen=run,layout=t["layout"],arm=t["arm"],seed=t["seed"],
                         batch=t["batch"],lr=t["lr"],parameters=t["parameters"],
                         steps=step["steps"],sha256=digest(file))
                for tag in OVERLAP:
                    value=step["metrics"].get(tag)
                    row[tag]=format(float(value),".10g")if value is not None else ""
                rows.append(row)
    print(counts,sum(n for _,n in counts),len(rows))
    write(dest/"screening.csv",rows)
    t=[r for r in rows if r["screen"]=="product26"]
    assert len(t)==192
    groups=sorted(set((r["layout"],r["arm"],r["steps"])for r in t))
    product=[]
    for layout,arm,n in groups:
        a=[r for r in t if (r["layout"],r["arm"],r["steps"])==(layout,arm,n)]
        assert len(a)==2 and {r['seed']for r in a}=={1150741,1336357}
        r=dict(layout=layout,arm=arm,steps=n,parameters=a[0]["parameters"])
        for tag in OVERLAP:
            r[tag]=format(np.mean([float(b[tag])for b in a]),".7g")if a[0][tag] else ""
        product.append(r)
    write(dest/"product.csv",product)
    files=[base/k for k in ("clock-stress.npz","second-clock.npz","previous.npz")]
    summaries=[]
    for prefix in ("jets","bilinear","replicated"):
        for mode in ("Twelve","Thermal1Now"):
            file=base/(prefix+"-"+mode+".jsonl")
            files.append(file)
            for line in file.read_text().splitlines():
                r=json.loads(line)
                for key,val in r["test"].items():
                    a=np.array(val)
                    assert a.shape==(4,3)
                    for i,label in enumerate(("quarter","mix","one","coincident")):
                        summaries.append(dict(screen=prefix,layout=mode,features=r["features"],
                            rank=r["rank"],ridge=r["ridge"],panel=key,scale=label,
                            skill=a[i,0],cosine=a[i,1],slope=a[i,2]))
    write(dest/"local.csv",summaries)
    write(dest/"lineage.csv",[dict(name=p.name,sha256=digest(p))for p in files])


if __name__=="__main__":
    release(*map(Path,sys.argv[1:]))
