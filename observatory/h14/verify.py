"""Independent public replay of errors, menus, time budgets and pairwise statistics."""
from pathlib import Path
import sys,csv,json,math
import numpy as np
from . import seal,prepare,score,model,infer,train,menu
from observatory.h13 import legacy
from observatory.inputs import sha

COUNTS=dict(compute=176,inference=352,acquisition=2280,diagnostics=4,
            stages=4,sensitivity=4,errors=1884,contrasts=188,macro=94)
def require(ok,name):
    if not ok:
        raise ValueError(name)


def verify(root,pin):
    report=json.loads((root/"audit.json").read_bytes())
    require(pin==report["pin"]==sha(root/"seal.json"),"pin")
    require(report["counts"]==COUNTS,"counts")
    frozen=json.loads((root/"seal.json").read_bytes())
    require(len(frozen["files"])==seal.TOTAL,"inventory")
    require(frozen["code"]=={k:sha(Path(__file__).with_name(k))for k in seal.CODE},"implementation")
    require(frozen["deps"]=={m.__name__:sha(m.__file__) for m in seal.DEPS},"dependencies")
    required={k+".csv" for k in COUNTS}|{"inventory.json","responses.json","center.npz","seal.json"}
    require(set(report["files"])==required,"items")
    for name,h in report["files"].items():
        require(sha(root/name)==h,name)
    for name in ("inventory.json","responses.json"):
        require(report["files"][name]==frozen["files"][name],name)
    def read(name):
        with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        require(len(rows)==COUNTS[name],name)
        return rows
    jobs={(t,a,s) for t in prepare.TASKS for a in model.ARMS for s in range(8)}
    rec={}
    for r in read("compute"):
        t,a,s=r["fold"],r["arm"],int(r["seed"])
        jobs.remove((t,a,s))
        require(0<float(r["seconds"])<=float(r["cap"])==train.CAP and
                int(r["steps"])>=512 and int(r["steps_step"]) in train.STEPS and
                0<int(r["clock_step"])<=int(r["steps"]),"budget")
        require(r["sha"]==frozen["files"][f"fits/{t}.{a}.{s}.pt"],"weights")
        for b in infer.BUDGETS:
            rec[t,s,b+"."+a]=r[b+"_step"],r["sha"]
    require(not jobs,"fits")
    for r in read("inference"):
        step,h=rec.pop((r["task"],int(r["seed"]),r["method"]))
        require(r["step"]==step and r["sha"]==h and float(r["seconds"])>0,"checkpoint")
    require(not rec,"missing prediction")
    groups={}
    ids={(t,b,p,i) for t in prepare.TASKS for b in infer.BUDGETS for p in menu.POLICIES for i in range(prepare.TEST[t])}
    query={}
    for r in read("acquisition"):
        t,p,i=r["task"],r["policy"],int(r["index"])
        ids.remove((t,r["budget"],p,i))
        pair=(r["group"],r["block"],r["initial"])
        require(query.setdefault((t,i),pair)==pair,"unpaired")
        k=int(r["layout"])
        a,b,c=menu.ACTIONS[k]
        require((r["sites"],int(r["lags"]),r["field"])==
                (menu.NAMES[a],menu.MAXLAG[b],menu.FIELDS[c]),"action")
        require((p!="Farthest" or k==0) and (p!="Short" or b==0)
                and (p!="Scalar" or c==0) and (p!="NoSpace" or a==0) and (p!="Recent" or b<2) and (p!="H13" or k<48),"restriction")
    require(not ids,"missing plan")
    for t in prepare.TASKS:
        groups[t]=[query[t,i][1] for i in range(prepare.TEST[t])]
        require(len({query[t,i][0] for i in range(prepare.TEST[t])})==prepare.TEST[t],t)
    arms=(*prepare.COMMON,*(a+"."+v for a in model.ARMS for v in infer.variants(a)))
    keys={(b,t,p,k)for b in infer.BUDGETS for t in prepare.TASKS
          for p in (*menu.POLICIES,"Legacy") for k in (legacy.NAMES if p=="Legacy" else arms)}
    data={}
    with np.load(root/"center.npz",allow_pickle=False) as z:
        require(len(z.files)==len(keys),"archive")
        for row in read("errors"):
            b,t,p,k=key=tuple(row[q]for q in ("budget","task","policy","name"))
            keys.remove(key)
            v=z[".".join(key)]
            require(v.shape==(8,prepare.TEST[t]) and np.isfinite(v).all() and (v>=0).all()
                    and math.isclose(v.mean(),float(row["center"]),rel_tol=1.e-10),"RMSE")
            if p=="Legacy" or k in prepare.COMMON:
                require((v==v[:1]).all(),"analytic")
            data.setdefault((b,t,p),{})[k]=v
    require(not keys,"missing errors")
    families=[query["RB",i][2] for i in range(prepare.TEST["RB"])]
    tables=(*score.compare(data,groups),score.sensitivity(data,groups,families))
    for table,rows in zip(("contrasts","macro","sensitivity"),tables):
        checked=read(table)
        require(len(rows)==len(checked),"comparison count")
        for a,b in zip(checked,rows):
            require(set(a)==set(b),"schema")
            for k,v in b.items():
                if isinstance(v,(float,np.floating)):
                    ok=math.isclose(float(a[k]),v,rel_tol=1.e-10,abs_tol=1.e-10)
                else:
                    ok=a[k]==str(v)
                require(ok,(table,k,v,a[k]))
    return dict(pin=pin,counts=COUNTS,draws=10000)


if __name__=="__main__":
    print(verify(Path(sys.argv[1]),sys.argv[2]))
