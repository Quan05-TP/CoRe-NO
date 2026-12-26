"""Development report with H36 acoustics and one training continuation.

Only per-panel aggregates. The acoustic instrument used here is
conditioned on previously published sampling geometry and H36 results.
"""
import csv
import json
import numpy as np
from pathlib import Path


def rms(v):
    return np.sqrt(np.square(v).mean(-1))


def run(work,inputs,dest):
    from . import checks,pilot
    (x,y,k),_=checks.data_for_tests(*inputs)
    y=y[:,pilot.data.I.CORE].astype(float)
    d=work/"estimate.npz"
    if not d.is_file():
        import torch
        from . import rays
        torch.backends.cuda.matmul.allow_tf32=False
        q=rays.predict(torch.as_tensor(x,device="cuda"))
        np.savez(d,**{s:v.cpu().numpy()for s,v in zip(["peak","soft","mix","info"],q)})
    with np.load(d)as v:
        base=v["peak"]
        allowed=v["info"][:,-1:]>0.
    ablations=["first","mix","relay","span","near","axis","pair","orders","checks","longer"]
    panels=["H36Room","Check10000","Check100000","Check1000000","H36Mesh","H31Devito",
            "H36Smoke","H36Tracer","H36Buoyancy"]
    points=[]
    pins={}
    for case in ablations:
        for f in sorted((work/case).glob("*.csv")):
            data=f.with_suffix(".npz")
            if not data.is_file():continue
            info=json.loads(f.with_suffix(".json").read_bytes())
            tag=(info["seed"],info["fixed"],info["batch"],info["limit"])
            assert pins.setdefault(tag,info["draw"])==info["draw"]
            with f.open()as v:
                table={(r["panel"],r["budget"]):r for r in csv.DictReader(v)}
            for clock in ("time","fixed"):
                with np.load(data)as v:p=v[clock].astype(float)
                for name in panels:
                    row=table[name,clock]
                    i=k==name
                    scale=rms(y[i]).mean()
                    def skill(z):
                        return 100.*(1.-rms(y[i]-z).mean()/scale)
                    raw=skill(p[i])
                    np.testing.assert_allclose(raw,float(row["skill"]),atol=.00001)
                    routed=np.where(allowed[i],base[i],p[i])
                    points.append(dict(design=case,seed=info["seed"],model=info["model"],budget=clock,
                        cap=info["limit"],steps=row["steps"],elapsed=round(float(row["seconds"]),5),
                        panel=name,n=int(i.sum()),direct=round(raw,6),inverse=round(skill(base[i]),6),
                        combined=round(skill(routed),6),accepted=round(float(allowed[i].mean()),6),
                        parameters=info["parameters"]))
    assert len(points)>0
    with dest.open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=points[0],lineterminator="\n")
        w.writeheader()
        w.writerows(points)
    print("pilot",len(points),len(pins))
