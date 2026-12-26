"""Screen final routes only on previously exposed H36 and start 42.

Saved columns after seconds are percent improvements from Hold.
Risk100 is the percentage of normalized risk remaining (lower better).
"""
import csv,json
import numpy as np
import torch
from . import checks,pilot,policy


@torch.no_grad()
def screen(directory,inputs,dest):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    (x,y,k),details=checks.data_for_tests(*inputs)
    loci=["H36Room","Check10000","Check100000","Check1000000"]
    old=k==loci[0]
    assert old.sum()==5120
    tm=np.array([int(q.split("_")[-1])for q in details["H36Room"]])
    assert np.array_equal(tm,np.tile(np.arange(16),320))
    old=np.flatnonzero(old)
    which=np.concatenate([np.flatnonzero(k==z)for z in loci])
    ceiling=y[which][:,pilot.data.I.CORE].astype(float)
    phases=policy.shared(torch.as_tensor(x[which],device="cuda"),{})
    rows=[]
    for file in sorted((directory/"longer").glob("*.npz")):
        note=json.loads(file.with_suffix(".json").read_bytes())
        for tag in ("time","fixed"):
            raw=np.load(file,allow_pickle=False)[tag].astype(float)[which]
            direct,broad,_,sharp,use,other=policy.switches(torch.tensor(raw,device="cuda"),*phases)
            direct,broad,sharp,use,other=(q.cpu().numpy()for q in (direct,broad,sharp,use,other))
            assert not use[len(old):].any() and not other[len(old):].any()
            def mass(u):
                return np.sqrt(np.square(u).mean(-1)).mean()
            def skill(f,v):
                return 100.-100.*mass(f[v]-ceiling[v])/mass(ceiling[v])
            def room(p):return skill(p,slice(0,len(old)))
            panels=[skill(direct,k[which]==t)for t in loci]
            risk=.5*(100.-panels[0])+.5*(100.-np.mean(panels[1:]))
            a,b=note["used"][tag]
            early,late=np.flatnonzero(tm<8),np.flatnonzero(tm>=8)
            rows.append([note["model"],tag,a,round(b,5),*[round(v,6)for v in
                (room(raw),room(sharp),room(broad),panels[0],room(direct*use),
                skill(direct,early),skill(direct,late),*panels[1:],risk)],
                int(use[:len(old)].sum()),int(other[:len(old)].sum())])
    assert len(rows)==16
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["model","budget","steps","seconds","raw","sharp","pedestal","combined",
                    "exactFront","early","late","Ra10000","Ra100000","Ra1000000",
                    "risk100","accepted","pedestalAccepted"])
        w.writerows(rows)
    return rows
