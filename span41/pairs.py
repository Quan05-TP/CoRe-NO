"""Calculation and nonlinear verification examples for the ambiguity test."""
import json
from pathlib import Path
import numpy as np
import torch
from . import ambiguity as a


def study(dest):
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=True)
    with a.threadpool_limits(2):
        for j,(ra,burn) in enumerate([(8.e5,2200),(1.4e5,2150),(1.3e4,2310)]):
            for nz in [20,60,30]:
                for n in [6,15,30]:
                    out=dest/f"pair_{int(ra)}_{nz}_{n}.json"
                    if out.is_file():continue
                    sample=a.example(ra,nz,n,seed=411003+j*103,burn=burn,eps=(.001,.005,.02,.05),
                                     r=9,m=11,chunk=12)
                    out.write_text(json.dumps(sample,indent=1)+"\n")


def collect(src,dest):
    rows=[json.loads(z.read_bytes())for z in sorted(src.glob("pair_*.json"))]
    assert len(rows)==27
    assert {(r["ra"],r["nz"],r["steps"])for r in rows}==set(
        (a,b,c)for a in [8.e5,1.4e5,1.3e4]for b in [20,30,60]for c in [6,15,30])
    for r in rows:
        assert r["visible"]==75 and r["unknowns"]==189
        assert r["rank"]+r["nullity"]==r["unknowns"]
        assert len(set(map(tuple,r["locations"])))==8
        assert not any(5<=i<15 and 5<=j<15 for i,j,t in r["locations"])
        q=np.array(r["quality"])
        assert q.shape==(9,2) and np.all(np.diff(q,axis=0)<=1.e-11)
        np.testing.assert_allclose(q[0,0],r["gain"],atol=1.e-11)
        for z in r["calculation"]:
            assert z["hidden"]>0 and z["tolerance"]>=0
            assert z["relative"]==z["hidden"]/r["base"]
    for size in (20,30,60):
        cells=[r for r in rows if r["nz"]==size]
        val=np.array([[r["rank"],r["calculation"][2]["tolerance"],
                  r["calculation"][2]["relative"],r["quality"][-1][0]/r["gain"]]
                  for r in cells])
        print(size,"min/median/max",np.quantile(val,[0.,.5,1.],axis=0))
    dest.write_bytes((json.dumps(rows,sort_keys=True,indent=1,allow_nan=False)+"\n").encode())
