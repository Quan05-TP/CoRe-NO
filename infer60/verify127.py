"""Development checks for rescaling and reversal after physical restoration."""
from pathlib import Path
import sys,numpy as np,torch
from . import mom126 as m,opened80 as dev,witness127 as w
from .wrap120 import read,table,archive


@torch.no_grad()
def verify(root,home):
    torch.set_num_threads(1)
    tests=[]
    for panel,_,g,h,q,y in dev.studies(home,device="cpu"):
        # Powers of two avoid perturbing the stored float32 bit patterns.
        h,q=h[:5],q[:5,:3]
        v,a=m.estimate(h,q,g)
        for k in (1./64.,-8.,64.):
            x,d=m.estimate(h*k,q*k,g)
            delta=(v-x/k).abs().amax()
            r=delta/v.abs().amax().clamp_min(1.e-26)
            error=(a-d).abs().amax()
            assert float(delta)<float(v.abs().amax())*1.e-7+1.e-14,(panel,r,g,k)
            tests.append(dict(panel=panel,gap=g,factor=k,delta=float(delta),relative=float(r),meta=float(error)))
    print("unit",len(tests),max(r["relative"]for r in tests),max(r["meta"]for r in tests))
    rows=read(home/"mom126b","eval",8)
    probes=read(home/"mom126b","probe",8)
    assert len(rows)==1152 and len(probes)==24
    table(root/"units.csv",tests)
    table(root/"moment.csv",rows)
    table(root/"drift.csv",probes)
    w.run(root)
    archive(home,root,["moment.csv","units.csv","drift.csv","precision.csv"],"pack127_")


if __name__=="__main__":verify(Path(sys.argv[1]),Path(sys.argv[2]))
