"""H253. Exercise the fixed-shape solver with arbitrary neighbors."""
from . import bank252 as fixed,probe250 as old,features249 as f
from pathlib import Path
from .registry import ar,table
from .report69 import archive
import torch,numpy as np,sys
STAGE="audit253a"


@torch.no_grad()
def run(root,home,i):
    fixed.d.b.timecheck()
    rows=[]
    for j in (1,24,25):
        h,q=fixed.source(home,f"Dev{i}_{j}",i)
        for key,func in zip(fixed.BRANCHES,fixed.METHODS):
            rec=old.audit(h[:5],q[:5],fixed,func,key)
            def compute(h,q):return fixed.compute(h,q,key,func)[0][0]
            u=compute(h[:8],q[:8])
            v=compute(h[:8].flip(0),q[:8].flip(0))
            w=compute(torch.cat([h[9:12],h[:1],h[17:21]]),torch.cat([q[9:12],q[:1],q[17:21]]))
            rec.update(shuffle=float((v.flip(0)-u).abs().max()),neighbors=float((w[3]-u[0]).abs().max()))
            print(key,j,max(rec.values()),flush=True)
            rows.append(dict(panel=i,shard=j,source=key,**rec))
    table(root/f"audit{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[v for i in range(8)for v in f.a.rep.read(root/f"audit{i}.csv")]
    table(root/"audit.csv",rows)
    for key in fixed.BRANCHES:
        sel=[v for v in rows if v["source"]==key]
        high={j:max(float(v[j])for v in sel)for j in list(sel[0])[3:]}
        print("audit",key,high)
    archive(home,root,["audit.csv"],"pack253_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
