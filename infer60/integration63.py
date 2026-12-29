"""Independent implementation tests of the deployed reader without target data."""
import sys
from pathlib import Path
import torch
import numpy as np
from .ledger63 import MODEL,STRATEGY,GAP,BASE_LOCK,BUDGET,previous
from .subspace63 import Continue,READERS
from .test_wave63 import observations
from .test_score63 import check
from .forecast63 import FIELDS,reader
from .registry import table
from reach53.aperture import make_packet
from reach53.budget import configure,clock


@torch.no_grad()
def run(place,device,size):
    configure()
    if device=="cpu":
        check()
    elif device=="cuda":
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    d=previous(Path("."),BASE_LOCK)
    assert d["budget"]==BUDGET
    assert (len(MODEL),len(STRATEGY))==(79,72)
    op=Continue(GAP,device)
    rows=[]
    if device=="cuda":
        net,meta=reader(Path("."),0,"time","Gradient")
        assert meta["file"]==d["trained"]["0"]["Gradient"]
    for j in range(6):
        for k in ("Single","Pair","SameTwo","SameThree","Cross","Noise","Moving","Clock"):
            p,y=observations(size,9673001+j,k,GAP,j)
            x=torch.tensor(make_packet(p,j,GAP,np.ones(len(p))),device=device)
            p=x[:,:75]
            y=torch.tensor(y,dtype=torch.double,device=device)
            y=y-y.mean(1,True)
            base=net(x) if device=="cuda" else torch.zeros_like(y).float()
            assert base.shape==(len(x),16)
            t0=clock(device)
            v,stats=op.adjust(p,base,j)
            secs=clock(device)-t0
            assert v.shape==(len(x),len(READERS),16)
            assert stats.shape==(len(x),len(FIELDS))
            assert torch.isfinite(v).all() and torch.isfinite(stats).all()
            a,r=op.decide(p[:,:27])
            assert torch.equal(a,r.argmin(2))
            out=v.double()-v.double().mean(2,True)
            def perf(q):return float(torch.linalg.vector_norm(q-y,dim=1).sum()/
                                     torch.linalg.vector_norm(y,dim=1).sum())
            fixed=perf(base.double()-base.double().mean(1,True))
            fresh=perf(out[:,0])
            mono=perf(out[:,1])
            if k=="Single":assert fresh<.04
            if k=="Clock":assert (stats[:,-4]==0.).all()
            rows.append(dict(layout=j,case=k,base=fixed,reader=fresh,single=mono,n=size,seconds=secs))
        z=torch.zeros(3,75,device=device)
        v,m=op.adjust(z,z[:,:16],j)
        assert (v==0.).all() and torch.isfinite(m).all()
        v,m=op.decide(z[:,:27])
        assert torch.isfinite(m).all()
        print("complete",j,flush=True)
    table(Path(place)/"controls.csv",rows)
    for k in dict.fromkeys(r["case"]for r in rows):
        print(k,*(round(np.mean([r[f]for r in rows if r["case"]==k]),5)
                  for f in ("base","reader","single","seconds")),flush=True)
    print("end",flush=True)


if __name__=="__main__":run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
