"""No test data. Evaluate the residual contribution of a coherent wave set."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from .subspace63 import index,design,center,norm,lift
from .carrier63 import Carrier
from .bundle63 import Bundle
from .test_wave63 import observations
from .registry import table


@torch.no_grad()
def evaluate(key):
    j,size,seed,device=key
    torch.set_num_threads(1)
    ids,xy=index(design(14)[j])
    solve=Carrier(xy,device)
    multiple=Bundle(xy,device)
    cases=("Single","Pair","Cross","Noise","Moving","Clock","SameTwo","SameThree","SameFive")
    rows=[]
    for case in cases:
        p,y=observations(size,seed+j,case,14,j)
        raw=torch.tensor(p,dtype=torch.double,device=device)
        q=raw[:,ids[:,:len(xy)]]
        u,v=q.unbind(1)
        stats=lift(raw)
        carrier,trust,_,_=solve.transfer(u,v,stats)
        base=trust[:,None]*carrier
        proposal,log=multiple.transfer(u,v,stats,trust)
        assert torch.isfinite(log).all() and torch.isfinite(proposal).all()
        weight=log[:,0]
        changes=base+weight[:,None]*(proposal-base)
        truth=center(torch.tensor(y,device=device,dtype=torch.double))
        a=norm(truth).sum()
        def risk(k):return float(norm(truth-k).sum()/a)
        result=dict(action=j,case=case,n=len(y),without=risk(base),with_bundle=risk(changes),
                    use=float(weight.mean()),candidate=float((log[:,3]>0.).double().mean()))
        rows.append(result)
        print("check",j,case,*(round(result[k],5)for k in ("without","with_bundle","use")),flush=True)
        if case=="Clock":assert not weight.any()
        if case=="SameTwo":
            proposal2,log2=multiple.transfer(-3.*u,-3.*v,lift(-3.*raw),trust)
            torch.testing.assert_close(log[:,0],log2[:,0],atol=2.e-5,rtol=1.e-3)
            torch.testing.assert_close(proposal*weight[:,None]*-3.,proposal2*log2[:,:1],atol=1.e-4,rtol=1.e-3)
    return rows


def run(folder,size,seed,dev):
    jobs=[(j,size,seed,dev) for j in range(6)]
    if dev=="cpu":
        with ProcessPoolExecutor(6) as pool:
            rows=sum(pool.map(evaluate,jobs),[])
    else:rows=sum(map(evaluate,jobs),[])
    table(folder/"waves.csv",rows)
    for case in dict.fromkeys(x["case"] for x in rows):
        print(case,*(round(np.mean([r[k]for r in rows if r["case"]==case]),6)
                    for k in ("without","with_bundle","use","candidate")),flush=True)
    print("end",flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
