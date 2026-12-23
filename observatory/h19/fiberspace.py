"""Compute ambiguity before any fitting, per layout and receiver depth."""
from pathlib import Path
import json,sys
import torch
from . import geometry,fiber
from ..h15 import coherence,reader
from ..h17 import propagation


def layout(name,k):
    g=reader.group(name)
    p=reader.geometry(name)
    _,_,sign=coherence.legs(p,g)
    ids=propagation.mapping(g)
    A,B,R,T,N,L,s=fiber.factors(name,g,sign,ids,k)
    rel=(N@A.T).norm()/B.norm()
    a=torch.arange(10)
    side=torch.minimum(a+1,10-a)
    d=torch.minimum(side[:,None],side[None]).flatten()
    ans=[]
    for j in range(1,6):
        f=B[-100:][d==j]
        hidden=N[-100:][d==j]
        gain=T[-100:][d==j]
        mass=hidden.norm()**2
        ans.append(dict(depth=j,n=len(f),ambiguous=float(mass/f.norm()**2),
                   latent=float((hidden@R.T).norm()**2/mass),
                   sensitivity=float(gain.norm()/len(f)**.5)))
    return dict(k=k,layout=name,shape=list(A.shape),condition=float(s[0]/s[-1]),
        orthogonality=float(rel),details=ans)


if __name__=="__main__":
    torch.set_num_threads(1)
    result=[layout(p,k)for p in geometry.PLANS for k in (16,32,48)]
    Path(sys.argv[1]).write_bytes((json.dumps(result,allow_nan=False,indent=2)+"\n").encode())
    for row in result:
        print(row["layout"],row["k"],"condition",round(row["condition"],2),
            *[tuple(round(v[k],3)for k in ("ambiguous","latent","sensitivity"))for v in row["details"]])
