"""Independent synthetic checks, including nine holes and the 22,374-pair grid."""
import numpy as np
import torch
from . import statistics70 as st,book70 as b,reduce70 as r,audit70 as check
from . import readout70,lock70,compare70
from .book70 import READERS,ACTIONS,ALL,SLOTS,HOLES,STEPS


def random(n,nc=9,m=2):
    rng=np.random.default_rng(704)
    v=n*nc*m
    x=rng.normal(size=(v,6,len(READERS),16))
    x[:,:,READERS.index("OldZero")]=0.
    x[:,:,READERS.index("OldNoHistory")]=x[:,:,READERS.index("OldScoreField")]
    y=rng.normal(size=(v,16))
    a=rng.integers(0,6,size=(v,len(ACTIONS)))
    a[:,b.FIXED]=np.arange(6)
    start=np.arange(n)*nc*m
    ref=check.direct(lambda j:x[:,j],y,a,start,m,READERS,ACTIONS)
    z,e=r.reduce(torch.tensor(x),torch.tensor(y),torch.tensor(a),n,m,nc)
    out={k:q.numpy()for k,q in z.items()}
    print("maximum",check.compare(ref,out))
    aux=torch.randn(v,6,readout70.AUDIT,dtype=torch.double)
    aux[:,:,-1]=2.
    aux[:,:,4:9]=.2
    state=torch.randn(v,6,4,dtype=torch.double)
    args=({},torch.tensor(x),torch.tensor(y),torch.tensor(a),e,aux,state)
    print("calibration",len(r.diagnostics(*args)[1]),len(r.conditional(*args)))
    return out


def sample(raw,n):
    rep={k:np.stack([np.repeat(v[:1],n,axis=0)for _ in SLOTS])for k,v in raw.items()}
    return rep


def main():
    torch.set_num_threads(1)
    # Frequency matched score in sample() is exact for a replicated single unit.
    r=random(1)
    random(3,6,3)
    raw={p:sample(r,n)for p,n in b.RUNS.items()}
    seed,plan=st.plan(25)
    for view in st.VIEWS+b.NAMES:
        for scheme,w in plan.items():
            v=torch.stack([st.matrices(raw[p],view,seed,w[i],"cpu")for i,p in enumerate(b.PRIMARY)])
            effects,seeds=st.compare(view,"time",14,scheme,v)
            assert len(effects)==(len(st.subsets(view))+2)*3
        desc=st.describe(raw,view,"time",14)
        print(view,len(desc["grouped"]),len(desc["ranks"]),len(effects))
    print("H70 tested")


if __name__=="__main__":main()
