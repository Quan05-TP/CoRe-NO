"""Known finite examples exercise the exact production bootstrap and group definitions."""
import sys
import numpy as np
import torch
from reach53.budget import configure
from .statistics66 import (weights,evaluate,compute,groups,names,extend,deletion,VIEWS,PRNG,ALL,
                  NAMES,MODEL,STRATEGY,EXPANDED,PRIMARY,POLICY,PANELS)
from .reduce66 import risks,tt

FAKE={"fast":["Gradient","OneSweep"],"end":["Gradient+Win","OneSweep+Direct"]}


def run(device):
    configure()
    rng=np.random.default_rng(PRNG)
    torch.manual_seed(PRNG)
    n=6
    sizes=np.array([2,5,1,3,6,3])
    ix=np.repeat(np.arange(n),sizes)
    seed,boot=weights(dict.fromkeys(PANELS,n),draws=23)
    d=boot[PANELS[0]]
    assert np.array_equal(boot["Air"],boot["Ocean"]) and not np.array_equal(boot["Drop"],boot["Ocean"])
    y=tt(rng.normal(size=(len(ix),16)),device=device)
    record=[]
    for i in range(8):
        x=tt(rng.normal(size=(len(ix),len(MODEL),6,16)),device=device)
        x[:,MODEL.index("Zero")]=0.
        sel=rng.integers(0,6,size=(len(ix),len(STRATEGY)))
        for j,k in enumerate(NAMES):sel[:,STRATEGY.index(k)]=j
        red=risks(x,y,tt(sel,torch.long,device),ix,n)[2]
        record.append({k:v.cpu().numpy()for k,v in red.items()})
    source={k:np.stack([a[k]for a in record])for k in record[0]}
    for view in (*VIEWS,*NAMES):
        z=compute(source,view,seed,d,device)
        raw=np.stack([z,z*1.23,z*.93])
        a,b,c=evaluate(view,"fixed",14,raw,FAKE)
        assert len(a)==5*len(names(view))and len(b)==5*(1+len(groups(view,FAKE)))
        if view in VIEWS:
            assert len(c)==8*len(b) and len(deletion(source,view,14,"fixed","X"))==n
        else:assert not c
        if view=="decision":
            for j in (0,1,9,len(seed)-1):
                obs=np.repeat(np.arange(n),d[j].astype(int))
                repeat=np.repeat(np.arange(8),(seed[j]*8).astype(int))
                truth=source["target"][0,obs].sum(0)
                comps=[]
                for k in repeat:
                    counts=source["frequency"][k,obs].sum(0)
                    prior=counts/counts.sum()
                    loss=source["fixed"][k,obs].sum(0)
                    comps.append(prior@loss/truth)
                np.testing.assert_allclose(z[j,EXPANDED.index("Matched")],np.mean(comps,0))
    # The shared rival must be selected after taking the macro, not before.
    fake=np.ones((3,32,len(MODEL),2))*1.25
    fake[:,:,0]=.91
    fake[0,:,1]=.7
    fake[1:3,:,2]=.8
    rows=evaluate("paid","time",4,fake,FAKE)[1]
    q={r["reference"]:r for r in rows if r["panel"]=="Three"}
    assert q["Single"]["low"]>0. and q["Envelope"]["high"]<0.
    print("stats66 passed",len(ALL),q["Single"]["other"],q["Envelope"]["other"],flush=True)


if __name__=="__main__":run(sys.argv[1])
