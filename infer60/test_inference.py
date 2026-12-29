"""Check the estimator against explicit resampling without any archive access."""
from pathlib import Path
import numpy as np
from .inference import draw,counts,DRAWS,PRNG,ACTIONS,SLOTS,grouped,evaluate,labels,GRID,STEMS
from .registry import N
from .reduce import TRACKS


def run():
    rng=np.random.default_rng(276)
    s,k,r=8,16,9
    m=len(ACTIONS)
    j=ACTIONS.index("Matched")
    who=rng.integers(N,size=(s,r*k))
    fixed=rng.gamma(1.5,size=(s,r*k,N,2))
    y=rng.gamma(2.,size=(r*k,2))
    opt=rng.gamma(1.3,size=(s,r*k,m,2))
    size=np.eye(N)[who]
    opt[:,:,j]=(size.mean(1,keepdims=True)[...,None]*fixed).sum(2)
    samples=counts()
    mean=draw((grouped(opt,k),y.reshape(k,r,2).sum(1),(grouped(size,k),grouped(fixed,k))),
              samples,device="cpu")
    for row in (0,2,8,10,384,10008):
        obs=np.repeat(np.arange(k),samples[-1][row].astype(int))
        seeds=np.repeat(np.arange(s),np.rint(s*samples[0][row]).astype(int))
        idx=(obs[:,None]*r+np.arange(r)[None]).ravel()
        table=opt[seeds][:,idx].copy()
        for u,a in enumerate(seeds):
            table[u,:,j]=(size[a,idx].mean(0)[:,None]*fixed[a,idx]).sum(1)
        target=table.mean(0).sum(0)/y[idx].sum(0)
        np.testing.assert_allclose(target,mean[row],atol=1.e-11)
    print("matched replay pass",flush=True)
    # Two specialists exchange rank. A common alternative loses on both
    # panels in aggregate against the specialist envelope.
    v=np.ones((5,DRAWS+9,len(labels("paid")),2))
    v[:,:,0]=.81
    for i in range(5):v[i,:,i+1]=.65
    _,rows,_=evaluate(v,"time",14,"paid",STEMS)
    macro={r["reference"]:r for r in rows if r["panel"]=="Macro"}
    assert macro["Envelope"]["low"]<0<macro["Single"]["low"]
    print("strict envelope pass",flush=True)
    for view in ("decision","native"):
        methods=len(labels(view))
        v=np.ones((1,DRAWS+9,methods,2))
        rank,_,_=evaluate(v,"fixed",8,view,("Maxwell",),False)
        assert len(rank)==methods
    print("inference pass",flush=True)


if __name__=="__main__":run()
