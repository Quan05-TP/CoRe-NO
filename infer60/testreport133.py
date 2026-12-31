"""Synthetic aggregation and point comparison test, no reserve response."""
from pathlib import Path
import sys,numpy as np
from . import report133 as f
from . import test133 as prior
r=f.r
e=f.e


def check(home):
    labels=r.lock.readers(home)
    gen=np.random.default_rng(2231)
    values=[]
    for i,p in enumerate(e.P):
        n,t=11+i,4
        view=np.arange(n)
        z=dict(cluster=view,run=view,alt=view,initial=view,ticks=np.tile(np.arange(t),(n,1)))
        q=gen.uniform(.2,1.,(n,t))
        den=gen.uniform(.1,1.,(n,3))
        den[:,0]=q.sum(-1)
        detail=gen.uniform(.1,1.,(n,8,3,6,len(r.DETAIL)))
        detail[...,-1]=0.
        detail[...,:4,-1]=1.
        num=gen.uniform(.1,1.,(n,8,3,3,len(labels)))
        num[...,labels.index("Zero")]=den[:,None,None]
        z.update(num=num,den=den,qnorm=q,audit=np.zeros((8,3)),
                 details=detail,time=gen.uniform(.1,1.,(n,t,8,len(r.WATCH))))
        values.append(z)
    score,ref,points=f.scores(values,labels,14)
    pop,tc,coverage=f.details(values,14)
    for j in (0,2,4,6):
        cfg=e.CONFIGS[j]
        data=e.resample(values,labels,cfg,draws=3)
        for row in data:
            if row["panel"].startswith("Omit"):continue
            key=(*cfg[1:],row["panel"],row["quantity"])
            np.testing.assert_allclose(points[key],row["point"],atol=1.e-12)
    print("verified aggregation",len(score),len(ref),len(pop),len(tc),len(coverage),flush=True)


if __name__=="__main__":
    home=Path(sys.argv[1])
    prior.run(home)
    check(home)
