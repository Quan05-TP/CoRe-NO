"""Pre-score checks. Supply synthetic cases without reading H110 responses."""
from pathlib import Path
import sys,numpy as np
from . import reduce133 as r, estimate133 as e


def run(home):
    labels=r.lock.readers(home)
    assert len(labels)==617 and len(r.pools(labels)["main"])==542
    k=labels.index(e.MAIN)
    rng=np.random.default_rng(414)
    z=rng.normal(size=(3,2,617,16))
    y=rng.normal(size=(3,2,16))
    z[...,0,:]=0.
    z[...,1,:]=y
    z[...,2,:]=y+3.
    y[0,0]=0.
    u,peak=r.numerators(z,y,r.independent(16))
    assert u.shape==(3,2,3,617) and peak<1.
    np.testing.assert_allclose(u[1:,:,0,2],0.,atol=1.e-14)
    assert u[0,0,:,0].sum()==0.
    d=np.abs(rng.normal(size=(3,2,len(r.lock.m.DIAG))))
    d[:,:,r.lock.m.DIAG.index("predicted")]=np.asarray(r.BINS+(1.,)).reshape(3,2)
    stat=r.diagnostic(y,z[:,:,1],z[:,:,0],d)
    np.testing.assert_array_equal(stat[:,:,-1].sum(0),np.ones(6))
    P=e.P
    data=[]
    for j,p in enumerate(P):
        n=2 if p=="Interface"else 11
        ids=np.repeat(np.arange(n),2)
        g=dict(cluster=ids,alt=ids,initial=ids*0,run=np.arange(len(ids)))
        w=np.arange(1.,1+len(ids))
        den=np.broadcast_to(w[:,None],(len(ids),3)).copy()
        num=np.ones((len(ids),8,3,3,len(labels)))*w[:,None,None,None,None]
        num[...,k]*=.75
        g.update(num=num,den=den)
        data.append(g)
    def estimate(source):
        table=[]
        for config in e.CONFIGS:table.extend(e.resample(source,labels,config,draws=30))
        return e.classify(table)
    first=estimate(data)
    assert first["wins"]==4 and first["with_chronology"]
    for v in data:v["num"][...,k]=v["num"][...,0]
    tie=estimate(data)
    assert tie["wins"]==0 and not tie["multisystem"]and not tie["usable"]
    # In the 2-cluster source one cluster has zero target mass.
    # Retain its positive errors and count draws with no denominator.
    data[3]["den"][:2]=0.
    check=e.resample(data,labels,e.CONFIGS[0],draws=100)
    q=next(v for v in check if v["panel"]=="Interface"and v["quantity"]=="main_margin")
    assert 0<q["missing"]<100
    print("synthetic",peak,"wins",first["wins"],"tie",tie["wins"],
          "zero-denominator draws",q["missing"],flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
