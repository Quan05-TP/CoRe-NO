"""Paired cross-family statistics. Single commitment for all 4 panels."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from . import analysis as S,forward as F,statistics as Z,audit as A


def inputs(home,report):
    h={}
    a={}
    for name in ("Pressure","Porous"):
        row=A.R.read(report/name/"manifest.json")
        meta,d=A.receive(home/("Summary51"+name+".zip"),row["digest"])
        assert meta["commitment"]==row["commitment"]
        assert meta["record"]["archive"]["archive"]==name
        h[name]=meta
        a[name]=d
    p,q=(h[k]["record"]["training"] for k in h)
    assert p==q
    return a


def combined(data):
    rng=np.random.default_rng(465378)
    seeds=S.draw(rng,8)
    # Each physical family is resampled independently of the other.
    # Settings of the two planes or pressure generators use the same
    # cluster multiplicities. All four panels use the same seed draw.
    units={n:S.draw(np.random.default_rng(50117+n),n)for n in (6,128)}
    rows=[]
    names=[k for _,k in S.IDS]
    for c,clock in enumerate(S.G.CLOCKS):
        for j in range(3):
            blocks=[]
            for key in ("Pressure","Porous"):
                x=data[key]["cost"][c,:,:,j].reshape(8,len(S.IDS),-1)
                n,m=Z.MULT[key]
                assert n==m
                for i in (0,n):
                    blocks.append(S.paired(x[:,:,i:i+n],seeds,units[n]))
            avg=sum(blocks)*.25
            main=avg[:,S.I]
            for pool in ("same","variants","h50","h49","strong"):
                idx=S.POOLS[pool]
                name,a=S.leader(avg,idx)
                front=[S.leader(u,idx)for u in blocks]
                family=[S.leader((blocks[i]+blocks[i+1])*.5,idx)for i in (0,2)]
                for k,r,u in (("common",name,a),("family","|".join(p for p,_ in family),sum(q for _,q in family)*.5),
                              ("panel","|".join(p for p,_ in front),sum(q for _,q in front)*.25)):
                    rows.append(dict(clock=clock,delay=j,rule=k,pool=pool,winner=r,**S.gain(main,u)))
            for i,name in enumerate(names):
                rows.append(dict(clock=clock,delay=j,rule="paired",pool="action",
                                 winner=name,**S.gain(main,avg[:,i])))
    return rows


if __name__=="__main__":
    import sys
    root=Path(sys.argv[2])
    with threadpool_limits(1):
        rows=combined(inputs(Path(sys.argv[1]),root))
        S.write(root,"combined",rows)
        for r in rows:
            if r["pool"]=="same" and r["rule"]=="panel":print(r)
