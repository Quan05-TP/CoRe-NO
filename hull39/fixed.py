"""Hold the number of physical positions and the scalar count fixed."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import plane as P,design as D


def run(base,dest):
    rows=[]
    with threadpool_limits(1):
        cases,names,_,tangents=P.study(base)
        site=P.GRID[:,:2]
        old=set(map(tuple,site[P.FIXED]))
        allowed=np.array([i for i,s in enumerate(site)if tuple(s)in old])
        n=len(site)
        price=np.full(n,2.)
        price[P.FIXED]=1.
        for level in (.1,.5):
            fixed,_,_=D.design(cases,level,required=P.START,allowed=allowed)
            assert fixed is None
            opts=dict(required=P.START,sites=site,limit=20,readings=75,price=price)
            ids,cuts,hist=D.design(cases,level,**opts)
            assert ids is not None and len(ids)==75 and len(np.unique(site[ids],axis=0))==20
            print("cost",len(np.setdiff1d(ids,P.FIXED)),level,len(hist),len(cuts),
                  np.setdiff1d(ids,P.FIXED),np.setdiff1d(P.FIXED,ids),flush=True)
            for name,c in zip(names,cases):
                key,index,period,offset=name
                if key in ("sound","transport"):h,b=P.modes(key,index,period)
                else:h,b,_=tangents[index*2+int(key.endswith("V"))]
                again=P.triple(h,b,ids,offset,absolute=c.err)
                assert D.verify([again],ids,level)[0]<1.e-8
                amp=lambda u:np.mean(u.y**2)**.5
                rows.append(dict(floor=level,changes=len(np.setdiff1d(ids,P.FIXED)),sites=20,
                    schedule=" ".join(map(str,ids)),family=key,index=index,period=period,
                    mode=offset,guaranteed=D.verify([c],ids,level)[0],
                    ratio=amp(again)/amp(c),remaining=amp(again),initial=amp(c),
                    peak=np.ptp(again.x[:,ids],axis=0).max()))
        P.save(dest/"equal.csv",rows)
