"""Attach physical time coordinates to the fixed packet order.
The old network always sees 4,060 entries. Repeated spacetime values
cost one measurement and are downweighted in the inverse problem.
"""
import numpy as np,torch
from functools import lru_cache
from . import layout74 as l,state164 as m


@lru_cache(None)
def layout(g):
    coord=l.past(g)[0].copy()
    t=coord[:,2].copy()
    j=(t-1)//5
    assert np.all((j>=0)&(j<5)) and np.all((t-1)%5<=2)
    coord[:,2]=2*j+(t-1)%5
    assert coord[:,2].min()==0 and coord[:,2].max()==10
    unique,idx,inverse=np.unique(coord,axis=0,return_index=True,return_inverse=True)
    assert np.array_equal(unique[inverse],coord)
    assert np.min(np.max(np.abs(unique[:,:2]+.5),axis=1))>=g+1.5
    return coord,unique,idx,inverse


@lru_cache(None)
def geometry(g,band,device,period):
    order,H,t,Q,dt,k,F,front=m.geometry(g,band,device,period)
    coord,_,idx,_=layout(g)
    j=idx[np.argsort(coord[idx,2],kind="stable")]
    # Explicitly index the design for the newly chosen history clock.
    j=torch.as_tensor(j,device=device)
    age=torch.as_tensor(coord[:,2],device=device,dtype=t.dtype)[j]
    H=H[torch.argsort(order)[j]]
    n=int((age<=8).sum())
    assert n<len(age) and age[-1]==10
    return j,H,age,Q,dt,k,F,n


def verify(h,g):
    coord,u,idx,inv=layout(g)
    ids=torch.as_tensor(idx[inv],device=h.device)
    return torch.equal(h,h[:,ids])
