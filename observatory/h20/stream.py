"""A scalar can only be read at its chosen index. No normalization before reveal."""
from pathlib import Path
import numpy as np
from ..h19 import geometry

PLANS=geometry.PLANS
GRID=list(dict.fromkeys(tuple(p) for k in PLANS for p in geometry.PLACES[k]))
IDS={k:np.array([GRID.index(tuple(p))for p in geometry.PLACES[k]])for k in PLANS}
N=len(GRID)
PILOT=16
BUDGET=75
Y=16
D=N+Y
if N!=124 or any(tuple(v[:PILOT])!=tuple(range(PILOT)) for v in IDS.values()):
    raise RuntimeError("layouts")

def combine(a,b):
    x=np.empty((len(a),N),dtype=a.dtype)
    x[:,IDS[PLANS[0]]]=a
    x[:,IDS[PLANS[1]]]=b
    if not np.array_equal(x[:,IDS[PLANS[0]]],a)or not np.isfinite(x).all():
        raise ValueError("disagreement")
    return x

class Stream:
    def __init__(self,values):
        if values.ndim!=2 or values.shape[1]!=N:raise ValueError("candidate size")
        self._table=values
        self.batch=len(values)
        self.calls=[]
        self.row=np.arange(self.batch)
        self.used=np.zeros((self.batch,N),bool)

    def step(self,index):
        q=np.broadcast_to(index,(self.batch,))
        if not np.issubdtype(q.dtype,np.integer)or np.any(q<0)or np.any(q>=N):
            raise ValueError("index")
        if len(self.calls)>=BUDGET or self.used[self.row,q].any():
            raise ValueError("budget or repeated reading")
        if len(self.calls)<PILOT and (q!=len(self.calls)).any():
            raise ValueError("pilot")
        self.calls.append(q.copy())
        self.used[self.row,q]=True
        return self._table[self.row,q].copy()

    def receipt(self):
        if len(self.calls)!=BUDGET:raise ValueError("under budget")
        return np.column_stack(self.calls)


def fit_data(root,part="fit",replacement="pulse_regular"):
    from ..h19 import local
    a,b=[local.mini(root,k,"cpu",replacement=replacement)[part]for k in PLANS]
    out=[]
    for (x,y),(u,v) in zip(a,b):
        if not np.array_equal(y.numpy(),v.numpy()):raise ValueError("origins")
        out.append(np.column_stack((combine(x.numpy(),u.numpy()),y.numpy())))
    if len(out)!=12:raise ValueError("missing sources")
    return out

def history(folder):
    a,b=[np.load(folder/"development"/(k+".npz"))for k in PLANS]
    out={}
    for key in a.files:
        x,u=a[key],b[key]
        if not np.array_equal(x[:,BUDGET:],u[:,BUDGET:]):raise ValueError("development")
        out[key]=np.column_stack((combine(x[:,:BUDGET],u[:,:BUDGET]),x[:,BUDGET:]))
    a.close()
    b.close()
    return out

def center(x):
    pilot=x[:,:PILOT].astype(np.float64)
    offset=pilot.mean(1,keepdims=True)
    scale=np.maximum(np.sqrt(np.square(pilot-offset).mean(1,keepdims=True)),1e-10)
    return offset,scale
