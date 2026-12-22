"""Twin-depth exterior stations for measuring propagation across distance.

A delayed waveform is ambiguous without knowing whether it is leaving or
entering the hole. At four faces, compare the trace at the blind boundary
and one or two cells farther out. Direction and speed remain latent.
"""
import numpy as np
from . import layout,plans
from .layout import LAGS,CENTER

def near(edge,d):
    x,z=edge
    dx=-1 if x==4 else 1 if x==15 else 0
    dz=-1 if z==4 else 1 if z==15 else 0
    return (x+d*dx,z+d*dz)
fresh=np.array([(x,z)for z in (4,15)for x in (8,9,10,11)]+
               [(x,z)for x in (4,15)for z in (8,9,10,11)])
SITES=np.unique(np.array([near(p,d)for p in np.vstack([fresh,layout.SITES])for d in (0,1,2)]),axis=0)
PICK=(40-np.array(LAGS))[:,None]*400+(SITES[:,0]*20+SITES[:,1])[None,:]
if ((SITES>=5)&(SITES<15)).all(1).any():raise ValueError("blind zone sample")
def distant(sites,d):
    return np.array([near(p,d)for p in sites])

def menu():
    g=plans.grid
    result={}
    def add(name,*arrays):
        seq=dict.fromkeys(tuple(p)for p in np.vstack([g(plans.cross,(0,1)),*arrays,
                        g(fresh,(0,1,4,8)),g(fresh,(16,24,32))]))
        a=np.array(list(seq)[:75])
        if not any(set(map(tuple,z))==set(map(tuple,a)) for z in result.values()):
            result[name]=a
    four=np.array([(9,4),(10,15),(4,10),(15,9)])
    eight=plans.cross
    thermal=plans.top
    for d in (1,2):
        for key,pts in (("Compass",four),("Normal",eight),("Thermal",thermal)):
            bands=np.stack([pts,distant(pts,d)],1).reshape(-1,2)
            for nm,t in [
                ("Now",[0,1,2,3,4,5,6,7,8]),("Short",[0,2,4,6,8,1,3,5,7]),
                ("Retarded",[16,24,32,8,40,0,1,2]),
                ("Staggered",[14,20,26,32,18,24,30,36]),
                ("Arrival",[12,16,20,24,28,32,36,40])]:
                add(key+str(d)+nm,g(bands,t))
    for nm,pts in (("Edge",fresh),("Sides",eight),("Plates",thermal)):
        for it,t in enumerate([[0,1,2,3,4,5,6,7,8],[16,24,32,8,40,0,1,2,4],
                    [14,20,26,32,18,24,30,36], [12,16,20,24,28,32,36,40]]):
            add(nm+str(it),g(pts,t))
    return result
MENU=menu()
NAMES=tuple(MENU)
PLANS=np.stack(list(MENU.values()))
INDEX=np.array([[LAGS.index(-t)*len(SITES)+np.where((SITES==[a,b]).all(1))[0].item()
                    for a,b,t in p]for p in PLANS])
def compress(stack,truth):
    import torch
    ix=torch.as_tensor(PICK.flatten(),device=stack.device)
    z=stack.flatten(1).index_select(1,ix).reshape(len(stack),len(LAGS),len(SITES))
    y=(stack[:,42,8:12,8:12]-stack[:,41,8:12,8:12]).flatten(1)
    return dict(x=z,y=y,truth=truth)
