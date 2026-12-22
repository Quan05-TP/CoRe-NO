"""Only the curator and a source-only fitting pass have access to the archive."""
import numpy as np
from .layout import SITES,APERTURE,PAIR,RING,LAGS,CENTER

top=np.array([(i,j)for j in (4,15)for i in (8,9,10,11)])
side=np.array([(x,j)for x in (4,15)for j in (7,9,10,12)])
cross=np.array([(i,j)for j in (4,15)for i in (8,11)]+[(i,j)for i in (4,15)for j in (9,10)])
vert=np.array([(i,j)for j in (4,15)for i in (7,8,9,10,11,12)])
extra=np.array([[4,9],[15,10],[4,10]])
circle=np.concatenate((top,side))
def grid(sites,times):
    return np.array([(a,b,-t)for t in times for a,b in sites],int)
def idx(plan):
    return np.array([LAGS.index(-t)*len(SITES)+np.where((SITES==[a,b]).all(1))[0].item()
                     for a,b,t in plan])
def design():
    # All begin with an identical 16-value pilot.
    first=grid(cross,(0,1))
    result={}
    def add(name,*pts):
        seq=dict.fromkeys(tuple(g)for g in np.vstack([first,*pts,grid(circle,range(9))]))
        layout=np.array(list(seq)[:75])
        if not any(set(map(tuple,layout))==set(map(tuple,z))for z in result.values()):
            result[name]=layout
    times={"Close":(0,1,2,3,4),"Fast":(0,1,2,4,8),"Hybrid":(0,1,8,16,24),
           "Long":(0,1,16,24,32),"Comb":(0,8,16,24,32),"Early":(8,16,24,32,40),
           "Adjacent":(0,1,2,24,26),"TwoBand":(0,1,12,18,24),
           "Delta":(0,1,16,18,28),"Flight":(12,18,24,30,36)}
    for title,T in times.items():
        for nm,p in (("Four",circle),("Plate",vert),("Line",PAIR),("Plan",APERTURE)):
            add(nm+title,grid(p,T))
    for nm,T in [("short",range(9)),("long",[0,1,4,8,14,18,22,26,30,34,38]),
                 ("comb",[0,1,2,4,6,8,16,24,32,40]),
                 ("path",[0,1,12,16,20,24,28,32,36,40]),
                 ("plume",[0,1,2,3,4,5,6,7,8,10])]:
        for name,st in (("Axial",cross),("Vertical",top)):
            add(name+nm,grid(st,T))
    return result

MENU=design()
NAMES=tuple(MENU)
PLANS=np.stack(list(MENU.values()))
INDEX=np.stack([idx(plan)for plan in PLANS])
if len(set(map(tuple,INDEX)))!=len(PLANS):
    raise ValueError("duplicate layouts")
def select(x,k):
    return x.reshape(len(x),-1)[:,INDEX[k]]
