"""Frozen measurement geometry for natural archives and the independent thermal layer."""
from functools import lru_cache
import itertools
import numpy as np
from .geometry import TEST, ACTIVE, CORE, CROSS, PRIMARY, UNSEEN, LONG

NAMES=("Inclusion","Interface","Buoyant","Layer","Euler","Planet")
GROUPS=("Acoustic","Buoyant","Layer","Euler","Planet")
WEIGHTS=np.asarray([.1,.1,.2,.2,.2,.2])
CODES={s:j for j,s in enumerate(NAMES)}
PITCHES={"Inclusion":(1,3,6),"Interface":(1,3,6),"Buoyant":(1,2,3),
         "Layer":(1,),"Euler":(1,3,6),"Planet":(1,3,6)}
GASES=("1.13_C3H8_16","1.22_C2H6_15","1.33_H2O_20","1.365_Dry_air_1000",
       "1.3_CO2_20","1.404_H2_100_Dry_air_-15","1.453_H2_-76",
       "1.4_Dry_air_20","1.597_H2_-181","1.76_Ar_-180")
GAS_EPISODES=24
THERMAL=tuple(itertools.product((24000,42000,72000,116000,156000,192000),
                                 (.8,1.4,2.2,3.5),range(2)))
SIZES={"Inclusion":100,"Interface":100,"Buoyant":19,"Layer":len(THERMAL)//2,
       "Euler":GAS_EPISODES,"Planet":40}
GRID={"Inclusion":(256,256),"Interface":(256,256),"Buoyant":(128,128),
      "Layer":(96,49),"Euler":(512,512),"Planet":(256,512)}
# File store order is canonical. Never supply it as positional features.
SITES=tuple(sorted({q for l in TEST for q in l.sites()}))
assert len(SITES)==122 and not set(CORE)&set(SITES)


def centers(name,pitch):
    assert pitch in PITCHES[name]
    if name=="Layer":
        return tuple((i,24) for i in (12,36,60,84))
    if name=="Euler":
        return tuple(itertools.product((192,256,320),repeat=2))
    if name=="Planet":
        return tuple(itertools.product((64,128,192)if pitch<6 else (128,),(128,256,384)))
    w=GRID[name][0]
    if pitch*18>w//4:
        return ((w//2,w//2),)
    return tuple(itertools.product((w//4,w*3//4),repeat=2))


@lru_cache(maxsize=None)
def coords(name,pitch):
    cand=np.asarray(SITES+CORE)
    xy=np.asarray(centers(name,pitch))[:,None]+pitch*cand
    if name=="Layer":xy[:,:,0]%=96
    h,w=GRID[name]
    assert np.all(xy>=0.)and np.all(xy<np.array([h,w]))
    assert all(len(np.unique(z,axis=0))==len(z)for z in xy)
    return tuple(np.moveaxis(xy,2,0))


def select(name,raw,clock,pitch,unit,trajectory):
    # The central histories are not copied into the feature archive.
    u,v=coords(name,pitch)
    assert raw.shape==(11,*GRID[name])and np.isfinite(raw).all()
    assert clock.shape==(11,)and (np.diff(clock)>0.).all()
    n=len(u)
    x=raw[:,u[:,:-16],v[:,:-16]].transpose(1,0,2).astype('<f4')
    # Subtract in source precision before casting the target.
    y=(raw[-1,u[:,-16:],v[:,-16:]]-raw[-2,u[:,-16:],v[:,-16:]]).astype('<f4')
    t=np.broadcast_to(clock,(n,11)).copy().astype('<f8')
    index=np.column_stack([np.full(n,i)for i in (CODES[name],unit,pitch,trajectory)]+[np.arange(n)])
    assert x.shape==(n,11,122)and y.shape==(n,16)
    return x,t,y,index.astype('<i4')


def length(name):
    return sum(len(centers(name,p))for p in PITCHES[name])


def expected(name):
    return length(name)*{"Inclusion":100,"Interface":100,"Buoyant":19*16,
                         "Layer":len(THERMAL)*3*3,"Euler":len(GASES)*GAS_EPISODES,
                         "Planet":40}[name]


@lru_cache(maxsize=None)
def indices(layout):
    return np.asarray([SITES.index(q)for q in layout.sites()],dtype='i8')


def scope():
    cells=[]
    for l in TEST:
        for lag in (0,1,2):
            cells.append((l,lag,"clean"))
    for l in PRIMARY:
        for condition in ("noisy","missing"):
            cells.append((l,0,condition))
    assert len(cells)==len(set(cells))==99
    return tuple(cells)


def locate(layout):
    if layout in PRIMARY:return "main"
    if layout in LONG:return "long"
    if layout in UNSEEN:return "shift"
    if layout==CROSS:return "cross"
    raise ValueError(layout)


def descriptor(layout,lag,condition):
    return [locate(layout),layout.gap,layout.spacing,layout.step,lag,condition]


CELLS=scope()
