"""Curriculum and equal-footing optimizer entry point."""
import torch
from escape30 import interface,budget,curriculum,rollout,scenes
from . import directions,scatter,stokes,boundary,carrier,crossflow,plates
MODE="Thermal1Now"

SHAPES=("Shape","Static","Weak","Invariance","Uniform","Exact","Radial",
        "NoMotion","NoLevel","NoTravel","NoPair","Free","NoDirection",
        "NoBands","Frozen","Fast","Compact")


def model(key,data=None):
    from . import march
    if key in march.KEYS:
        return march.build(MODE,key,data)
    if key in boundary.NAMES:
        return boundary.build(MODE,key,data)
    if key in SHAPES:
        return directions.build(MODE,key,data)
    return interface.build(MODE,"Escape."+key,data)


def fit(arm,seed,data,device="cuda",**opts):
    key=arm.split(".")[-1]
    fn=None
    def build():
        nonlocal fn
        net,fn=model(key,data)
        return net
    def loss(p,y,q,net):
        return fn(p,y,q,net)
    return budget.fit(build,loss,data,seed,device=device,**opts)


def populate(rows,sc,ad,st,transport):
    # Every member receives identical simulation rows. Interleaving at
    # the quartet level preserves both intervention axes.
    a,b,c=rows
    fill=curriculum.fill
    for j,x in enumerate(rows):
        fill(x,transport[j],16,7)
    fill(a,sc,8,2)
    fill(b,sc,8,5)
    fill(c,ad,4,1)
    fill(c,transport[1],16,6)
    fill(c,st,4,0)
    return rows


def diversify(rows,optical,rotating,box):
    # Interleave a directional and a non-directional field. For the
    # thermal bank preserve both age views and introduce independently
    # sampled transverse motion and three-dimensional dynamics.
    a,b,c=rows
    fill=curriculum.fill
    fill(a,optical,16,12)
    fill(b,optical,16,9)
    fill(c,rotating,16,3)
    fill(c,box,16,10)
    return rows


def integrated(rows,far=24576,slow=24576,hot=32768,light=32768,cells=4608):
    dev=rows[0].device
    with curriculum.exact():
        sc=scatter.generate(MODE,far,dev,3146075)
        ad=rollout.generate(MODE,slow,dev,3146077)
        st=stokes.generate(MODE,hot,dev,3146079)
        transport=scenes.bank(MODE,65536,dev,3146081)
        wave=carrier.generate(MODE,light,dev,3146083)
        mixing=crossflow.generate(MODE,light,dev,3146085)
        cell=plates.generate(MODE,cells,dev,3146087,h=16,batch=96)
        return diversify(populate([x.clone()for x in rows],sc,ad,st,transport),
                         wave,mixing,cell)
