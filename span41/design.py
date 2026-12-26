"""Design at 67+8 reports. Independent diagnostic, no reserved queries.

The 67-report prefix includes 12 readings at time zero. The next
eight can only be made at time zero. We consider a finite-dimensional
smooth temperature perturbation at fixed, unknown velocity. No channel,
clock, state or per-case linearization is an input to the deployable
policies. Those quantities enter the offline calculation of local
observability at held-out states.
"""
import json
import numpy as np
import torch
from . import ambiguity as M,rolls


REGIMES=((8.e5,2200),(1.4e5,2150),(1.3e4,2310))
SCALES=(20,30,60)
TIMES=(6,15,30)
SEEDS=(411003,417413,415091)


def specification():
    for role,seed in enumerate(SEEDS):
        for j,(ra,burn) in enumerate(REGIMES):
            for nz in SCALES:
                for steps in TIMES:
                    yield role,seed+103*j,ra,burn,nz,steps


def path(dest,key):
    phase,seed,ra,burn,nz,steps=key
    return dest/f"lin_{phase}_{seed}_{int(ra)}_{nz}_{steps}.npz"


def assemble(s,initial,nz,steps):
    A,B,C,e,p,_=M.operator(s,initial,nz,steps,r=9,m=11,chunk=12)
    x=M.observe(s,initial,e[:1]*0.,p,nz,steps,False)[0,:75]
    i=torch.where(p[:75,2]==0)[0]
    assert len(i)==20
    keep=torch.ones(75,device=i.device,dtype=torch.bool)
    keep[i[-8:]]=False
    mask=p[107:,2]==0
    loc=torch.cat((p[:75][~keep],p[107:][mask]))
    avail=torch.cat((A[~keep],C[mask]))
    assert len(avail)==288 and len(set(map(tuple,loc.tolist())))==288
    assert ((loc[:,2]==0)&(((loc[:,:2]<5)|(loc[:,:2]>=15)).any(1))).all()
    assert len(set(map(tuple,p[:75][keep].tolist()))&set(map(tuple,loc.tolist())))==0
    return {k:v.numpy()for k,v in dict(visible=x[keep],prefix=p[:75][keep],pos=loc,
                a=A[keep],b=B,c=avail).items()}


@torch.no_grad()
def prepare(dest,roles=(0,1,2)):
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=True)
    states={}
    with M.threadpool_limits(2):
        for key in specification():
            f=path(dest,key)
            phase,seed,ra,burn,nz,steps=key
            if phase not in roles or f.is_file():continue
            if seed not in states:
                s=rolls.Layer(ra,.005,"cpu",(64,96),torch.float64)
                init=s.random(seed,1)
                past=None
                for _ in range(burn):init,past=s.step(init,past)
                states[seed]=(s,init)
            s,init=states[seed]
            z=assemble(s,init,nz,steps)
            assert all(np.isfinite(v).all()for v in z.values())
            tmp=f.with_suffix(".tmp")
            with tmp.open("wb")as w:np.savez(w,**z)
            tmp.replace(f)
            print("tangent",key,flush=True)
