"""Fit a continuous propagation scale without the development grid period."""
import torch
from . import scale99 as s, reconcile98 as r, generator81 as gen
from .design80 import rms,ctr

LENGTH=(142.,157.,177.)


def read(h,q,g,batch=2):
    blocks=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        candidates=[s.estimate(a,b,g,L,pair) for pair in (False,True) for L in LENGTH]
        z,v,L=[torch.stack(x,2 if j<2 else 1) for j,x in enumerate(zip(*candidates))]
        blocks.append((z,v,L))
    return tuple(map(torch.cat,zip(*blocks)))


def profile(z,v,L,q,g):
    unit=rms(ctr(gen.packet(q,g)[1]))
    y,a,diag=r.profiler(z,v,unit)
    pick=(diag[...,12]+3*diag[...,13]).long()
    return y,a,diag,L.gather(1,pick)
