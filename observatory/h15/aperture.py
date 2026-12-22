"""Spacetime sensor geometries for a second acquisition study.

A 16-reading common pilot, then 59 readings. The test curator slices a
single plan after the policy chooses. A plan never uses a solver label.
"""
import numpy as np
from . import plans,paired
from .layout import LAGS

def make():
    result={}
    g=plans.grid
    top=plans.top
    cross=plans.cross
    outer=paired.distant(cross,1)
    def add(name,*v):
        seq=dict.fromkeys(map(tuple,np.vstack((g(cross,[0,1]),*v,g(cross,[8,16,24,32,40]),
                   g(paired.fresh,[0,1,4,8])))))
        a=np.array(list(seq)[:75])
        assert len(a)==75
        result[name]=a
    for nm,t in (("Train",[16,24,32,40,8]),("Pulse",[12,18,24,30,36]),("Dense",[16,20,24,28,32])):
        add("Across"+nm,g(paired.fresh,t))
        add("Sparse"+nm,g(cross,t),g(outer,t[1:]))
    # Sample the anticipated characteristic cone at 3 radial offsets.
    for nm,t in (("Fast",[16,24,32]),("Slow",[24,32,40]),("Mid",[20,26,32])):
        path=np.vstack([g(paired.distant(cross,j),[lag]) for j,lag in enumerate(t)])
        add("Cones"+nm,path,g(cross,[8,16,24,32,40]),g(outer,[8,16,24,32,40]))
        add("Pairs"+nm,g(cross,t),g(outer,t),g(cross,[8,16,24,32,40]))
    # Sampling over vertical scales, with time increments resolved at two depths.
    for nm,t in (("Slow",[0,2,4,8]),("Now",[0,1,2,4]),("Span",[0,2,4,6])):
        add("Tongue"+nm,g(top,t),g(paired.distant(top,1),t),g(paired.distant(top,2),t))
        add("Deck"+nm,g(plans.vert,t),g(paired.distant(top,1),[0,2,4,8]))
        add("Jet"+nm,g(top,t),g(paired.distant(top,2),t),g(paired.distant(top,1),t))
    for name in result:
        assert all(-t in LAGS for x,z,t in result[name])
    return result
MENU=make()
