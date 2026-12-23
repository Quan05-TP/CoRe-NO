"""Boundary current and cross-distance evidence from the purchased scalars.

The local transport direction and a cross-corridor phase lead are two
different statistics. Never substitute a lead for a measured derivative.
"""
import numpy as np
import torch
from ..h15 import reader
from .modes import transforms


def sampling(plan,g):
    """Project the near, outer and opposite rows to a common oriented basis.

    For each oriented side, use only simultaneous pairs. Missing samples
    are represented by zero linear operators with an explicit support mask.
    """
    tables=[]
    for M in transforms(g):
        p=(plan[:,:2]-9.5)@M.T+9.5
        ref={(int(u),int(d),int(t)):i for i,((u,d),t)in enumerate(zip(p,plan[:,2]))}
        def index(u,d,t):
            ix=ref.get((u,d,t))
            a=np.zeros(75)
            if ix is not None:a[ix]=1.
            return a
        rows=[]
        for u in range(7,13):
            # The orientation frame uses the *near* row at y=4.
            a,b,c,d,e,f=[index(u,j,t)for j in (4,3,15)for t in (0,-1)]
            def pair(x,y):
                if x.sum()and y.sum():return x-y
                return x*0.
            front=pair(a,b)
            back=pair(c,d)
            opposite=pair(e,f)
            normal=(pair(a,c)+pair(b,d))*.5
            second=None
            for t in (-2,-3,-4,-8,-12):
                prior=index(u,4,t)
                if b.sum()and prior.sum():
                    second=pair(b,prior)/(-1.-t)
                    break
            if second is None:second=front*0.
            rows.append([front,back,opposite,normal,second])
        tables.append(rows)
    table=np.asarray(tables)
    if np.max(abs(table.sum(-1)))>1.e-8:raise ValueError("offset")
    return torch.tensor(table,dtype=torch.float32)


def estimates(z,linear,g):
    # [batch, orientation, transverse station, measured variable]
    vals=(z@linear).view(len(z),g,6,5)
    d,u,v,n,h=vals.unbind(-1)
    def cross(a,b):return (a*b).sum(-1)
    # Relative rate, oriented signed current and inter-row coherence.
    r=[cross(t,t)for t in (d,u,v,n,h)]
    def co(a,b,i,j):
        return cross(a,b)*torch.rsqrt((r[i]+1.e-6)*(r[j]+1.e-6))
    dd,uu,vv,nn,hh=r
    # PDE u_t = -c u_n gives positive -u_t u_n for an entering front.
    # Use the midpoint velocity centered at half a spatial step.
    q=(d+u)*.5
    current=-cross(q,n)*torch.rsqrt((cross(q,q)+1.e-6)*(nn+1.e-6))
    lean=(dd-vv)/(dd+vv+1.e-6)
    lag=(dd-hh)/(dd+hh+1.e-6)
    slope=(dd-uu)/(dd+uu+1.e-6)
    return torch.stack((current,co(d,u,0,1),co(d,v,0,2),co(d,h,0,4),
                        lean,lag,slope,.17*(dd+1.e-6).log()),-1)
