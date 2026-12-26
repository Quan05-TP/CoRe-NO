"""Model directional alternatives to a time-refreshed spatial field.

The integral over a Gaussian distribution of displacements is exact
for a Gaussian spatial field. The velocity scales with correlation
length, which is unknown in pixel units. Coordinate axes have no
prescribed relationship to a direction of gravity.
"""
import numpy as np


def dictionary(xyz,which="sweep"):
    diff=(xyz[:,None]-xyz[None]).reshape(-1,3).astype(float)
    r,t=np.unique(diff,axis=0,return_inverse=True)
    dx,dy,dt=r.T
    rows=[]
    labels=[]
    angle=np.arange(8)*(np.pi/4.)
    unit=np.c_[np.cos(angle),np.sin(angle)]
    sizes=(.72,1.36,2.58,4.89,9.28,17.62)
    levels=(.021,.096,.34,1.03)
    if which=="fine":
        levels=(.008,.038,.17,.76)
    velocities=np.vstack([u*unit for u in levels])
    a,b=velocities.T[:,:,None]
    speed=np.hypot(a,b)
    width=.022+speed*.49
    smooth=1.+(width*dt)**2
    for l in sizes:
        d2=(dx/l-a*dt)**2+(dy/l-b*dt)**2
        rows.append(np.exp(-.5*d2/smooth)/smooth)
        labels.extend((1,l,u,v)for u,v in velocities)
        for spread in (0.,.068,.47,1.22):
            scale=1.+(spread*dt)**2
            rows.append((np.exp(-.5*(dx**2+dy**2)/(l*l*scale))/scale)[None])
            labels.append((2,l,spread,0.))
        rows.append(((dt==0.)*np.exp(-.5*(dx**2+dy**2)/(l*l)))[None])
        labels.append((0,l,0.,0.))
    raw=np.vstack(rows)[:,t.reshape(-1)]
    return raw.reshape(-1,len(xyz),len(xyz)),np.array(labels)
