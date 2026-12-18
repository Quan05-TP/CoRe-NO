"""Prospective sensor timing study on stipulated covariance laws only.

Keep the sites, last observed time, forecast times and 75 scalars fixed.
Earlier samples require longer history. No real test data are used.
"""
import json
import numpy as np
from candidate import physics
from evolve import panel
from . import bridge


def assess(times):
    t=np.asarray(times)
    if t.shape!=(5,) or t[-1]!=0 or not np.all(np.diff(t)>0):
        raise ValueError("need five increasing times ending at 0")
    xy=np.argwhere(panel.MASK)
    core=np.indices((4,4)).reshape(2,-1).T+8
    obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(t,15)))
    dst=np.column_stack((np.tile(core,(2,1)),np.repeat([1,2],16)))
    pos=np.vstack((obs,dst))
    coords,idx=np.unique((pos[:,None]-pos).reshape(-1,3),axis=0,return_inverse=True)
    y=bridge.outputs(len(pos),np.arange(75,len(pos)))[1]
    vals=[]
    for v,noise in physics._laws(coords.T.astype(float)):
        k=v[idx].reshape(len(pos),len(pos))+noise*np.eye(len(pos))
        g=bridge.gain(k,y,75)
        err=y-np.pad(g,((0,32),(0,0)))
        raw=np.sum(y*(k@y))
        risk=np.sum(err*(k@err))
        vals.append(float(1.-risk/raw))
    return dict(times=times,oscillatory=np.mean(vals[:32]),broadband=np.mean(vals[32:48]),
                columns=np.mean(vals[48:]))


def summary():
    windows=[[-4,-3,-2,-1,0],[-8,-6,-4,-2,0],[-16,-12,-8,-4,0],
             [-32,-24,-16,-8,0],[-16,-8,-4,-1,0],[-32,-16,-8,-1,0]]
    return [assess(times) for times in windows]


if __name__=="__main__":
    print(json.dumps(summary(),indent=2))
