"""Implicit uniform or actual elapsed clock for identical public inputs."""
import numpy as np


def offsets(times,layout,lag):
    """Return native clock and ratios of consecutive measured/target durations.

    The common unit is the mean observed duration per native step. Only
    requested forecast times extend beyond the last measurement. For
    lag 0 and lag 1, unused future durations are padded with that mean.
    No measured times or values after the requested horizon are needed.
    """
    times=np.asarray(times,dtype=np.float64)
    assert times.ndim==2 and times.shape[1]>=11
    if not np.isfinite(times).all()or not (np.diff(times,axis=1)>0.).all():
        raise ValueError("non-increasing clock")
    end=times.shape[1]-1-lag
    stamps=np.asarray(layout.times())+end
    observed=np.diff(times[:,stamps],axis=1)
    dt=observed.mean(1)/layout.step
    ratios=np.ones((len(times),7),dtype=np.float64)
    ratios[:,5-layout.frames:4]=observed/(dt[:,None]*layout.step)
    ratios[:,4:5+lag]=np.diff(times[:,end-1:end+lag+1],axis=1)/dt[:,None]
    assert (ratios>0.).all()
    return dt,ratios


def encode(values,code,times,layout,lag):
    dt,factor=offsets(times,layout,lag)
    columns=np.broadcast_to(code,(len(times),))
    packet=np.column_stack([values,columns,dt,factor]).astype("f")
    assert packet.shape==(len(values),84)and np.isfinite(packet).all()
    return packet
