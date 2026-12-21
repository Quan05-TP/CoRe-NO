"""Per-trajectory scale calibration using reserved source examples only."""
import math
import numpy as np

CENTER=np.arange(100).reshape(10,10)[3:7,3:7].ravel()


def quantile(values, level=.9):
    values=np.asarray(values,dtype=float)
    if not (0<level<1) or values.ndim!=1 or len(values)<10 or not np.isfinite(values).all():
        raise ValueError("invalid calibration draw")
    k=math.ceil(level*(len(values)+1))
    if k>len(values):
        raise ValueError("too few calibration samples")
    return float(np.sort(values)[k-1])


def radii(ratios,scale):
    # Repeat for two source domains and take the larger order statistic.
    # No coverage guarantee is implied on a different, unseen target family.
    if ratios.shape!=(48,100) or scale.shape!=(64,100):
        raise ValueError("wrong calibration shape")
    if (ratios<0).any() or not (scale>0).all() or not np.isfinite(scale).all():
        raise ValueError("positive scales required")
    out={}
    for name,ids in [("center",CENTER),("field",np.arange(100))]:
        scores=ratios[:,ids].max(1)
        q=max(quantile(sample) for sample in np.split(scores,2))
        out[name]=q*scale
    return out


def residual_ratio(pred,y,scale):
    err=pred-y
    return abs(err[:,1]-err[:,0])/scale.clip(1.e-8)
