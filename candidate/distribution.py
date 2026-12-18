"""Post-score ensemble diagnostics in the physical units of a single task.

Each seed and trajectory defines one discrete distribution. Scores are
averaged over those distributions, without pooling draws across seeds.
Neither the target nor these diagnostics are inputs to the predictor.
"""

import numpy as np


def _ratio(a,b):
    return float(a/b) if b>0 else None


def _gain(a,b):
    return float(100*(1-a/b)) if b>0 else None


def _rms(x):
    return np.sqrt(np.mean(np.square(x),axis=-1))


def _interval(v,w):
    """Inverted discrete CDF at 5% and 95%, independently per coordinate."""
    order=np.argsort(v,axis=2,kind="stable")
    values=np.take_along_axis(v,order,axis=2)
    mass=np.take_along_axis(w[...,None],order,axis=2)
    cdf=np.cumsum(mass,axis=2)
    def quantile(q):
        i=(cdf>=q).argmax(axis=2,keepdims=True)
        return np.take_along_axis(values,i,axis=2).squeeze(2)
    return quantile(.05),quantile(.95)


def _metrics(v,w,t):
    # Subtract a common origin before mixing. This retains small differences
    # when every ensemble member is close to a large constant offset.
    s,n,k,d=v.shape
    y=t[None]
    origin=v[:,:,0]
    offsets=v-origin[:,:,None]
    point=origin+(offsets*w[...,None]).sum(2)
    uniform=origin+offsets.mean(2)
    point_error=_rms(point-y)
    uniform_error=_rms(uniform-y)
    distance=_rms(v-y[:,:,None])
    oracle=distance.min(2)
    es=(w*distance).sum(2)
    es_uniform=distance.mean(2)
    # The factor of one half in the population energy score cancels the
    # two equal off-diagonal contributions per unordered pair.
    for i in range(k):
        for j in range(i):
            pair=_rms(v[:,:,i]-v[:,:,j])
            es-=w[:,:,i]*w[:,:,j]*pair
            es_uniform-=pair/(k*k)
    lo,hi=_interval(v,w)
    width=(hi-lo).mean()
    target_rms=np.sqrt(np.mean(y*y))
    pred_rms=np.sqrt(np.mean(point*point))
    dot=np.mean(point*y)
    ratio=_ratio(np.mean((point-y)**2),target_rms**2)
    cos=_ratio(dot,target_rms*pred_rms)
    return dict(
        energy=float(es.mean()),uniform_energy=float(es_uniform.mean()),
        energy_gain_pct=_gain(es.mean(),es_uniform.mean()),
        point_rmse=float(point_error.mean()),oracle_rmse=float(oracle.mean()),
        uniform_rmse=float(uniform_error.mean()),
        weight_gain_pct=_gain(point_error.mean(),uniform_error.mean()),
        oracle_gap=float((point_error-oracle).mean()),
        cosine=None if cos is None else max(-1.,min(1.,cos)),
        relative_rms=_ratio(pred_rms,target_rms),
        pooled_skill=None if ratio is None else float(1-ratio),
        spread=float(np.sqrt((w*_rms(v-point[:,:,None])**2).sum(2).mean())),
        coverage90=float(np.mean((lo<=y)&(y<=hi))),width90=float(width),
        relative_width90=_ratio(width,np.std(t)),
        target_std=float(np.std(t)))


def diagnostics(paths,weights,truth):
    """Return JSON-safe scalars for fields and signed lead-2 minus lead-1.

    Shapes are [S,N,K,2,100], [S,N,K], [N,2,100], normally S=K=8.
    Singleton controls are allowed. Weights must already sum to one within
    1e-5 and are renormalized to eliminate float32 roundoff. Each branch's
    increment is computed before scoring, retaining its temporal dependence.

    field_ and change_ keys share the following definitions.

    * energy is weighted E||X-y|| - E||X-X'||/2 using RMS distance over the
      full 200 or 100 coordinates. uniform_energy uses 1/K per member.
    * point_rmse and uniform_rmse average per-trajectory RMSE of the weighted
      and equally weighted centers. Positive gain_pct means error reduction.
      oracle_rmse takes the best entire member separately per seed, example
      and endpoint with access to labels. All K branches count, regardless of
      weight. oracle_gap = point_rmse - oracle_rmse can be negative.
    * cosine, relative_rms and pooled_skill pool seeds, examples and pixels
      for the weighted center. Skill is 1 - MSE / mean(truth**2). The zero
      reference is particularly meaningful for the signed change.
    * spread is the square root of the mean weighted coordinate variance.
      coverage90 is inclusive marginal coverage, width90 the mean width, and
      relative_width90 divides by the pooled target standard deviation for
      that endpoint. The weighted 5th and 95th percentiles are discrete and
      can coincide with the extrema. No simultaneous coverage is implied.
    * Ratios with zero denominator are None. effective_members is the mean
      inverse sum of squared weights.
    """
    v,w,t=(np.asarray(a,dtype=np.float64) for a in (paths,weights,truth))
    if (v.ndim!=5 or min(v.shape)<1 or v.shape[-2:]!=(2,100)
            or w.shape!=v.shape[:3] or t.shape!=(v.shape[1],2,100)):
        raise ValueError("expected [S,N,K,2,100], [S,N,K], [N,2,100]")
    total=w.sum(axis=2,keepdims=True)
    if (not all(np.isfinite(a).all() for a in (v,w,t)) or (w<0).any()
            or not np.allclose(total,1.,rtol=0,atol=1.e-5)):
        raise ValueError("finite data and normalized nonnegative weights required")
    w=w/total
    s,n,k=v.shape[:3]
    out=dict(seeds=s,trajectories=n,members=k,
             effective_members=float(np.mean(1/(w*w).sum(2))))
    field=_metrics(v.reshape(s,n,k,200),w,t.reshape(n,200))
    change=_metrics(v[:,:,:,1]-v[:,:,:,0],w,t[:,1]-t[:,0])
    for label,values in (("field",field),("change",change)):
        out.update({label+"_"+key:value for key,value in values.items()})
    return out
