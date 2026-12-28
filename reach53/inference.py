"""Paired cluster resampling for panels held fixed. No model fitting."""
from dataclasses import dataclass
import numpy as np
from . import protocol as p
from .catalogue import SIZES
from .metrics import ratios,METRICS

Q=(.025,.975)


@dataclass
class Design:
    seeds: np.ndarray
    panels: dict
    count: int

    def indices(self,n,block=slice(None)):
        # Point estimate, individual seeds, then paired resamples.
        a=self.seeds[block]
        b=self.panels[n][block]
        return (a[:,:,None]*b[:,None,:]/self.count).reshape(len(a),-1),b


def samples(rng,size,reps):
    ids=rng.integers(size,size=(reps,size),dtype=np.int64)
    slots=np.arange(reps)[:,None]*size
    return np.bincount((ids+slots).ravel(),minlength=reps*size).reshape(reps,size)


def design(reps=p.REPLICATES,seed=p.RESAMPLE,count=len(p.SEEDS),sizes=SIZES):
    # No identical starts found either in or across the acoustic panels
    # in the ID audit. Require that premise when loading the final cohort.
    rng=np.random.default_rng(seed)
    a=np.concatenate([np.ones((1,count)),count*np.eye(count),
                      samples(rng,count,reps)])
    b={n:np.concatenate([np.ones((1+count,k)),samples(rng,k,reps)])
       for n,k in sizes.items()}
    return Design(a,b,count)


def panel_risks(plan,name,x,y,block=1024):
    """Input [seed, method, physical unit, metric] and [unit, metric]."""
    seeds,m,units,metrics=x.shape
    assert seeds==plan.count and y.shape==(units,metrics)and units==plan.panels[name].shape[-1]
    assert np.isfinite(x).all()and np.isfinite(y).all()
    v=np.ascontiguousarray(x.transpose(0,2,1,3)).reshape(seeds*units,m*metrics)
    z=np.empty((len(plan.seeds),m,metrics),dtype=float)
    for j in range(0,len(z),block):
        sl=slice(j,j+block)
        ab,b=plan.indices(name,sl)
        num=(ab@v).reshape(len(b),m,metrics)
        den=b@y
        z[sl]=ratios(num,den[:,None])
    np.testing.assert_allclose(z[0],ratios(x.mean(0).sum(1),y.sum(0)),rtol=1.e-10,atol=1.e-12)
    return z


def families(x):
    assert x.shape[0]==len(p.NAMES)
    return np.concatenate([x[:2].mean(0,keepdims=True),x[2:]],axis=0)


def aggregate(x):
    assert x.shape[0]==len(p.NAMES)
    return np.tensordot(p.WEIGHTS,x,axes=(0,0))


def ci(x):
    """Use no silent deletion of undefined bootstrap replicates."""
    return np.quantile(x,Q,axis=0)


def scalar_summary(x,count=len(p.SEEDS)):
    seed=x[1:count+1]
    boot=x[1+count:]
    lower,upper=ci(boot)
    return dict(point=float(x[0]),lo=float(lower),hi=float(upper),
                seed=list(map(float,seed)),positive=int((seed>0).sum()),
                undefined=int((~np.isfinite(boot)).sum()))


def interval(values,count=len(p.SEEDS)):
    a=values[1+count:]
    return np.column_stack([values[0],ci(a).T])


def benefit(a,b):
    return 100.*(1.-ratios(a,b))


def comparison(x,models,focus,others,metric,how="envelope",count=len(p.SEEDS)):
    """Re-estimate the comparator with the same resampled seeds and units."""
    assert x.ndim==4 and x.shape[0]==6 and x.shape[2]==len(models)
    assert focus in models and focus not in others and len(others)>0
    z=x[...,METRICS.index(metric)]
    a=z[:,:,models.index(focus)]
    rivals=[models.index(t)for t in others]
    pool=np.take(z,rivals,axis=2)
    # A fixed global learner is selected on the macro risk, not on a
    # subset of the physical families. Reselect within every replicate.
    if how=="envelope":
        b=pool.min(2)
        winners=pool.argmin(2)
    elif how=="global":
        j=aggregate(pool).argmin(1)
        winners=np.broadcast_to(j,pool.shape[:2])
        b=np.take_along_axis(pool,winners[...,None],2)[...,0]
    else:raise ValueError(how)
    left=aggregate(a)
    right=aggregate(b)
    gain=benefit(left,right)
    report=scalar_summary(gain,count)
    report.update(left=float(left[0]),right=float(right[0]),how=how,
                  ratio=scalar_summary(ratios(left,right),count),
                  winners=[others[int(i)]for i in winners[:,0]],
                  metric=metric,focus=focus,reference=list(others))
    panels=benefit(a,b)
    family=benefit(families(a),families(b))
    report["panel"]={k:scalar_summary(v,count)for k,v in zip(p.NAMES,panels)}
    report["family"]={k:scalar_summary(v,count)for k,v in zip(p.GROUPS,family)}
    report["panel_left"]=a[:,0].tolist()
    report["panel_right"]=b[:,0].tolist()
    # For each panel quantify how unstable the identity of a rival is.
    report["selections"]=[]
    for row in winners[:,1+count:]:
        ids,n=np.unique(row,return_counts=True)
        report["selections"].append({others[i]:int(t)for i,t in zip(ids,n)})
    return report


def criterion(a,b,tol=p.TOLERANCE):
    """Each input contains spatial and full reports from one clock."""
    reports=(a,b)
    fields=[v["spatial"]for v in reports]
    full=[v["full"]["ratio"]for v in reports]
    groups=[g for g in p.GROUPS if all(z["family"][g]["point"]>0. for z in fields)]
    lower=[x["lo"]for x in fields]
    upper=[x["hi"]for x in full]
    spatial=all(x>0. for x in lower)
    margin=all(x<=tol for x in upper)
    both=spatial and len(groups)>=2
    return dict(favorable=groups,lower=lower,upper=upper,spatial=spatial,
                full=margin,passed=bool(both and margin),
                strict=bool(both and all(x<=1. for x in upper)))


def references(models,focus,active=False):
    if active:
        return dict(envelope=tuple(q for q in p.POLICIES if q!=focus),
                    fixed=("Fixed",),uniform=("Uniform",),original=("Original",),
                    reader_fixed=("ReaderFixed",),law=("Law",),variance=("Variance",),
                    direct=("Direct",),no_pairs=("NoPairs",),no_signal=("NoSignal",),
                    no_physics=("NoPhysics",),absolute=("Absolute",))
    rivals=tuple(k for k in models if k!=focus)
    out=dict(envelope=rivals,global_best=rivals,application=p.APPLICATION,
             benchmarks=p.BENCHMARKS,Lift=("Lift",),AKR=("AKR",),Zero=("Zero",))
    if focus==p.CHALLENGER:
        for k in ("Keep","FreeGain","Pooled","NoCues","NoHistory","NoPosition","SimpleVote",p.NOMINEE):
            out[k]=(k,)
    else:
        for k in ("Relay","NoProduct","RelayNoOrder","RelayLast","RelayUniform","RelayBlind"):
            out[k]=(k,)
    return out


def report(x,models,focus,active=False,metrics=METRICS,short=False):
    result={}
    for tag,rivals in references(models,focus,active).items():
        if short and tag not in ("envelope","application","benchmarks","global_best","fixed","uniform"):
            continue
        how="global" if tag=="global_best"else"envelope"
        result[tag]={v:comparison(x,models,focus,rivals,v,how)for v in metrics}
    return result
