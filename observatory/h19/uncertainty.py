"""Stress learned actions against observation-equivalent propagation laws.

The auxiliary histories are independent of the public queries. They
carry no extra calibration targets. We construct the same reader first,
then ask what its frozen first DCT coefficient would do in the
finite law family. Exact signs are properties only of that family.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import interval as I

PANELS=(("acoustic",.02),("thermal",.02),("thermal",.0125))
SIZE=256
COLUMNS=("raw","belief","joint","graded","credit")


@lru_cache(None)
def supplied(name):
    # No H or response interval is used to draw a trace.
    x=[]
    for kind,dt in PANELS:
        bank=I.matrices(kind,name,dt)
        q,_=I.shared_observations(bank,SIZE,149)
        x.append(q)
    return np.vstack(x)


@lru_cache(None)
def answers(name):
    result=[]
    for (kind,dt),x in zip(PANELS,np.split(histories()[name],len(PANELS))):
        laws=I.matrices(kind,name,dt)
        _,m,r=I.audit(laws,x)
        result.append((m[:,0],r[:,0]))
    return result


def captures(estimate):
    import torch
    mean=estimate["raw"].sum(-1)*.25
    return torch.stack([mean,estimate["prob"][:,0],mean*estimate["decision"][:,0],
        mean*estimate["soft"][:,0],estimate["credit"][:,0]],-1).float()


def audit(a,m,r):
    # Two scalar comparisons, worst-case absolute risk and guaranteed
    # gain over zero. The extremal truths can depend on the action.
    a,m,r=np.broadcast_arrays(a,m,r)
    margin=np.sign(a)*m-r
    gain=np.minimum(abs(a),2.*np.maximum(margin,0.)-abs(a))
    base=abs(m)+r
    robust=abs(a-m)+r
    return dict(robust=robust,base=base,regret=abs(a-m),gain=gain,
                resolved=abs(m)>r,uniform=gain>0.,
                no_harm=gain>=0.,optimal_gain=np.maximum(abs(m)-r,0.))


def summarize(out,m,r):
    a,p,gate,graded,credit=out.T
    report=[]
    for policy,v in [("raw",a),("prob70",a*(p>=.70)),("joint",gate),
                     ("graded",graded),("credit",a*(credit>=0.))]:
        q=audit(v,m,r)
        selected=abs(v)>0.
        def conditional(x):
            return float(x[selected].mean())if selected.any()else None
        result=dict(action=policy,coverage=float(selected.mean()),
              probability=conditional(p),certified_fraction=conditional(q["uniform"]),
              identifiable_fraction=conditional(q["resolved"]),
              certified_coverage=float(q["uniform"].mean()),
              no_harm=float(q["no_harm"].mean()),
              oracle_coverage=float(q["resolved"].mean()),
              average_guarantee=float(q["gain"].mean()),
              average_best_guarantee=float(q["optimal_gain"].mean()),
              worst_risk=float(q["robust"].mean()),mean_radius=float(r.mean()),
              worst_zero=float(q["base"].mean()),mean_excess=float(q["regret"].mean()),
              excess_ratio=float(q["regret"].mean()/r.mean()))
        report.append(result)
    return report


WITNESS="931f7c09486064d6e76c8b235630f6c3041df14bb1402623b1aae80d344198ef"


@lru_cache(None)
def histories():
    from ..h15.ranges import read,sha
    p=Path(__file__).with_name("witness.npz")
    if sha(p.read_bytes())!=WITNESS:raise ValueError("shared histories")
    return read(p)


def live(name,device):
    import torch
    return torch.from_numpy(histories()[name]).to(device=device,dtype=torch.float32)


def record(array,methods):
    from . import matrix as B
    out=[]
    if list(methods)!=list(B.MAIN):raise ValueError("panel methods")
    expected=(len(methods),2,len(B.SEEDS),len(PANELS)*SIZE,len(COLUMNS))
    if array.shape!=expected or not np.isfinite(array).all():raise ValueError("panel shape")
    if array[...,1].min()<0 or array[...,1].max()>1:raise ValueError("probability")
    for method,a in zip(methods,array):
        for name,b in zip(B.PLANS,a):
            for ((system,dt),(m,r),batch) in zip(PANELS,answers(name),np.split(b,len(PANELS),axis=1)):
                for seed,result in zip(B.SEEDS,batch):
                    for row in summarize(result.astype(float),m,r):
                        out.append(dict(model=str(method),layout=name,family=system,
                                interval=dt if system=="thermal"else 1.,seed=seed,**row))
    return out


def runs(root):
    from . import matrix as B
    from ..h15.ranges import read
    folder=root/"pred"/"main"
    def one(arm,name,seed):
        return read(folder/(B.key("both",name,seed,arm)+".npz"))["equivalent"]
    array=np.array([[[one(arm,name,seed)for seed in B.SEEDS]for name in B.PLANS]for arm in B.MAIN])
    return array
