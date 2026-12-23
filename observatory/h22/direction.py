"""Descriptive error decomposition, with no holdout-fitted forecasts in any contest.

For squared error a single trajectory's best nonnegative rescaling on a
ray gives an exact Pythagorean decomposition. Report the actual RMSE
before and after each diagnostic as well. An empirical best constant
rescaling is a diagnostic upper envelope on the panel, never a reader.
"""
import sys
from pathlib import Path
import numpy as np
from . import tournament as T,outcomes as P,paired_risk as R,run as U,compare as B,select as D,recover

def slope_fit(t,parallel,s):
    # t^2 = parallel^2 + perpendicular^2, s = prediction norm.
    # Convexity permits a root of the mean right derivative. Include
    # kinks and the endpoint. Work in normalized panel units.
    n=np.maximum(t*t-parallel**2,0.)
    def derivative(b):
        h=b*s-parallel
        q=np.hypot(h,np.sqrt(n))
        return np.mean(s*np.divide(h,q,out=np.ones_like(h),where=q>0))
    if derivative(0.)>=0:return 0.
    lo,hi=0.,1.
    while derivative(hi)<0:
        hi*=2.
        if not np.isfinite(hi):raise ArithmeticError("ill-scaled")
    for _ in range(48):
        mid=.5*(lo+hi)
        if derivative(mid)<0:lo=mid
        else:hi=mid
    return .5*(lo+hi)

def diagnose(y,a):
    y,a=y.astype("f8"),a.astype("f8")
    t,s=R.rms(y),R.rms(a)
    e=R.rms(y-a)
    zero=s==0
    p=np.divide((a*y).mean(-1),s,out=np.zeros_like(t),where=~zero)
    pp=np.maximum(0.,p)
    # Direct residuals avoid subtracting almost equal energies
    # when a prediction is already very close to its target.
    unit=np.divide(a,s[:,None],out=np.zeros_like(a),where=~zero[:,None])
    residual=R.rms(y-pp[:,None]*unit)
    unoriented=R.rms(y-p[:,None]*unit)
    penalty=(s-pp)**2+2*s*(-p).clip(0.)
    np.testing.assert_allclose(e*e,residual**2+penalty,rtol=3.e-10,atol=1.e-19)
    gain=lambda v:R.gain(v.mean(),t.mean())if t.mean()>0 else ""
    g=slope_fit(t,p,s)
    y2=(t*t).mean()
    return dict(actual=gain(e),opportunity=gain(residual),
             signed_axis=gain(unoriented),
             wrong_way=float(((p<=0)&~zero).mean()),abstain=zero.mean(),
             ratio=recover.divide(s.mean(),t.mean()),mse=recover.divide((e*e).mean(),y2),
             direction_mse=recover.divide((residual**2).mean(),y2),
             magnitude_mse=recover.divide(penalty.mean(),y2),
             overstep=((s>0)&(s>=2*pp)).mean(),slope=g,scaled=gain(R.rms(y-g*a)),
             observed_sign_hit=(p>0).mean())

def score(root,pin,out,work):
    _,Y,groups,choice,g,names=T.evidence(root,pin,out,work)
    y=Y[:,P.CENTER]
    records=[]
    classic,times=T.controls(root)
    for arm in names:
        for seed in B.SEEDS[:1]if arm in B.M.CLOSED else B.SEEDS:
            if arm in B.M.CLOSED:a=T.route(np.stack([classic[m,arm]for m in B.MODES]),choice)
            else:a=recover.arrays(root,arm,seed,choice,["pred"])["pred"]
            for panel,q in groups.items():
                j=q.ravel()
                rec=diagnose(y[j],a[j])
                records.append(dict(arm=arm,seed=seed,panel=panel,**rec))
    out.mkdir(parents=True,exist_ok=True)
    T.table(out/"direction.csv",records)

if __name__=="__main__":score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
