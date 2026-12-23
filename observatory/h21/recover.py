"""Curator checks of forecast usefulness on entire independent panels.

The true outcome is the strict event of lowering vector RMSE against zero
change. Ties are not successes. Estimated moment inequalities are assessed
by frequencies, never treated as distribution-free coverage guarantees.
"""
import sys
from pathlib import Path
import numpy as np
from . import tournament as T,panels as P,paired_risk as R,run as U,matches as B,select as D
from ..h20 import fit,crossfit as C

def mean(a):return float(np.mean(a))if np.size(a)else ""
def divide(a,b):return float(a/b)if b>0 else ""
def auc(p,z):
    p=np.asarray(p)
    z=np.asarray(z,dtype=bool)
    win=np.sort(p[z])
    lose=np.sort(p[~z])
    if not len(win)or not len(lose):return ""
    l=np.searchsorted(lose,win,"left")
    h=np.searchsorted(lose,win,"right")
    return float((l+h).mean()/(2*len(lose)))

def count_cost(hold,actual,execute):
    # Abstention means making no update at that query. Always include its cost.
    release=np.where(execute,actual,hold)
    return dict(fraction=mean(execute),success=mean((hold>actual)[execute]),
        risk=mean(release),gain=R.gain(mean(release),mean(hold)),
        accepted_gain=R.gain(mean(actual[execute]),mean(hold[execute]))if execute.any()else "",
        harmful=mean((actual>hold)[execute]),missed=mean(((hold>actual)&~execute)),
        discount=mean(hold-release))

def policy(y,a,cal):
    y=y.astype("f8")
    a=a.astype("f8")
    if cal.shape!=(len(y),6):raise ValueError("calibration")
    p,m,s,l,h,scale=cal.T
    q=R.rms(y)
    v=R.rms(y-a)
    act=R.rms(y-a*scale[:,None])
    z=q>v
    g=C.utility(a,y)
    if np.max(np.abs(g))>1.+2.e-6:raise ValueError("RMS")
    if not np.isfinite(cal).all()or np.any((p<0)|(p>1)):raise ValueError("probability")
    lo,hi=C.bounds(m.astype("f8"),s.astype("f8"))
    # At a near-degenerate pair of moments double rounding of the ratio
    # need not reproduce all digits. The stored bounds are authoritative.
    deviation=max(abs(l-lo).max(),abs(h-hi).max())
    sets=dict(raw=(v,np.ones(len(z),bool)),probability=(v,p>.5),positive=(v,m>0),
              lower=(v,l>.5),high=(v,l>.75),scaled=(act,scale>0))
    gates={k:count_cost(q,t,accept)for k,(t,accept)in sets.items()}
    dec=np.clip((p*10).astype(int),0,9)
    bins=[]
    for j in range(10):
        i=dec==j
        if not i.any():continue
        hit=mean(z[i])
        low=mean(l[i])
        high=mean(h[i])
        bins.append(dict(bin=j,n=int(i.sum()),p=mean(p[i]),obs=hit,low=low,high=high,
                gap=max(0.,low-hit,hit-high),projection=mean(C.projection(a[i],y[i])),
                pred_mu=mean(m[i]),mu=mean(g[i]),pred_s=mean(s[i]),s=mean(g[i]**2)))
    ece=sum(r["n"]*abs(r["p"]-r["obs"])for r in bins)/len(y)
    gap=sum(r["n"]*r["gap"]for r in bins)/len(y)
    record=dict(n=len(y),actual=mean(z),p=mean(p),tie=mean(q==v),lo=mean(l),hi=mean(h),
            panel_gap=max(0.,mean(l)-mean(z),mean(z)-mean(h)),weighted_gap=gap,
            max_roundoff=deviation,auc=auc(p,z),auc_low=auc(l,z),auc_mu=auc(m,z),ece=ece,
            brier=mean((z-p)**2),brier_constant=z.var(),mu=mean(g),pred_mu=mean(m),
            loss_mu=mean((m-g)**2),second=mean(g*g),pred_second=mean(s),
            loss_second=mean((s-g*g)**2),score_gain=mean(m*R.rms(a)),actual_gain=mean(q-v))
    return record,gates,bins

def at_radius(y,h,c,r):
    # r [origins,13]. h is a signed conditional vector forecast.
    # d is scalar RMS and e is a unit vector. Compare forecasts of the
    # FIRST TERM to its realized value and the realized remainder separately.
    if (r<=0).any()or np.any(np.diff(r,axis=1)<=0):raise ValueError("radii")
    if h.shape!=(*r.shape,16)or c.shape!=r.shape:raise ValueError("radial heads")
    size=R.rms(h)
    e=h/size.clip(1.e-15)[...,None]
    e[size<1.e-15]=1.
    t=R.rms(y)[:,None]
    d=np.hypot(t,r)
    w=y[:,None]/d[:,:,None]
    penalty=r/(t+d)
    dot=(e*w).mean(-1)
    positive=size-c
    lower=dot-penalty
    v=r/d*dot*dot
    gain=(t-R.rms(y[:,None]-e*r[...,None]))/r
    left=lower+(6.-4.*2.**.5)*v
    right=lower+2.*v
    tol=5.e-8+1.e-14*t/r
    if (gain<left-tol).any()or(gain>right+tol).any():raise ValueError("identity")
    j=np.arange(len(r))
    a=np.argmax(positive*r,1)
    entry=(j,a)
    accept=(positive[entry]>0)
    # Calibration diagnostics, not a test of a theorem about true expectations.
    rec=count_cost(t[:,0],t[:,0]-gain[entry]*r[entry],accept)
    rec.update(index=mean(a),radius=mean(r[entry]),predicted=mean(np.maximum(positive[entry],0.)*r[entry]),
         realized_first=mean(lower[entry]*r[entry]*accept),
         remainder=mean((gain-lower)[entry]*r[entry]*accept),
         negative_first=mean((lower[entry]<0)[accept]),
         sign_auc=auc(positive[entry],gain[entry]>0),loss_h=mean((w-h)**2),
         loss_c=mean((penalty-c)**2),monotone_c=mean((np.diff(c,axis=1)<0).any(1)),
         violates_norm=mean(size>1.))
    bins=[]
    for i in range(r.shape[1]):
        ex=positive[:,i]>0
        bins.append(dict(index=i,predicted=mean(positive[:,i]),actual=mean(gain[:,i]),
            chosen=mean(a==i),accepted=mean(ex),first=mean(lower[:,i]),maximal=mean(right[:,i]),
            minimal=mean(left[:,i]),actual_positive=mean(gain[ex,i]),
            predicted_positive=mean(positive[ex,i]),first_positive=mean(lower[ex,i]),
            hit_positive=mean(gain[ex,i]>0),cost=mean(penalty[:,i]),estimated_cost=mean(c[:,i])))
    return rec,bins

def arrays(root,arm,seed,choice,keys):
    values=[]
    for m in B.MODES:
        p=root/"trial"/(D.name(seed,m,arm)+".npz")
        with np.load(p,allow_pickle=False)as d:values.append({k:d[k]for k in keys})
    return {k:T.route(np.stack([v[k]for v in values]),choice).astype("f8")for k in keys}

def score(root,pin,out,work):
    X,Y,groups,choice,g,names=T.evidence(root,pin,out,work)
    y=Y[:,P.CENTER]
    calibration=[]
    release=[]
    bins=[]
    radial=[]
    detail=[]
    show=set((*D.SCREEN,*U.RADIAL,names[0],"FNO","DeepONet","SHRED","Flow.Joint"))
    for a in B.NEURAL:
        for seed in fit.SEEDS:
            keys=["pred","cal"]+(["h","c","r"]if a in U.RADIAL else [])
            data=arrays(root,a,seed,choice,keys)
            for k,q in groups.items():
                j=q.ravel()
                base=dict(panel=k,arm=a,seed=seed)
                rec,gates,b=policy(y[j],data["pred"][j],data["cal"][j])
                calibration.append(dict(**base,**rec))
                release.extend(dict(**base,action=t,**z)for t,z in gates.items())
                if a in show:bins.extend(dict(**base,**v)for v in b)
                if a in U.RADIAL:
                    rec,b=at_radius(y[j],*(data[t][j]for t in ("h","c","r")))
                    radial.append(dict(**base,**rec))
                    detail.extend(dict(**base,**v)for v in b)
        print(a,len(calibration),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    for fname,rows in (("prob",calibration),("decision",release),("bins",bins),
                 ("rays",radial),("spectrum",detail)):
        T.table(out/(fname+".csv"),rows)

if __name__=="__main__":score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
