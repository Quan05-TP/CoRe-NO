"""Unit and sign controls for a spatially constant forecast.

Compare each prediction to a forecast with its texture removed, with
the sign of its level destroyed and with its texture reversed. Keep the
entire target in ALL risks except the two orthogonal component scores.
"""
from pathlib import Path
import sys,json
import numpy as np
from . import bank as B

def split(a):
    l=np.broadcast_to(a.mean(-1,keepdims=True),a.shape)
    return l,a-l

def gain(y,x):
    return 100.*(1.-B.rms(y-x).mean()/max(1.e-30,B.rms(y).mean()))

def summary(y,x):
    y,x=y.astype("f8"),x.astype("f8")
    t,b=split(y)
    a,c=split(x)
    e=1.e-30
    total=np.mean(y**2)+e
    d=100.*(np.mean(b*b)-np.mean((c-b)**2))/total
    r=100.*(np.mean(t*t)-np.mean((t-a)**2))/total
    full=100.*(np.mean(y*y)-np.mean((x-y)**2))/total
    np.testing.assert_allclose(r+d,full,rtol=1.e-9,atol=1.e-7)
    return dict(total=gain(y,x),level=gain(y,a),level_abs=gain(y,np.abs(a)),
              detail=gain(y,c),no_level_sign=gain(y,np.abs(a)+c),
              wrong_detail=gain(y,a-c),add_detail=gain(y,x)-gain(y,a),
              add_sign=gain(y,x)-gain(y,np.abs(a)+c),only_mean=gain(t,a),
              only_detail=gain(b,c),mean_sq=r,detail_sq=d,full_sq=full,
              mean_share=100.*np.mean(t*t)/total,
              level_cosine=np.mean(t*a)/max(np.sqrt(np.mean(t*t)*np.mean(a*a)),e),
              detail_cosine=np.mean(c*b)/max(np.sqrt(np.mean(b*b)*np.mean(c*c)),e),
              level_sign=(np.sign(a)==np.sign(t)).mean(),up=(t>0.).mean())

def controls(x,y):
    t,b=split(y)
    positive=t.clip(0.)
    q=np.sqrt(np.maximum(0.,np.mean((y-positive)**2,axis=-1)))
    # Exact per-row upper bounds. Responses are used in these two
    # diagnostics ONLY. No label-dependence of any submitted action.
    oracle=100.*(1.-q.mean()/B.rms(y).mean())
    units=x[:,:75].std(1)
    instant=B.rms(x[:,:8]-x[:,8:16])
    return dict(always_up=oracle,either=gain(y,t),
            upper_signed=100.*(1.-B.rms(b).mean()/B.rms(y).mean()),
            level_share=np.mean(t*t)/np.mean(y*y),
            level_up=(t>0).mean(),up=(y>0).mean(),
            level_minority=(B.rms(y)*(t[:,0]<0.)).sum()/B.rms(y).sum(),
            speed=instant.mean(),scale=units.mean(),n=len(y))

def optimal(y,x):
    # Best constant non-negative multiplier on this simulated fold.
    base=np.broadcast_to(x[:,None],y.shape)
    lo,hi=0.,6.
    for k in range(48):
        r=(lo+hi)/2.
        e=r*base-y
        slope=(base[:,0]*e.mean(1)/B.rms(e).clip(1.e-20)).mean()
        if slope>0.:hi=r
        else:lo=r
    return (hi+lo)/2.

def develop(sim):
    # Change of units only, no temporal orientation used. Compare
    # simulator-specific shortcuts on every development task.
    record=[]
    for mode in B.MODES:
        def features(x):
            n=len(x)
            return np.stack((x[:,:75].std(1),B.rms(x[:,:8]-x[:,8:16]),
                       np.ones(n)),1)
        fit=B.rows(sim,"fit")
        for key,u in B.dev(sim).items():
            b=B.select(u,mode).astype(float)
            targets=b[:,-16:]
            rec=dict(key=key,mode=mode,**controls(b,targets))
            methods={}
            for j in (6,8,7,9,10,11):
                row=B.select(fit[j],mode).astype(float)
                weight=[optimal(row[:,-16:],v)for v in features(row).T]
                vals=[gain(targets,t[:,None]*r)for t,r in zip(features(b).T,weight)]
                methods[B.SOURCE[j]]=dict(weight=weight,gains=vals)
            rec["simulation"]=methods
            record.append(rec)
            print(mode,key,*[round(float(rec[t]),3)for t in ("up","level_up","always_up","either")],
               np.round(methods["strata" if key=="Wave-Layer"else "bumps"]["gains"],2))
    return record

if __name__=="__main__":
    data=develop(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=1)
        f.write("\n")
