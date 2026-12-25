"""Measure whether the predictive quality of an exterior block transfers.

Three separate tasks must not be conflated. Does the input look like
a spectral example? Does its continuation beat persistence? Does moving
from the source predictor to this particular law reduce expected error?
This development program fits the last task with synthetic cases only.
"""
import csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

SEEDS=(317117,317123,317141)
NAMES=("Short","Long","Roll64","Roll80","Plume","Horizontal","Vertical","Carrier",
       "CrossFlow","Oscillator","Layer","Gauss","Periodic","DevitoIn","DevitoOut",
       "H0","H1","V0","V1","SlipH","SlipV","WallH","WallV")


def rms(x):
    return np.mean(np.square(x),-1)**.5


def load(folder,keys,seed):
    rows=[]
    for key in keys:
        with np.load(folder/("truth"+key+".npz"))as f:
            z=f["x"].astype(float)
            y=f["y"].astype(float)
            g=f["grid"]
        e=np.load(folder/("bayes"+key+".npy"))
        with np.load(folder/("dense"+key+".npz"))as f:pred=f["output"]
        with np.load(folder/("local"+key+str(seed)+".npz"))as f:
            p=f["p"].astype(float)
            d=f["d"].astype(float)
        if y.ndim==2:y=y[:,None,:]
        if len(keys)>1:g=np.full(len(z),keys.index(key))
        rows.append((z,pred,e,p,d,y,g))
    return tuple(np.concatenate(k)for k in zip(*rows))


def input_terms(z,pred,e,p,d):
    b=pred[:,:16]
    near=pred[:,16:]
    x=z-z.mean(1,keepdims=True)
    a=rms(x).clip(1.e-18)
    s,t=rms(p)/a,rms(b)/a
    delta=rms(b-p)/a
    align=np.mean(p*b,1)/(s*t*a*a).clip(1.e-30)
    change=rms((z[:,:8]-z[:,8:16]))/a
    v=e[:,:,0]
    scores=np.column_stack((v[:,0],np.mean(v[:,1:],1),np.min(v[:,1:],1)))
    diag=np.column_stack((near,s,t,delta,align,change,d))
    return scores,diag,e.reshape(len(e),-1)


def mass(terms):
    s,q,_=terms
    return np.column_stack((np.ones(len(s)),s[:,0]>0,s[:,1]>0,s[:,2]>0,
                             (s[:,2]>0)&(q[:,1]>.5)))


def fit(data,variant,grid):
    z,pred,e,p,d,y,g=data
    b=pred[:,:16]
    sc,other,a=input_terms(z,pred,e,p,d)
    smooth=rms(z-z.mean(1,keepdims=True)).clip(1.e-18)
    # Risk of a partial switch. Each sensor history receives a weight
    # depending only on its own level and the source sampling scheme.
    def loss(alpha):
        guess=p+alpha*(b-p)
        return rms(guess[:,None]-y).mean(1)
    u=loss(0.)
    weight=(rms(p)+rms(b)+.04*smooth).clip(1.e-18)
    outcome=np.stack([(u-loss(v))/weight for v in grid],1)
    assert y.shape[1]==1
    def inputs(other,a):
        if variant=="evidence":return a
        if variant=="forecasts":return other
        return np.column_stack((other,a))
    model=ExtraTreesRegressor(n_estimators=88,max_depth=16,min_samples_leaf=18,
                      max_features=.7,n_jobs=1,random_state=318567)
    counts=np.bincount(g)
    model.fit(inputs(other,a),outcome,sample_weight=1./counts[g])
    def run(terms):
        g,other,a=terms
        return model.predict(inputs(other,a))
    return run


def make(data):
    grid=np.array([0.,.10,.25,.50,.75,1.])
    return grid,{selector:fit(data,selector,grid)for selector in ("evidence","forecasts","both")}


def predict(models,terms):
    grid,learned=models
    u=mass(terms)
    gates={"base":np.zeros(len(u)),"dense":u[:,0],
           "likelihood":u[:,1],"mean":u[:,2],"worst":u[:,3],"joint":u[:,4]}
    for selector,run in learned.items():
        v=run(terms)
        assert np.allclose(v[:,0],0)
        gates[selector]=grid[np.argmax(v,1)]
        if selector=="both":
            gates["penalty"]=grid[np.argmax(v-.04*grid,1)]
    return gates


def panels(key,g):
    if key=="dev":
        for i,name in enumerate(NAMES):
            yield name,g==i
        yield "Roll",(g>=15)&(g<19)
    elif key=="repeat":
        yield "Drift",g==0
        yield "Wave",g==1
    elif key=="twins":
        for j,k in enumerate(("Sound","Transport")):
            for width in range(4):
                yield k+str(width*2+2),g//3==j*4+width
    else:
        for j,law in enumerate(("Wave","Drift")):
            for w in range(4):
                yield law+str(w*2+2),((g//24)==j)&((g//3)%4==w)


def measure(data,gates,key,seed):
    z,pred,e,p,d,y,g=data
    b=pred[:,:16]
    ref=rms(y).mean(1)
    u=rms(p[:,None]-y).mean(1)
    v=rms(b[:,None]-y).mean(1)
    for name,gate in gates.items():
        q=p+gate[:,None]*(b-p)
        error=rms(q[:,None]-y).mean(1)
        for panel,i in panels(key,g):
            n=(i&(gate>0.)).sum()
            skill=100.*(1.-error[i].mean()/ref[i].mean())
            gain=100.*(u[i].mean()-error[i].mean())/ref[i].mean()
            conditional=((error<u)&i).sum()/max(n,1)
            yield dict(set=key,panel=panel,seed=seed,selector=name,cases=int(i.sum()),
                       chosen=int(n),alpha=gate[i].mean(),gain=gain,skill=skill,
                       win=conditional,prior=(v[i]<u[i]).mean(),
                       eligible=(v[i]<ref[i]).mean())


def run(folder,dest):
    rows=[]
    with threadpool_limits(1):
        for seed in SEEDS:
            calibration=load(folder,("prior","cal"),seed)
            models=make(calibration)
            for k in ("dev","twins","repeat","off0","off1"):
                test=load(folder,(k,),seed)
                gates=predict(models,input_terms(*test[:5]))
                rows.extend(measure(test,gates,k,seed))
                print("gate",seed,k,len(rows),flush=True)
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
