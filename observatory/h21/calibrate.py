"""Auxiliary calibration without changes to any registered endpoint."""
import numpy as np
from ..h20 import utility as U,crossfit as C

def predictor(x,a):
    # 75 columns including the 16 mandatory shared pilot. Never normalize
    # over queries. Fit features only from the selected readings and prediction.
    x=x.astype(np.float64)
    a=a.astype(np.float64)
    scale=x.std(1).clip(1.e-10)
    z=(x-x.mean(1)[:,None])/scale[:,None]
    speed=U.rms(z[:,:8]-z[:,8:16])
    mag=U.rms(a).clip(1.e-10)
    relative=mag/scale
    field=a.reshape(-1,4,4)/mag[:,None,None]
    p=field.mean((1,2))
    q=np.sqrt(np.square(field).mean((1,2)))
    grad=lambda axis:np.sqrt(np.square(np.diff(field,axis=axis)).mean((1,2)))
    log=lambda v:np.log(v.clip(1.e-7))
    return np.column_stack((log(speed),log(relative),log(relative/(speed+.003)),
            abs(p),grad(1),grad(2),field.std((1,2)),q,field.max((1,2)),
            -field.min((1,2)),np.abs(z).max(1),np.abs(z).mean(1),
            log(U.rms(z[:,:4]-z[:,8:12])),log(U.rms(z[:,4:8]-z[:,12:16]))))

def moments(y,a):
    y=y.astype("f8")
    a=a.astype("f8")
    u=C.moments(a,y)
    # Forecast an action of fixed direction including changes in size.
    mag=U.rms(a)
    radii=np.array([.25,.5,.75,1.,1.25,1.5])
    responses=U.rms(y)[:,None]-U.rms(y[:,None]-a[:,None]*radii[None,:,None])
    return np.column_stack((u,responses/mag[:,None].clip(1.e-10)))

def forecast(model,x,a):
    v=model.predict(predictor(x,a))
    p=v[:,2].clip(0,1)
    mean,second=C.admissible(v[:,0],v[:,1])
    lo,hi=C.bounds(mean,second)
    r=np.array([0.,.25,.5,.75,1.,1.25,1.5])
    scale=r[np.column_stack([np.zeros(len(x)),v[:,4:]]).argmax(1)]
    return np.column_stack([p,mean,second,lo,hi,scale])

def fit(d,cal,u,pred):
    x=np.vstack([x.cpu().numpy()for x,y in d["cal"]])
    y=np.vstack([y.cpu().numpy()for x,y in d["cal"]])
    w=U.weights([len(x)for x,y in d["cal"]])
    model=U.LeastSquares(predictor(x,cal),moments(y,cal),w,reg=.28,hidden=64,seed=70214)
    return forecast(model,u,pred).astype("f4")
