"""Exact quadratic risk on model-matched covariance laws, without Monte Carlo error."""
import json
from pathlib import Path
import numpy as np
from resolve import twins
from . import bridge


def measure(k):
    y=bridge.outputs(275,np.arange(75,275))[1]
    center=(np.maximum(*np.abs(np.indices((10,10))-4.5))<=1.5).ravel()
    y=y[:,center]
    f,_,_,r,v,_=bridge.parts(k)
    q=np.pad(bridge.gain(k,y,45),((0,30),(0,0)))
    full=f[:,100:][:,center]
    paths=v[:,100:][:,center]
    trial={"zero":0.*q,"first3":q,"correct":q+r@paths,
           "offtime":q+np.roll(r,15,axis=1)@paths,
           "offsite":q+np.roll(r.reshape(75,2,15),7,axis=2).reshape(75,30)@paths}
    np.testing.assert_allclose(trial["correct"],full,atol=1.e-7)
    risk={}
    for name,a in trial.items():
        err=y-np.pad(a,((0,200),(0,0)))
        risk[name]=float(np.sum(err*(k@err))/16)
        rest=a-full
        if name!="correct":
            # Orthogonality of kriging errors to valid contrast corrections.
            assert abs(np.sum((rest.T@k[:75])*(y-np.pad(full,((0,200),(0,0)))).T))<1.e-7
    return {name:1.-mse/risk["zero"] for name,mse in risk.items()}


def summary():
    rows=[measure(k) for k in bridge.inputs()]
    out={}
    for name,part in (("oscillatory",rows[:32]),("broadband",rows[32:48]),("columns",rows[48:])):
        out[name]={key:float(np.mean([r[key] for r in part])) for key in rows[0]}
        out[name]["n"]=len(part)
    twins_data=twins.generate()
    y=twins_data["y"].reshape(2,2,10,10)[:,:,3:7,3:7]
    out["indistinguishable_waves"]=twins.lower_bound(y[:,1]-y[:,0])
    return out


if __name__=="__main__":
    print(json.dumps(summary(),indent=2,sort_keys=True))
