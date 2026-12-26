"""Synthetic causal three-dimensional pulses observed in the same aperture."""
import numpy as np
import math
from span41 import rolls
from . import laboratory as L


def draw(xyz,n,seed,kind=0):
    # Phase is propagated by the distance to a virtual source. A common
    # offset spans the first arrival and periods of delayed interference.
    rng=np.random.default_rng(seed)
    s=lambda a,b:rng.uniform(a,b,(n,1))
    period=np.exp(s(-.2,.2))*rng.choice([.68,1.,1.65],size=(n,1))
    pitch=np.exp(s(-.22,.22))
    band=s(.32,.81)
    if kind==1:band*=.67
    center=s(-7.,6.)
    strength=s(.1,1.)
    x,y,t=xyz.T.astype(float)
    x,y,t=(x-9.5)*pitch,(y-9.5)*pitch,t*period
    out=np.zeros_like(x)
    for j in range((2,6,14)[kind]):
        normal=s(-.9,.9)
        theta=s(-np.pi,np.pi)
        dot=np.sqrt(1.-normal**2)*(x*np.cos(theta)+y*np.sin(theta))
        distance=np.exp(s(2.6,5.6))
        r=np.sqrt(distance**2+x*x+y*y-2.*distance*dot)
        delay=center+(0. if not j else s(-.5,1.)+j*s(.55,2.55))
        phase=band*(t-delay-(r-distance))
        z=np.clip(phase/4.,-1.,1.)
        pulse=np.sinc(phase)*(.5+.5*np.cos(np.pi*z))
        a=1. if j==0 else s(-1.,1.)/(j**.45)
        out+=a*pulse*distance/r
    out=out*strength+s(-.12,.12)
    data=np.concatenate((out[:,:355],out[:,355:371]-out[:,371:]),1)
    assert data.shape==(n,371)and np.isfinite(data).all()
    return data.astype("<f4")


def prepare(root,roles=(0,1)):
    root.mkdir(exist_ok=True,parents=True)
    xyz=L.geometry(rolls.Layer(13000.,.005,"cpu")).numpy()
    for role in roles:
        blocks=12 if role==0 else 1
        count=864 if role==0 else 576
        for j in range(3):
            seed=L.SEEDS[role]+2241+j*14
            path=root/f"waves_{role}_{j}_0.npz"
            if path.exists():continue
            v=np.stack([draw(xyz,count,seed+k,j)for k in range(blocks)])
            L.store(path,data=v.reshape(-1,1,1,371),seed=seed,kind=j)


def load(root,role):
    # Labels are for clustering and diagnostics, never given to a predictor.
    data=[]
    meta=[]
    seen=set()
    for system in ("heat","waves"):
        for j in range(3):
            for b in range(3 if not role and system=="heat"else 1):
                path=root/f"{system}_{role}_{j}_{b}.npz"
                with np.load(path,allow_pickle=False)as z:
                    seed=int(z["seed"])
                    assert seed not in seen
                    seen.add(seed)
                    a=z["data"]
                if system=="heat":
                    assert seed==L.SEEDS[role]+127*j+b
                    assert a.shape==(32,12 if not role else 2,9,371)
                else:
                    assert seed==L.SEEDS[role]+2241+j*14
                    assert a.shape==((10368 if not role else 576),1,1,371)
                assert np.isfinite(a).all()and a.dtype==np.float32
                data.append(a.reshape(-1,371))
                loc=np.indices(a.shape[:3]).reshape(3,-1)
                tr,p,v=loc
                meta.append(np.stack([np.full(len(tr),i)for i in (int(system=="waves"),j,b)]+[tr,p,v],1))
    return np.concatenate(data),np.concatenate(meta)
