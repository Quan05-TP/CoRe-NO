"""Score each plane pulse at visible delays and predict its central difference.

Each candidate has a continuous reduced time t - s dot r, with s
an unknown two-dimensional projected slowness. A common function
of reduced time models the waveform across sensors. Integrate
this nuisance function before comparing slopes on the exterior.
"""
import numpy as np


def points():
    # No signal amplitude, family, waveform or speed given.
    slope=np.array([.075,.18,.32,.49,.69,.94,1.26,1.75,2.5,3.6])
    u=np.arange(16)*np.pi/8
    axis=np.stack((np.cos(u),np.sin(u)),1)
    return np.r_[np.zeros((1,2)),(slope[:,None,None]*axis[None]).reshape(-1,2)]


def kernel(xyz,speeds,values):
    # Stationary time waveform with unknown horizontal clock ratio.
    v=xyz[:,2][None]-(xyz[None,:,:2]*speeds[:,None]).sum(2)
    lag=v[:,:,None]-v[:,None,:]
    return np.concatenate([np.exp(-.5*(lag*w)**2) for w in values])


def reference(xyz,keys):
    # Compare on a common centered-contrast domain. Unknown offset
    # is absorbed in the projection and cancels at the target.
    n=len(xyz)-32
    q=np.linalg.qr(np.eye(n)[:,1:]-np.eye(n)[:,:1],mode="reduced")[0]
    d=n-1
    xx=keys[:,:n,:n]
    a=q.T@xx@q
    c=(keys[:,n:n+16,:n]-keys[:,n+16:,:n])@q
    v,e=np.linalg.eigh(a)
    cross=c@e
    return q,v.clip(min=0.),e,cross


def fit(xyz,steps=None,frequencies=(.30,.65,1.32,2.35),noise=(.08,.35)):
    if steps is None:steps=points()
    ks=kernel(xyz,steps,frequencies)
    q,v,e,cross=reference(xyz,ks)
    out=[]
    for s in noise:
        r=1./(v+s*s)
        logdet=-np.log(r).sum(1)
        vt=r[:,:,None]*e.transpose(0,2,1)
        h=cross@vt
        g=e@vt
        out.append((logdet,h,g))
    return (q,)+tuple(np.concatenate(a)for a in zip(*out))


def diagnose(data,xyz):
    from .coherence import weights
    p=points()
    freq=(.30,.65,1.32,2.35)
    q,z,h,g=fit(xyz,p,frequencies=freq)
    i,j=np.triu_indices(len(q)-1)
    x=data[:,:len(q)].astype(float)@q
    a=(x[:,i]*x[:,j])@(g[:,i,j]*(1.+(i!=j))).T
    ll=-.5*((len(q)-1)*np.log(np.maximum(a,1.e-32))+z[None])
    y=data[:,355:].astype(float).reshape(13,576,16)
    print("fit",len(x),len(g),a.min(),flush=True)
    rms=lambda v:np.linalg.norm(v,axis=2).mean(1)
    for t in (1.,.18,3.5,9.):
        w=weights(ll/t)
        out=[]
        for start in range(0,len(w),128):
            r=x[start:start+128]
            s=w[start:start+128]
            u=(r[:,:,None]*s[:,None,:]).reshape(len(s),-1)
            out.append(u@h.transpose(2,0,1).reshape(-1,16))
        out=np.concatenate(out).reshape(y.shape)
        print("risk",t,(rms(out-y)/rms(y)).round(4).tolist(),flush=True)
        print("damp",t,(rms(out*.5-y)/rms(y)).round(4).tolist(),flush=True)
