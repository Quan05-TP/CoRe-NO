"""Dimensionless scales of the two training series. No access to evaluation paths."""
import numpy as np
from pathlib import Path
import sys,json
from ..h15.ranges import read,write
from . import pdegym


def laplace(a):
    return a[...,2:,1:-1]+a[...,:-2,1:-1]+a[...,1:-1,2:]+a[...,1:-1,:-2]-4*a[...,1:-1,1:-1]

def rms(a,axis=(-1,-2)):return np.sqrt(np.mean(a*a,axis=axis))

def corr(a,b):
    return np.sum(a*b,axis=(-1,-2))/(np.sum(a*a,axis=(-1,-2))*np.sum(b*b,axis=(-1,-2)))**.5

def distribution(a):
    if not np.isfinite(a).all():raise ValueError("finite")
    return np.round(np.quantile(a,[.05,.25,.50,.75,.95]),7).tolist()

def motion(s):
    # A coarse estimate of c^2 in cell^2/frame^2 for smooth weakly
    # attenuated fields. It underestimates high-frequency phase motion.
    a=s[:,1:-1]
    lap=laplace(a)
    accel=np.diff(s,2,axis=1)[...,1:-1,1:-1]
    c2=np.sum(lap*accel,axis=(-1,-2))/(np.sum(lap**2,axis=(-1,-2))+1.e-20)
    speed=np.sqrt(np.maximum(c2,0.))
    d=np.diff(s,axis=1)
    n=len(s)
    den=rms(d[:,-1,8:12,8:12])
    traces=s[:,0]
    waves=s[:,-1]
    support=(np.abs(traces)>np.abs(traces).max((-1,-2),keepdims=True)*.20).sum((-1,-2))
    ky=np.fft.fftfreq(s.shape[-1])*np.pi*2
    q=np.sqrt(ky[:,None]**2+ky**2)
    power=np.abs(np.fft.fft2(d[:,-1]))**2
    freq=np.sum(q*power,axis=(-1,-2))/power.sum((-1,-2))
    return {k:distribution(v)for k,v in dict(
        support=support,initial_rms=rms(traces),sign_fraction=(traces<0.).mean((-1,-2)),
        max_start=traces.max((-1,-2)),start_mean=traces.mean((-1,-2)),
        speed=speed,corr=corr(lap,accel),avg_speed=speed.mean(1),initial_increment=rms(d[:,0])/rms(traces),
        final_rms=rms(waves),decay=rms(waves)/rms(traces),endpoint=den,increment=rms(d[:,-1])/rms(waves),
        autocorr=corr(d[:,-1],d[:,-2]),energy_k=freq,
        center_share=den/rms(d[:,-1])).items()}

def run(root,count):
    a={}
    for k in pdegym.PDE:
        x=np.stack([read(root/k/"training"/f"{j}.npz")["scalar"] for j in range(count)])
        a[k]=motion(x.astype("f8"))
        print(k,count,flush=True)
        for var,q in a[k].items():print(var,*q[::2])
    return a
if __name__=="__main__":
    a=run(Path(sys.argv[1]),int(sys.argv[2]))
    if len(sys.argv)>3:write(Path(sys.argv[3]),dict(n=int(sys.argv[2]),measures=a))
