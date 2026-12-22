"""Exact non-uniqueness in the assumed function space, plus data diagnostics."""
import numpy as np,sys,json
from pathlib import Path
from . import uniqueness as u,protocol as P
from .ranges import write

def certificate():
    rows={}
    for n in P.ACQUISITION:
        for f in (u.construct,u.conduction):
            d,w,B,A=f(n)
            # Independent rank test by the row inclusion criterion.
            C=np.row_stack((A,B))
            s=np.linalg.svd(C,compute_uv=False)
            t=np.linalg.svd(A,compute_uv=False)
            d["row_increase"]=int((s>1.e-10).sum()-(t>1.e-10).sum())
            d["norm"]=float(np.linalg.norm(w))
            d["input_check"]=float(np.linalg.norm(A@w))
            if d["row_increase"]<1 or d["max_mismatch"]>1.e-8:raise ValueError(d)
            rows[n+"/"+f.__name__]=d
    return rows

def empirical(x,y,groups,uid,prob=None):
    """Empirical sensitivity only. Never treat close inputs as identical.

    Find the nearest *different* initial condition within each geometry or
    Ra, comparing the same 75 readings. Normalize only by training-free
    per-query standard deviation, restoring physical scale separately.
    """
    x=np.array(x,float)
    y=np.array(y,float)
    n=len(x)
    u=x-x.mean(-1,keepdims=True)
    s=np.maximum(np.sqrt(np.mean(u*u,axis=-1,keepdims=True)),1.e-8)
    z=u/s
    invalid=(groups[:,None]!=groups[None,:])|(uid[:,None]==uid[None,:])
    assert (~invalid).any(1).all()
    dist=(2.-2.*(z@z.T)/z.shape[-1]).clip(0.)**.5
    dist[invalid]=np.inf
    j=dist.argmin(1)
    inc=lambda v:np.sqrt((v*v).mean(-1))
    a=dist[np.arange(n),j]
    gap=inc(y-y[j])
    b=inc(x-x[j])
    k=inc(y)
    q=gap/(.5*(k+k[j])+1.e-12)
    v=y/s
    h=inc(v-v[j])
    # For a classifier of recoverability, compare chance that the prediction
    # will beat zero between low- and high-discrepancy near neighbors.
    gen=np.random.default_rng(683249)
    idx=(gen.random((n,n))-invalid*2).argmax(1)
    top=np.argsort(a)[:max(1,n//10)]
    alert=top[np.argmax(q[top])]
    g=dict(n=n,near=float(np.median(a)),raw_distance=float(np.median(b)),
           near_gap=float(np.median(gap)),near_normalized=float(np.median(h)),
           random_gap=float(np.median(inc(y-y[idx]))),response_rms=float(k.mean()),
           relative_gap=float(np.median(q)),close_decile_gap=float(np.median(q[top])),
           i=int(alert),j=int(j[alert]),pair_distance=float(a[alert]),
           pair_delta=float(gap[alert]),pair_raw_distance=float(b[alert]))
    if prob is not None:
        p=prob.mean((0,2))
        g["prob_low"]=float(p[q<=np.quantile(q,.25)].mean())
        g["prob_high"]=float(p[q>=np.quantile(q,.75)].mean())
    return g

def temporal(p,y):
    """A seven-step segment supports three positive frequency bins only."""
    from .mechanism import coherent
    y=np.broadcast_to(y,p.shape)
    if p.shape[-2:]!=(7,16):raise ValueError("windows")
    a=np.fft.rfft(p,axis=-2)[...,1:,:]
    b=np.fft.rfft(y,axis=-2)[...,1:,:]
    d=a*b.conj()
    mass=abs(d)
    scale=max(1.e-16,mass.sum())
    diff=np.angle(d)
    corrs={}
    for i in range(-2,3):
        start=max(i,0)
        last=min(i,0)+7
        xx=p[...,start:last,:]
        yy=y[...,start-i:last-i,:]
        corrs[str(i)]=coherent(xx,yy)
    rmse=np.sqrt(np.mean((p-y)**2,-1))
    hold=np.sqrt(np.mean(y**2,-1))
    return dict(rmse=float(rmse.mean()),gain=float(100*(1-rmse.mean()/hold.mean())),
       coherent=coherent(a,b),bins=[coherent(a[...,i,:],b[...,i,:])for i in range(3)],
       amplitude=float(np.linalg.norm(a)/max(np.linalg.norm(b),1.e-16)),
       weighted_phase_cos=float(d.real.sum()/scale),correlation=corrs,
       mean_angle=float(np.rad2deg((mass*abs(diff)).sum()/scale))if scale>1.e-15 else None,
       peak_shift=int(max(corrs,key=corrs.get)) if scale>1.e-15 else None)

if __name__=="__main__":
    write(Path(sys.argv[1]),certificate())
