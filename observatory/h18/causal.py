"""Off-line diagnostics on wave-front phase, mixed scales and new information.

Diagnostic outputs never modify the primary estimate. The time index is
a stored interval. These measurements do not require a clock calibration.
"""
import numpy as np
from ..h15 import mechanism as M,resample as R


def fronts(a):
    # [..., T, 10, 10] to [..., four sides, depth, T, tangent]
    # Only the part that could reach the common central target.
    x=a[...,3:7,:]
    y=a.swapaxes(-1,-2)[...,3:7,:]
    return np.stack([x[...,:5],x[...,::-1][...,:5],y[...,:5],y[...,::-1][...,:5]],-1).transpose(
        *range(a.ndim-3),a.ndim,a.ndim-1,a.ndim-3,a.ndim-2)


def phasors(a):
    # Frequency 1/4 cycles/frame. Four consecutive signed changes.
    if a.shape[-2]!=4:raise ValueError("frequency requires 4 increments")
    return ((a[...,0,:]-a[...,2,:])+1j*(a[...,3,:]-a[...,1,:]))*.5


def distance_phase(p,y):
    """Compare phase advances between two depths, controlling global shift.

    Local phase advance is the cross-product p(d)*conj(p(1)). A single
    global temporal offset or sign cancels at each carrier. The statistic
    is a power-weighted resultant with explicit amplitude and mass.
    """
    a=phasors(fronts(p[:,:,-4:]))
    b=phasors(fronts(y[:,-4:]))
    def record(start,end):
        j=a[...,end,:]*a[...,start,:].conj()
        k=b[...,end,:]*b[...,start,:].conj()
        r=j*k[None].conj()
        mag=np.abs(r)
        assert np.isfinite(mag).all()
        support=(mag>1.e-22).mean()
        s=mag.sum()
        scale=max(float(s),1.e-40)
        theta=np.angle(r)*180./np.pi
        return dict(start=start+1,end=end+1,
            direction=float(r.real.sum()/scale),
            phase_error=float((np.abs(theta)*mag).sum()/scale)if s>0 else None,
            resultant=float(abs(r.sum())/scale),phase_mass=float(mag.mean()),support=float(support),
            norm_ratio=float(np.linalg.norm(j)/max(1.e-24,np.linalg.norm(k)*np.sqrt(len(p)))),
            synchronous=M.coherent(a[...,end,:],np.broadcast_to(b[...,end,:],a[...,end,:].shape)))
    return [record(0,d)for d in range(1,5)]+[record(2,4)]


def band_map(n):
    i=np.arange(n,dtype=float)
    c=np.cos(np.pi/n*(i[:,None]+.5)*i)/np.sqrt(n*.5)
    c[:,0]/=np.sqrt(2.)
    u=np.kron(c,c)
    s=(np.arange(n*n)//n+np.arange(n*n)%n)
    return u,[s==0,(s>0)&(s<=2),(s>2)&(s<=5),s>5]


def scales(p,y):
    """Cosine basis on the whole withheld area, including the zero mode.

    Compare the last available increment with two future changes and
    their differences. Coefficients are fixed across time. No DCT masking
    or filtering of the prediction used for the actual benchmark.
    """
    u,masks=band_map(10)
    x=p[:,:,-3:].reshape(*p.shape[:2],3,-1)@u
    q=y[:,-3:].reshape(len(y),3,-1)@u
    rows=[]
    for j in range(len(masks)):
        z=masks[j]
        for t in range(3):
            a,b=x[:,:,t,z],q[:,t,z]
            scale=max((q[:,t]**2).sum(),1.e-24)
            v=np.broadcast_to(b,a.shape)
            diff=np.mean(((a-v)**2).sum((1,2)))
            prior=float((b*b).sum())
            inc=np.mean((a*a).sum((1,2)))
            row=dict(band=j,time=t-.5,truth_fraction=float(prior/scale),
                  pred_fraction=float(inc/scale),coherence=M.coherent(a,v),
                  gain_sse=float((prior-diff)/scale),relative_sse=float(diff/max(prior,1.e-24)))
            if t>0:
                f=x[:,:,t,z]-x[:,:,t-1,z]
                h=q[:,t,z]-q[:,t-1,z]
                row["change_coherence"]=M.coherent(f,np.broadcast_to(h,f.shape))
            else:row["change_coherence"]=None
            rows.append(row)
    return rows
