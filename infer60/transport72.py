"""Infer a transport covariance from the measured exterior periodogram.

No simulation metadata, response, interior estimates or law labels enter here.
Both Fourier grids refer to offsets in the unit sensor coordinate system.
"""
from functools import lru_cache
import torch
import numpy as np
from reach53.aperture import CORE,design
from .grid68 import source_book

N=128
EPS=1.e-24


@lru_cache(None)
def geometry(g,device,side=0):
    loc=source_book("Cavity",g)[0]
    q={tuple(x):j for j,x in enumerate(loc)}
    common=sorted((i,j) for i,j,t in q if t==4 and (i,j,2)in q and (i,j,3)in q)
    assert len(common)==(288 if g==14 else 232)
    if side:
        assert side in (-1,1)
        common=[(i,j)for i,j in common if side*(i+.5)>0.]
        assert min(abs(i+.5)for i,j in common)>g
    r=torch.tensor([[[q[i,j,t+a] for i,j in common]for t in (2,3,4)]
                    for a in (0,5,10,15)],device=device)
    idx=torch.tensor([(i%N)*N+(j%N)for i,j in common],device=device)
    assert len(idx)==len(set(idx.tolist()))
    mask=torch.zeros(N*N,device=device,dtype=torch.double)
    mask[idx]=1.
    window=torch.fft.fft2(mask.view(N,N))/len(idx)
    f=torch.fft.fftfreq(N,device=device,dtype=torch.double)
    k2=f.square()[None]+f.square()[:,None]
    # First differences tend to carry less power at long wavelengths.
    # A weak log-uniform radial prior. Exclude DC from centered data.
    prior=(k2+(.95/N)**2)**(-.87)
    prior[0,0]=0.
    prior/=prior.sum()
    # Characteristic function of a mild spectral smoothing kernel.
    j=(f*N).square()
    smooth=torch.exp(-.5*(2*np.pi*.70/N)**2*(j[:,None]+j[None,:]))
    return r,idx,window,prior,smooth


def convolution(z,transform):
    return torch.fft.ifft2(torch.fft.fft2(z)*transform)


def blur(z,w,kw,kw2):
    """Apply the symmetric projected spectral window without dense storage."""
    a=convolution(z,kw2).real
    b=convolution(z*w,kw)
    ww=w.abs().square()
    c=(ww*z).sum((-2,-1),True)
    return (a-2.*(w.conj()*b).real+c*ww).clamp_min(0.)


def features(history,g,cycles=9,variant="Full",side=0):
    """Return the estimated covariance maps in order (current, lag-one).

    The time intervention permutes the earlier contrast in a four-cycle.
    Both marginal spectra and every increment retain their original sign.
    """
    r,idx,w,prior,filt=geometry(g,history.device,side)
    v=history[:,r].double()
    dx=v.diff(dim=2)
    if variant=="Permute":
        dx=dx.clone()
        dx[:,:,0]=dx[:,:,0].roll(1,1)
    dx-=dx.mean(-1,True)
    unit=dx.square().mean((1,2,3),True).sqrt().clamp_min(EPS)
    z=torch.zeros((*dx.shape[:3],N*N),dtype=torch.double,device=dx.device)
    z[...,idx]=dx/unit
    fourier=torch.fft.fft2(z.unflatten(-1,(N,N)))/len(idx)
    del z
    empirical=fourier.abs().square().mean((1,2))
    kw=torch.fft.fft2(w)
    kw2=torch.fft.fft2(w.abs().square())
    norm=blur(torch.ones_like(prior),w,kw,kw2).clamp_min(1.e-9)
    estimate=prior
    for j in range(cycles):
        intensity=blur(estimate,w,kw,kw2)
        factor=blur(empirical/intensity.clamp_min(1.e-12),w,kw,kw2)/norm
        improve=estimate*factor
        if variant=="RawWindow":improve=empirical
        mass=improve.sum((-2,-1),True)
        smooth=convolution(improve,filt).real.clamp_min(0.)
        estimate=(.86*improve+.14*smooth+.0008*(mass+1.e-12)*prior)
        estimate[:,0,0]=0.
        estimate/=estimate.sum((-2,-1),True).clamp_min(1.e-32)
    # Hermitian coherence with finite-sample shrinkage. Rotate the
    # covariance, not any predicted target values.
    cross=(fourier[:,:,1]*fourier[:,:,0].conj()).mean(1)
    c=convolution(cross,filt)
    den=convolution(empirical,filt).real.clamp_min(0.)
    corr=c/(den+.022*den.mean((-2,-1),True)+1.e-20)
    if variant=="NoDrift":corr=corr.real
    corr=corr/(corr.abs().clamp_min(1.))*.975
    if variant=="SpaceOnly":corr=corr*0.
    a=torch.fft.ifft2(estimate,norm="forward").real
    lag=torch.fft.ifft2(estimate*corr,norm="forward").real
    return torch.stack((a,lag),1)


@lru_cache(None)
def pair(g,a,device):
    layout=design(g)[a]
    where={tuple(x):j for j,x in enumerate(layout)}
    station=[(i,j) for i,j,t in layout if t==0]
    points=[(i,j,0)for i,j in station]+[(i,j,-1)for i,j in station if (i,j,-2)in where]
    s=np.array(points+[(i,j,0)for i,j in CORE])
    d=s[:,None]-s[None,:]
    h=np.where(d[:,:,2:]<0,-d,d)
    flat=h[:,:,2]*(N*N)+(h[:,:,0]%N)*N+h[:,:,1]%N
    now=[where[i,j,t]for i,j,t in points]
    prev=[where[i,j,t-1]for i,j,t in points]
    val=lambda v:torch.as_tensor(v,device=device)
    return val(flat),val(now),val(prev),len(station)


def operator(maps,g,a,ridge=.007):
    ix,i,j,cols=pair(g,a,maps.device)
    cov=maps.flatten(1)[:,ix]
    m=len(i)
    eye=torch.eye(m,device=cov.device,dtype=cov.dtype)
    # Unknown spatial constant per time slice. These directions have no
    # effect on the estimated AC field. Approximate a common intercept
    # from current increments only for the DC reconstruction.
    center=eye.clone()
    center[:cols,:cols]-=1./cols
    center[cols:,cols:]-=1./(m-cols)
    k=center@cov[:,:m,:m]@center
    link=center@cov[:,:m,m:]
    matrix=k+eye*ridge
    w=torch.linalg.solve_ex(matrix,link,check_errors=False)[0]
    w=center@w
    prior=cov[:,m:,m:]
    residual=prior-w.transpose(-1,-2)@link
    def trace(z):return z.diagonal(dim1=-1,dim2=-2).mean(-1)-z.mean((-1,-2))
    gain=1.-trace(residual)/trace(prior).clamp_min(1.e-14)
    return w,gain.clamp(0.,1.),trace(residual).clamp_min(0.)


def apply(v,w,g,a):
    _,i,j,n=pair(g,a,v.device)
    delta=v[...,i].double()-v[...,j].double()
    value=delta@w
    return value-value.mean(-1,True)+delta[...,:n].mean(-1,True)


def checks(device):
    torch.manual_seed(7240117)
    for g in (4,14):
        r,idx,w,prior,filt=geometry(g,device)
        n=len(source_book("Cavity",g)[0])
        # Direct sum of three distinct cosine/sine spectra.
        small=torch.zeros_like(prior)
        check=torch.zeros_like(prior)
        for x,y,d in [(3,-7,.5),(4,9,.3),(-5,0,.2)]:
            small[x,y]=d
            check+=d*(torch.roll(w,(x,y),(0,1))-w*w[-x,-y]).abs().square()
        actual=blur(small,w,torch.fft.fft2(w),torch.fft.fft2(w.abs().square()))
        torch.testing.assert_close(check,actual,atol=1.e-11,rtol=1.e-10)
        h=torch.randn((7,n),device=device,dtype=torch.double)
        h[0]=5.
        f=features(h,g)
        torch.testing.assert_close(f,features(h*-3.+1.,g),rtol=2.e-8,atol=1.e-9)
        for a in range(6):
            ix,_,_,_=pair(g,a,device)
            k=f.flatten(1)[:,ix]
            torch.testing.assert_close(k.transpose(1,2),k,rtol=1.e-7,atol=1.e-10)
            assert torch.linalg.eigvalsh(k).min()>-1.e-10
            v=torch.randn((7,11,75),device=device,dtype=torch.double)
            w0,q,c=operator(f,g,a)
            u=apply(v,w0,g,a)
            torch.testing.assert_close(apply(2.-v,w0,g,a),-u)
            assert torch.isfinite(u).all() and q.min()>=0 and q.max()<=1
        print("checked",g,len(idx),float((actual-check).abs().max()),flush=True)


if __name__=="__main__":
    from reach53.budget import configure
    configure()
    checks("cuda")
