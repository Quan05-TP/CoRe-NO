"""Joint covariance of pressure-like scalars and longitudinal/transverse velocities.

The data-independent dictionary uses time in frame units and space in cell
units. No task identifier, material coefficients or target field statistics.
"""
from functools import lru_cache
import numpy as np
from . import menu

# speed, length, dispersion, velocity relation and level of unresolved energy
SPECS=tuple((s,l,kind,noise) for s,l,noise in
            [(.16,.65,.07),(.19,1.4,.05),(.32,2.,.1),(.8,1.7,.16),
             (1.7,3.,.1),(3.1,4.,.05),(4.8,5.,.05),(5.7,4.,.1)]
            for kind in ("sound","independent","roll","advect"))
B=len(SPECS)
M=320
DEST=np.array([(t,0,a,b) for t in (9,10) for a,b in menu.CENTER])
U=np.cos(np.pi/4*(np.arange(4)[:,None]+.5)*np.arange(4))/np.sqrt(2.)
U[:,0]/=np.sqrt(2.)
ROT=np.kron(U,U)
BAND=(np.arange(4)[:,None]**2+np.arange(4)**2).ravel()


def feature(coords,s,l,kind):
    t,c,x,y=coords.T
    j=np.arange(M)+.5
    a=np.pi*2*j*.61803398875
    rho=np.sqrt(-2*np.log(j/M))/l
    dx,dy=np.cos(a),np.sin(a)
    kx,ky=rho*dx,rho*dy
    freq=s*rho
    if kind in ("roll","advect"):
        ky*=.48
        freq=s*ky*np.sign(np.cos(j*2.17))
    phase=x[:,None]*kx+y[:,None]*ky-t[:,None]*freq
    amp=np.ones_like(phase)
    if kind=="sound":
        amp[c==1]=dx
        amp[c==2]=dy
    elif kind=="roll":
        # Incompressible velocity correlated with a vertical anomaly.
        amp[c==1]=-dy*np.sign(dx)*.48
        amp[c==2]=abs(dx)
    elif kind=="advect":
        # Approximate quadrature between scalar and transverse flow.
        amp[c==1]=-dy*.48
        amp[c==2]=dx
        phase[c!=0]+=np.pi/2.
    amp/=np.linalg.norm(amp,axis=1,keepdims=True)
    return np.column_stack([amp*np.cos(phase),amp*np.sin(phase)])


@lru_cache(maxsize=1)
def atoms():
    z=np.concatenate([menu.PLANS.reshape(-1,4),DEST])
    coords,inv=np.unique(z,axis=0,return_inverse=True)
    inv=inv.ravel()
    obs=inv[:-32].reshape(-1,75)
    y=inv[-32:]
    kernels=[]
    for s,l,kind,noise in SPECS:
        phi=feature(coords,s,l,kind)
        k=phi@phi.T
        if kind=="independent":
            k*=coords[:,1,None]==coords[None,:,1]
        k+=noise*np.eye(len(coords))
        kernels.append(k)
    return np.stack(kernels),obs,y


def center_gram(k,channels):
    # Remove one independent intercept from each field by restricted likelihood.
    design=np.eye(3)[channels]
    design=design[:,design.any(0)]
    a=np.linalg.inv(k)
    q=a@design
    b=design.T@q
    r=a-q@np.linalg.solve(b,q.transpose(0,2,1))
    logdet=np.linalg.slogdet(k)[1]+np.linalg.slogdet(b)[1]
    return r,logdet,len(channels)-design.shape[1]


def maps(k,u,y,channels):
    r,det,df=center_gram(k[:,u][:,:,u],channels)
    cross=k[:,u][:,:,y[16:]]-k[:,u][:,:,y[:16]]
    cross=cross@ROT
    kernel=r@cross
    d=k[:,y[16:]]-k[:,y[:16]]
    cov=ROT.T@(d[:,:,y[16:]]-d[:,:,y[:16]])@ROT
    prior=np.diagonal(cov,axis1=-2,axis2=-1)
    post=prior-(cross*kernel).sum(1)
    if (post<0).any():
        raise ValueError("nonpositive residual covariance")
    return r,det,df,kernel,prior,post


@lru_cache(maxsize=2)
def build(idx):
    k,obs,y=atoms()
    return maps(k,obs[idx],y,menu.PLANS[idx,:,1])


@lru_cache(maxsize=1)
def pilot():
    k,obs,y=atoms()
    return maps(k,obs[0,:50],y,menu.FIRST[:,1])


def evidence(z,p):
    r,det,df,kernel,prior,post=p
    pr=(z@r).transpose(1,0,2)
    v=(pr*z[:,None]).sum(2).clip(1.e-10)/df
    score=-.24*(det[None]+df*np.log(v))
    weight=np.exp(score-score.max(1,keepdims=True))
    weight/=weight.sum(1,keepdims=True)
    d=(z@kernel).transpose(1,0,2)
    return d,v,weight,pr


@lru_cache(maxsize=1)
def reductions():
    # Preposterior reduction under each law. Signed components are
    # conditioned jointly, with a separate intercept per observed channel.
    a=pilot()
    return np.stack([np.sum(a[-1]-build(i)[-1],1)/np.sum(a[-2],1)
                     for i in range(len(menu.PLANS))],1)


def pilot_features(z):
    z=z-z.mean(1,keepdims=True)
    z/=np.sqrt(np.mean(z*z,1,keepdims=True)).clip(1.e-8)
    d,v,w,pr=evidence(z,pilot())
    delta=np.diff(z.reshape(-1,5,10),axis=1)
    activity=np.sqrt(np.mean(delta**2,(1,2)))
    contrast=np.sqrt(np.mean(np.diff(delta,axis=1)**2,(1,2)))
    return np.column_stack([np.sqrt(w),activity,contrast]),w@reductions()


def posterior(z,idx):
    p=build(idx)
    d,v,w,pr=evidence(z,p)
    mean=(d*w[:,:,None]).sum(1)
    # Precision leave-block-out for the last two scalar frames of the pilot.
    hold=np.arange(30,50)
    blocks=np.linalg.inv(p[0][:,hold][:,:,hold])
    residual=(pr[:,:,hold].transpose(1,0,2)@blocks).transpose(1,0,2)
    probe=np.mean(residual**2,2)
    weights=w/(probe+.03)**2
    weights/=weights.sum(1,keepdims=True)
    cross=(d*weights[:,:,None]).sum(1)
    family=[]
    for j in range(4):
        f=w[:,j::4]
        family.append((d[:,j::4]*f[:,:,None]).sum(1)/f.sum(1,keepdims=True).clip(1.e-15))
    prior=(w*v)@p[-2]
    irreducible=(w*v)@p[-1]
    conflict=((d-mean[:,None])**2*w[:,:,None]).sum(1)
    rem=irreducible+conflict
    reduction=(1-rem/prior.clip(1.e-12)).clip(0,1)
    shrink=mean*reduction
    return np.stack([mean,cross,shrink,*family],-1),np.stack([
        reduction,np.log1p(mean**2/rem.clip(1.e-12)),np.log1p(conflict),
        np.log1p(irreducible),np.broadcast_to(BAND/18,mean.shape),
        np.broadcast_to((w*w).sum(1,keepdims=True),mean.shape),
        np.broadcast_to(np.log1p((probe*w).sum(1,keepdims=True)),mean.shape)],-1)
