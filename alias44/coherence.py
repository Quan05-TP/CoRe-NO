"""Infer relative scale and speed from the evidence in a single exterior.

The candidate correlations describe an isotropic three dimensional field
of freely propagating linear waves, translation with random sweeping, or
independent snapshots with the identical spatial covariance. Everything
is computed on grid and frame indices without access to physical units.
"""
import numpy as np


def frame(coords,steps,lags,times,bands,aspect):
    # C(r,t)=E[sinc(Kr) cos(Kct)] for a symmetric Gaussian
    # radial frequency ~ N(0,band^2). Use a Gauss-Legendre integral
    # over direction for stability at zero spatial separation.
    # First integrate over K, leaving a bounded function of angle.
    rows=[]
    info=[]
    z,w=np.polynomial.legendre.leggauss(160)
    r,t=np.unique(coords[:,[0,1,2]],axis=0,return_inverse=True)
    dx,dy,dt=r.T
    for stretch in aspect:
        length=np.hypot(dx*stretch,dy/stretch)
        for band in bands:
            grid=band*length[:,None]*z
            for speed in steps:
                value=np.exp(-.5*(grid+band*dt[:,None]*speed)**2)@(.5*w)
                rows.append(value)
                info.append((1,band,speed,stretch))
    for pitch in lags:
        radius=(dx**2+dy**2)/pitch**2
        spatial=np.exp(-.5*radius)
        for scale in times:
            # Mixture over unobserved translation velocities. The
            # denominator for the two-dimensional Gaussian convolution
            # is 1+(sigma*dt/pitch)^2.
            decay=1.+(dt*scale)**2
            rows.append(np.exp(-.5*radius/decay)/decay)
            info.append((2,pitch,scale,0.))
        rows.append(spatial*(dt==0.))
        info.append((0,pitch,0.,0.))
    return np.asarray(rows)[:,t.reshape(-1)],np.asarray(info)


def families(xyz,which="full"):
    # xyz is in the order observed, +2, +1.
    args=([.35,.55,.85,1.3,2.,3.,4.6,7.], [.7,1.4,2.8,5.6,11.2,22.4],
          [.009,.05,.21,.6,1.35], [.15,.24,.38,.6,.95,1.5,2.35], [.77,1.,1.3])
    if which=="fast":args=(args[0][2:7],args[1],args[2],args[3],[1.])
    diff=np.abs(xyz[:,None]-xyz[None]).reshape(-1,3).astype(float)
    raw,meta=frame(diff,*args)
    return raw.reshape(-1,len(xyz),len(xyz)),meta


def factors(xyz,which="full",noise=(.002,.032,.18),builder=families,variance=False):
    # Remove the unknown additive level using an orthonormal
    # contrast basis. Marginalize common scale using angular density.
    n=len(xyz)-32
    d=n-1
    eye=np.eye(n)
    q=np.linalg.qr(eye[:,1:]-eye[:,:1],mode='reduced')[0]
    raw,meta=builder(xyz,which)
    cross=(raw[:,n:n+16,:n]-raw[:,n+16:,:n])@q
    cov=q.T@raw[:,:n,:n]@q
    result=[]
    for eps in noise:
        r=cov+np.eye(d)*eps**2
        chol=np.linalg.cholesky(r)
        logdet=2.*np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1)
        v=np.linalg.inv(chol)
        proj=cross@v.transpose(0,2,1)
        op=proj@v
        precision=v.transpose(0,2,1)@v
        info=np.column_stack([meta,np.full(len(meta),eps),logdet])
        if variance:
            left=raw[:,n:n+16,n:n+16]+raw[:,n+16:,n+16:]
            right=raw[:,n:n+16,n+16:]+raw[:,n+16:,n:n+16]
            var=np.trace(left-right,axis1=1,axis2=2)
            remain=var-(proj*proj).sum((1,2))
            assert (remain>=-1.e-8).all()
            info=np.column_stack([info,remain.clip(0.),var])
        result.append((info,op,precision))
    return (q,)+tuple(np.concatenate(a)for a in zip(*result))


def exterior(x,xyz,which="full",builder=families):
    n=x.shape[1]
    assert n+32==len(xyz)
    q,m,h,g=factors(xyz,which,builder=builder)
    b=(x.astype(float)-x[:,:1])@q
    i,j=np.triu_indices(n-1)
    a=(b[:,i]*b[:,j])@(g[:,i,j]*(1.+(i!=j))).T
    assert a.min()>-1.e-10
    ll=-.5*((n-1)*np.log(np.maximum(a,1.e-30))+m[None,:,-1])
    return b,m,h,ll


def weights(logits):
    v=np.exp(logits-logits.max(1,keepdims=True))
    return v/v.sum(1,keepdims=True)


def synth(b,h,w):
    matrix=h.transpose(2,0,1).reshape(-1,16)
    def compute(i):
        prod=b[i:i+96,:,None]*w[i:i+96,None,:]
        return prod.reshape(len(prod),-1)@matrix
    return np.concatenate([compute(i)for i in range(0,len(b),96)])


def diagnose(x,xyz,which="full"):
    b,m,h,ll=exterior(x[:,:75],xyz,which)
    y=x[:,355:].astype(float).reshape(13,576,16)
    assert y.shape[0]==13
    rms=lambda v:np.linalg.norm(v,axis=2).mean(1)
    def assess(name,w):
        output=synth(b,h,w)
        risk=rms(y-output.reshape(y.shape))/rms(y)
        print(name,np.round(risk,4).tolist(),flush=True)
        n=np.array([w[:,m[:,0]==i].sum(1)for i in range(3)])
        print("usage",np.round(n.reshape(3,13,576).mean(2),3).tolist(),flush=True)
    for family in ((0,1,2),(1,),(0,2)):
        prior=sum((m[:,0]==k)/(m[:,0]==k).sum()for k in family)
        prior=np.where(prior>0.,np.log(np.maximum(prior,1.e-100)),-np.inf)
        for temp in (1.,3.,7.):
            assess((family,temp),weights(ll/temp+prior))
