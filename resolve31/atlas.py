"""Source-only conditional regression of the signed deep increment.

Every dictionary entry has a simulated exterior and a co-registered
interior. Horizontal reflections use the 72 observations for which
this is an exact symmetry of the array. The other three measurements
remain available to all other candidate readers.
"""
import numpy as np
import torch
from continuum25 import intake as I
from .learn import MODE
from escape30 import laws as L


def transforms(device):
    points=I.sites()[I.arrays()[MODE]][:72]
    assert points.shape==(72,3)
    pairs={tuple(t):k for k,t in enumerate(points)}
    delta=[(k,pairs[i,j,t-1])for k,(i,j,t)in enumerate(points)
           if (i,j,t-1)in pairs]
    assert len(delta)==52
    refl=[pairs[19-i,j,t]for i,j,t in points]
    cols=np.array([(i,j)for i in range(4)for j in range(4)])
    out=(3-cols[:,0])*4+cols[:,1]
    tensor=lambda v:torch.as_tensor(v,dtype=torch.long,device=device)
    return tensor(refl),tensor(out),tensor(np.asarray(delta).T)


def embedding(x,geometry):
    v=x.double()
    centered=v-v.mean(1,keepdim=True)
    inc=v.index_select(1,geometry[2][0])-v.index_select(1,geometry[2][1])
    s=L.rms(centered)
    r=L.rms(inc)
    # Compare site-matched changes, profile shape and relative rate.
    speed=(r/s).clamp(1.e-6,4.).log()
    h=centered/s
    d=inc/r
    weight=(.49+.16*torch.tanh(speed+1.)).sqrt()
    u=torch.cat([h*(weight/np.sqrt(72.)),d*((1.-weight.square())/52.).sqrt()],1)
    return u,r,speed


def prepare(x,y):
    geometry=transforms(x.device)
    a,b,_=geometry
    t=x[:,:72]
    level=torch.cat([t,t.index_select(1,a)],0)
    targets=torch.cat([y,y.index_select(1,b)],0).double()
    u,r,speed=embedding(level,geometry)
    increments=L.bound(targets/r,targets.new_tensor(12.))
    assert torch.isfinite(increments).all()
    return geometry,u.T.contiguous(),increments,speed.T.contiguous()


def forecast(x,lib,n=64):
    geometry,keys,outcomes,sigma=lib
    q,r,speed=embedding(x[:,:72],geometry)
    corr=q@keys
    # Signed matches handle changes of gauge. Keep a rate penalty;
    # two nearly time-independent profiles can have opposite motion.
    dist=2.-2.*corr.abs()+.095*(speed-sigma).square()
    d,idx=dist.topk(n,largest=False,sorted=True)
    sign=corr.gather(1,idx).sign()[...,None]
    S=keys.T[idx]*sign
    Y=outcomes[idx]*sign
    temp=(d[:,20:21]*.48).clamp(.018,.32)
    w=torch.softmax(-d/temp,1)
    mean=(w[:,None]@Y)[:,0]
    # Local tangent correction centered on the mean. Dual weighted ridge.
    # The fit depends on each row's simulated neighbors only.
    s=(w[:,None]@S)[:,0]
    a=(S-s[:,None])*w.sqrt()[...,None]
    b=(Y-mean[:,None])*w.sqrt()[...,None]
    z=q-s
    G=a@a.transpose(1,2)
    ridge=(.016*d[:,10:11]).clamp(.002,.019)
    M=G+torch.eye(n,dtype=G.dtype,device=G.device)[None]*ridge[...,None]
    K=torch.linalg.cholesky(M)
    u=torch.cholesky_solve(a@z[...,None],K)
    pred=mean+(u.transpose(1,2)@b)[:,0]
    var=(w[...,None]*(Y-mean[:,None]).square()).sum(1).mean(1,keepdim=True)
    note=torch.cat((d[:,:1],d[:,10:11],w.square().sum(1,keepdim=True),
                    var.sqrt(),L.rms(pred),L.cosine(pred,mean)),1)
    return torch.cat((pred*r,mean*r,note),1)


def collect(x,lib,batch=256):
    return torch.cat([forecast(t,lib)for t in x.split(batch)],0)


def oscillator(n,device,seed):
    # The generator-informed positive control comes with an explicitly
    # stated prior, available equally to the candidate baselines.
    from escape30 import aperture
    cov=aperture.periodic(MODE)
    ev,q=np.linalg.eigh(cov)
    assert ev.min()>-1.e-8
    root=q*np.sqrt(np.maximum(ev,0.))
    rng=np.random.default_rng(seed)
    arr=(rng.normal(size=(n,91))@root.T).astype("f4")
    return torch.as_tensor(arr,device=device)
