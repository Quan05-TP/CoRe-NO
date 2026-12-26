"""Continuous motion hypotheses. Inference receives no sample clock or medium.

The query is a restriction of an unknown space-time field. For a given
law the conditional mean is linear. All nonlinearity here comes from
deciding which laws the *same* observation history distinguishes.
"""
import math
import torch
from inverse29.generators import grid
from frontier36 import risk


def spacetime(device):
    q=torch.tensor(grid(risk.MODE),device=device,dtype=torch.double)
    idx=risk.geometry(device)[3]
    return torch.cat((q[:75],q[75:235][idx],q[235:][idx]))


def optics(n,m,device,seed=38017199):
    # Angular quadrature approximating waves in a plane and in three
    # dimensions. Allow near-grazing as well as nearly normal incidence.
    g=torch.quasirandom.SobolEngine(12,seed=seed,scramble=True)
    a=g.draw(n,dtype=torch.double).to(device)
    angle=a[:,0:1]*math.tau
    width=(a[:,1:2].square()*2.8+.065)
    clock=(a[:,2:3]*2.28-1.).exp()
    freq=(a[:,3:4]*1.69-1.07).exp()
    freq=torch.where(a[:,4:5]<.33,freq*1.69,freq)
    roll=a[:,5:6]
    spread=a[:,6:7]*.54+.04
    dim=a[:,7:8]
    narrow=a[:,8:9]
    mode=a[:,9:10]
    phase=a[:,10:11]
    # Draws in one latent law have a common temporal band and
    # angular support. Nearby sources induce front curvature.
    e=torch.quasirandom.SobolEngine(5,seed=seed+7,scramble=True)
    x,y,z,r,p=[v.to(device) for v in e.draw(m,dtype=torch.double).T]
    tilt=angle+torch.where(mode>.38,x*math.tau,width*math.sqrt(12.)*(x-.5))
    normal=torch.where(dim<.33,0.,(2.*y-1.))
    normal=torch.where((dim>.77)&(mode<.38),(.98*phase+.12*(y-.5)).clamp(0.,1.),normal)
    sine=(1.-normal.square()).sqrt()
    f=torch.where(narrow<.38,1.+spread*2.*(z-.5),z.pow(.5+.88*roll))
    band=f*freq
    k1=tilt.cos()*sine*band
    k2=tilt.sin()*sine*band
    omega=clock*band
    omega=omega*(1.+(a[:,11:12]-.5)*.08*(r-.5))
    mag=torch.exp(-.5*(z/(.58+.4*roll)).pow(5.))
    return torch.stack([k1,k2,-omega],2),mag,clock,mode


def transport(n,m,device,seed=38018173):
    # An advected scalar, a velocity or a compensating derivative,
    # with optional independently decorrelating high spatial frequencies.
    u=torch.quasirandom.SobolEngine(13,seed=seed,scramble=True).draw(n,dtype=torch.double).to(device)
    e=torch.quasirandom.SobolEngine(5,seed=seed+7,scramble=True)
    a,b,c,d,g=[v.to(device)*2.-1. for v in e.draw(m,dtype=torch.double).T]
    q=torch.arange(n,device=device)[:,None]%4
    slope=(u[:,0:1]*3.8-2.61).exp()
    ratio=(u[:,1:2]*3.-1.5).exp()
    speed=(u[:,2:3]*5.6-5.18).exp()
    theta=torch.where(q==0,0.,torch.where(q==1,.5*math.pi,math.pi*u[:,3:4]))
    s=theta.cos()
    t=theta.sin()
    h=torch.erfinv(a)*math.sqrt(2.)
    l=torch.erfinv(b)*math.sqrt(2.)
    roll=u[:,4:5]
    # Smooth rolls are allowed to exchange heat in opposite directions.
    h=torch.where(roll>.52,(u[:,5:6]*.48+.06)*h+1.,h)
    scale=1.+(d>.63)*u[:,6:7]*2.7
    h=h*slope*scale
    l=l*slope*ratio*scale
    k1=s*h-t*l
    k2=t*h+s*l
    heading=u[:,7:8]*math.tau
    drift=k1*heading.cos()+k2*heading.sin()
    random=(u[:,8:9]-.35).clamp_min(0.)*1.32
    omega=speed*(drift+random*torch.erfinv(c)*slope*scale)
    omega=omega+torch.where(u[:,9:10]<.3,speed*(u[:,10:11]+.2)*g,0.)
    power=(u[:,11:12]*3).floor()
    mag=(h.abs()/slope/scale).pow(power)*scale.pow(-.7-1.2*u[:,12:13])
    return torch.stack([k1,k2,-omega],2),mag,speed,roll


def synth(points,params):
    k,mag,_,_=params
    phi=k@points.T
    w=mag/mag.square().sum(1,True).sqrt()
    state=torch.cat([phi.cos(),phi.sin()],1)*w.repeat(1,2)[:,:,None]
    return torch.cat([state[:,:,:75],state[:,:,75:91]-state[:,:,91:]],-1)


def covariance(s):
    return s.transpose(1,2)@s


def archive(n=384,m=224,device="cuda",batch=64):
    p=spacetime(device)
    parts=[]
    ids=[]
    for i,fn in enumerate((optics,transport)):
        v=fn(n,m,device)
        for j in range(0,n,batch):
            h=tuple(k[j:j+batch] for k in v)
            a=covariance(synth(p,h))
            parts.append(a)
            ids.extend([i]*len(a))
    return torch.cat(parts),torch.as_tensor(ids,device=device)
