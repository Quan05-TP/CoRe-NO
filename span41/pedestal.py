"""Exterior inverse with a broad, weak component and a sharp arrival.

Older H36 histories exhibit a low-frequency offset before the nominal
pulse. This empirical component carries directional information. It can
be a simulation or transducer artifact. A conditional estimate that uses
it does not demonstrate acoustic causality.
"""
import torch
from . import rays as R
from frontier36 import risk


def kernel(h,q,gradient=False,pedestal=.0109,decay=.0027):
    a,b,t=q.T
    u,v,d,r,c=h.unsqueeze(-1).unbind(-2)
    rho=a*a+b*b
    z=rho*r-2.*(a*u+b*v)
    norm=(1.+z*r).clamp_min(1.e-4).sqrt()
    delay=z/(norm+1.)
    f=c*t-d-delay
    wide=-pedestal*(-decay*f.abs()).exp()
    if not gradient:return (R.screen(f)+wide)/norm
    k,s=R.screen(f,True)
    signal=(k+wide)/norm
    su=(s-decay*f.sign()*wide)/norm
    fd=(su+signal*r/norm)/norm
    partial=-.5*fd*(rho-delay.square())-signal*delay/norm
    return signal,torch.stack([fd*a,fd*b,-su,partial],-2)


def cavity(device="cuda",n=8192,centers=(4.,16.,-8.,-20.,28.,40.),
           speeds=(3.,5.),ridge=1.e-7,degree=0,pedestal=.0109,decay=.0027):
    q,Q=R.geom(device,degree)
    a=torch.quasirandom.SobolEngine(4,seed=413633,scramble=True).draw(n,dtype=q.dtype).to(device)
    angle=torch.pi*2.*a[:,0]
    proj=(1.-a[:,1].square()).sqrt()
    radius=(-1.92-2.82*a[:,3]).exp()
    bank=torch.stack((proj*angle.cos(),proj*angle.sin(),a[:,2]-.5,radius,a[:,0]*0.),1)
    cn,sp=torch.meshgrid(q.new_tensor(centers),q.new_tensor(speeds),indexing="ij")
    offset=q.new_zeros(cn.numel(),1,5)
    offset[:,0,2]=cn.flatten()
    offset[:,0,4]=sp.flatten()
    bank=bank+offset
    def atom(h,xyz,diff=False):
        return kernel(h,xyz,diff,pedestal,decay)
    z=R.normalize(atom(bank,q[:75]),Q)
    mag=(z.square().sum(-1,True)+ridge).sqrt()
    keys=(z/mag).flatten(0,1).T.contiguous().float()
    return q,Q,bank,keys,ridge,atom
