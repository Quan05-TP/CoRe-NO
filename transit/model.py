"""Learn a damped propagator from exterior samples. No per-system code paths."""
import torch
import numpy as np
from torch import nn
from evolve import panel,net
from pathway.model import Route,CONTROLS
from candidate.ensemble import _join

CHECKS=("Static","Single","Blind","Reverse","FixedSpace")
ARMS=("Flow",)+CHECKS+("NoProbe","NoPriorMotion")+CONTROLS


def geometry():
    # Keep one representative of each conjugate pair.
    i,j=np.mgrid[-6:7,-6:7]
    use=(i>0)|((i==0)&(j>0))
    k=np.stack((i[use],j[use]),1)*np.pi/10
    s=np.argwhere(panel.MASK)-9.5
    c=np.indices((10,10)).reshape(2,-1).T-4.5
    return k,s,c


def advance(real,imag,a,b):
    return real*a-imag*b,real*b+imag*a


class Flow(Route):
    def __init__(self,arm):
        super().__init__(arm if arm in CONTROLS else "Route")
        self.arm=arm
        if arm in CONTROLS:
            return
        del self.net
        k,s,c=geometry()
        for name,v in (("k",k),("sites",s),("dest",c),("cos",np.cos(s@k.T)),("sin",np.sin(s@k.T))):
            self.register_buffer(name,torch.tensor(v,dtype=torch.float32))
        def mlp(n,m):
            return nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,m))
        self.law=mlp(14,6)
        self.read=mlp(14,2)
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def poles(self,z):
        # Prefix-only contextual law, invariant to a global offset and scale.
        u=z[:,:3]-z[:,:3].mean((1,2),keepdim=True)
        u=u/u.square().mean((1,2),keepdim=True).clamp_min(1.e-10).sqrt()
        a,b=u@self.cos/4,-u@self.sin/4
        power=a.square()+b.square()
        corr=a[:,1:]*a[:,:2]+b[:,1:]*b[:,:2]
        cross=b[:,1:]*a[:,:2]-a[:,1:]*b[:,:2]
        act=(u[:,1:]-u[:,:2]).square().mean(-1)
        curve=(u[:,2]-2*u[:,1]+u[:,0]).square().mean(1,keepdim=True)
        extra=torch.cat((act,curve),1)[:,None].expand(-1,len(self.k),-1)
        k=self.k[None].expand(len(z),-1,-1)
        desc=torch.cat((k,k.square().sum(2,keepdim=True),power.transpose(1,2),
            corr.transpose(1,2),cross.transpose(1,2),extra, (cross.sum(1)*k[...,0])[...,None]),2)
        if self.arm=="Static":
            desc=torch.cat((desc[:,:,:3],torch.zeros_like(desc[:,:,3:])),2)
        out=self.law(desc.asinh())
        theta=out[:,:,0].tanh()*np.pi
        radius=(-.7*out[:,:,1].sigmoid()).exp()
        # Real 2x2 block for the complex evolution operator.
        return radius*theta.cos(),radius*theta.sin(),out[:,:,2:].tanh(),desc

    def transport(self,z,inspect=False):
        a,b,mix,desc=self.poles(z)
        mode=self.arm
        dz=z[:,1:]-z[:,:-1]
        vel=dz/dz[:,:2].square().mean((1,2),keepdim=True).clamp_min(1.e-9).sqrt()
        k=self.k[None]+.15*mix[:,:,2:]
        if mode=="FixedSpace":
            k=self.k[None].expand_as(k)
        phase=k@self.sites.T
        cos,sin=phase.cos(),phase.sin()
        x=vel@cos.transpose(1,2)/4
        y=-vel@sin.transpose(1,2)/4
        # Predict measurements 4 and 5 from the first three. Fit both horizons.
        r=x[:,1]+mix[:,:,0]*x[:,0]
        i=y[:,1]+mix[:,:,0]*y[:,0]
        p,q=advance(r,i,a,b)
        u,v=advance(p,q,a,b)
        pred=torch.stack((p,u),1)@cos-torch.stack((q,v),1)@sin
        pred=pred/len(self.k)**.5
        target=vel[:,2:]
        loss=((pred-target).square().mean((1,2))/(.1+target.square().mean((1,2)))).mean()
        cross=torch.stack((p*x[:,2]+q*y[:,2],u*x[:,3]+v*y[:,3]),2).mean(2)
        forecast=(p*p+q*q+u*u+v*v)*.5
        energy=(x[:,2:].square()+y[:,2:].square()).sum(1)*.5
        # Squared predictive coherence of the causal continuation with late readings.
        support=cross.relu().square()/((forecast+.05)*(energy+.05))
        if mode=="Blind":
            support=torch.ones_like(support)
            cross=forecast=energy=torch.zeros_like(support)
        if mode=="Reverse":
            b=-b
        # Shared propagator from both launch times to the same final increment.
        start_x=x[:,3]+mix[:,:,0]*x[:,2]+mix[:,:,1]*x[:,1]
        start_y=y[:,3]+mix[:,:,0]*y[:,2]+mix[:,:,1]*y[:,1]
        one,two=advance(start_x,start_y,a,b)
        end_x,end_y=advance(one,two,a,b)
        if mode=="Single":
            end_x,end_y=one,two
        # Two half displacements compose to one physical spatial translation.
        half=k@(.5*self.dest.T)
        hc,hs=half.cos(),half.sin()
        cc=hc.square()-hs.square()
        ss=2*hc*hs
        context=torch.cat((desc[:,:,:6],mix[:,:,:2],torch.stack((a,b,cross,forecast,energy,support),2)),2)
        w=self.read(context.asinh()).tanh()*(.01+.99*support[...,None])
        def field(re,im):
            return ((re[:,:,None]*cc-im[:,:,None]*ss).sum(1))/len(self.k)**.5
        scale=(dz.square().mean((1,2))+1.e-6).sqrt()[:,None]
        motion=scale*.20*field(end_x*w[:,:,1],end_y*w[:,:,1])
        mid=scale*.10*field(one*w[:,:,0],two*w[:,:,0])
        if inspect:
            return pred,target,support,a,b,motion
        return _join(mid,motion),loss

    def forward(self,x):
        initial,shift,*_=self.evidence(x)
        prior=_join(initial[:,0]+shift,initial[:,1]).float()
        if self.arm in CONTROLS:
            return prior+self.gain*self.net(x)
        z=x.flatten(2).index_select(2,self.ids)
        delta,probe=self.transport(z)
        if self.arm=="NoPriorMotion":
            prior=prior.mean(1,keepdim=True)
        y=prior+delta
        if self.training and self.arm!="NoProbe":
            return y,probe
        return y


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return Flow(arm)
