"""Local phase and transport inference from structured exterior traces."""
import torch
from torch import nn
import numpy as np
from . import layout
from .source import rms
from .operator import register,mlp

def incidence(plan):
    # Every difference uses two paid measurements, no imputation.
    p=np.asarray(plan)
    dist=(p[:,None]-p[None,:]).astype(float)
    r=np.linalg.norm(dist[:,:,:2],axis=2)
    t=dist[:,:,2]
    temporal=(r==0)&(t>0)
    last=np.where(temporal,t,np.inf).argmin(1)
    I=np.eye(len(p))
    D=(I-I[last])*temporal.any(1)[:,None]
    rows=[]
    for scale in (1.,2.):
        for axis in (0,1):
            joint=(dist[:,:,1-axis]==0)&(t==0)
            forward=joint&(dist[:,:,axis]==scale)
            back=joint&(dist[:,:,axis]==-scale)
            rows.extend([(forward-I*forward.sum(1)[:,None]),
                         (back-I*back.sum(1)[:,None])])
    return np.stack([I,D,*rows])

def routes(plan):
    # Local retarded distances and positions. Depend on relative coordinates.
    # For a query j and record i the wave phase is k.(q-x)-omega*delay.
    q=layout.CENTER
    diff=q[:,None]-plan[None,:,:2]
    dist=np.sqrt(np.sum(diff**2,-1))
    tau=(1.5-plan[:,2])[None]+0*dist
    v=dist/tau
    a,b=diff.transpose(2,0,1)
    return np.stack((a/8,b/8,abs(a)/8,abs(b)/8,dist/9,tau/30,
        np.log1p(v)/2.,a/dist,b/dist,
        *(np.cos((dist-tau*c)*f)for c in (.16,.20,.26,.34)for f in (.9,1.8)),
        *(np.exp(-((abs(b)-tau*c)/2.)**2)*np.exp(-.5*(a/w)**2)
        for c in (.45,1.,1.8,3.)for w in (.7,2.))),-1).astype("f4")

class Travel(nn.Module):
    """Nonlinear exterior product -> retarded path bank -> interior response.

    A signed contrast of successive samples and a spatial derivative have
    opposite parity under a reversed propagation direction. Their product
    gives a local orientation cue. Learn speed, dispersion and damping
    mixtures jointly across all target cells. No prechosen sign of response.
    """
    def __init__(self,plan,variant="Travel",w=96,h=24):
        super().__init__()
        self.variant=variant
        k=routes(plan)
        if variant=="Geometry":k=k[:,:,:9]
        register(self,dict(k=torch.tensor(k),d=torch.tensor(incidence(plan),dtype=torch.float32).flatten(0,1).T,
             pts=torch.tensor(np.column_stack((plan[:,:2]/9.5-1,plan[:,2]/32.)),dtype=torch.float32)))
        self.enc=mlp(21,48,h)
        self.kernel=mlp(k.shape[-1],64,h)
        self.branch=mlp(75,192,128)
        self.pre=nn.Linear(128+2*h+4,w)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,w))for _ in range(3)])
        self.head=nn.Linear(w,3)
        self.head.bias.data.zero_()
        self.head.weight.data.mul_(.1)

    def forward(self,z):
        b=len(z)
        a=(z@self.d).view(b,10,75).transpose(1,2)
        t=a[:,:,1:2]
        prod=t*a[:,:,2:]
        if self.variant=="NoFlux":prod=prod*0.
        u=self.enc(torch.cat((a,prod,self.pts.expand(b,-1,-1)),-1))
        w=self.kernel(self.k)
        x=torch.einsum("bih,jih->bjh",u,w)
        c=self.branch(z)[:,None].expand(-1,16,-1)
        g=rms(z[:,:8]-z[:,8:16]).log()
        scale=rms(a[:,:,1]).log()
        l=torch.cat([g,scale,g.exp(),scale.exp()],-1)[:,None].expand(-1,16,-1)
        pooled=u.mean(1,keepdim=True).expand(-1,16,-1)
        b=self.pre(torch.cat((x,pooled,l,c),-1))
        for layer in self.layers:b=b+layer(b)
        out=self.head(b)
        y=out[:,:,0]
        if self.variant!="Free":
            sigma=rms(a[:,:,1])
            # Dynamic reference scale, estimated solely from the exterior.
            y=y*(sigma+.025).sqrt()
        return y
