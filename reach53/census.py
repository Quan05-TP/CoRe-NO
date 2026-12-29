"""A conditional distribution of distances for a two-component continuation.

Only a single 75-value observation is ever visible to the reader. Training
supervision is the pullback of the centered loss to a two-dimensional plane,
including the norm orthogonal to that plane. No trajectory or PDE labels.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aperture_reader import scale
from .census_fit import train
from .frames import objective_pair,risk,dct
from .frontier import centered
from .horizon_readers import Control
from .operator import dense

ARMS=("Census","Coupled","Uncorrected","OnePoint","NoRemainder","NoZeros","PilotScale","NoEvidence")
SUPPORT=12
STEPS=(0.,.20,.40,.60,.80,1.,1.20,1.45)
COST=.003


def rms(x,eps=1.e-8):
    return x.square().mean(-1,True).clamp_min(eps*eps).sqrt()


def decompose(v,low):
    a=(v@low)@low.T
    return torch.stack((a,v-a),1)


def project(y,q):
    # y and q are centered. q has two orthogonal rows, each allowed to vanish.
    b=rms(q,1.e-18)
    axis=q/b
    c=(y[:,None]*axis).mean(-1)
    left=y-(c[...,None]*axis).sum(1)
    return torch.cat((c,rms(left,1.e-16)),1)


def risks(points,lengths,grid):
    # Distances to [a_l |p_l|, a_h |p_h|, 0]. Use the difference of squares
    # to avoid cancellation when a displacement is small.
    move=grid[None]*lengths[:,None]
    size=move.square().sum(-1)
    dx=size[:,None]-2.*(points[:,:,:1]*move[:,None,:,0]+points[:,:,1:2]*move[:,None,:,1])
    base=points.square().sum(-1,True)
    return dx/((base+dx).clamp_min(1.e-16).sqrt()+base.clamp_min(1.e-16).sqrt()),size


def scale_free(points,lengths,grid):
    difference,n2=risks(points,lengths,grid)
    return difference/n2.clamp_min(1.e-12).sqrt()[:,None],n2


def query_grid():
    # Values 0 and 1 remain exact. Every point has a zero alternative.
    return torch.tensor([(i,j)for i in STEPS for j in STEPS],dtype=torch.float32)


def summary(v):
    a=v.abs()
    n=rms(v)
    return torch.cat((n.log(),a.mean(1,True)/n,a.amax(1,True)/n,
            (a<.02*n).float().mean(1,True)),1)


def estimates(p,cloud,base,q,f,g,step):
    # Distinguish agreement after rotations from coherence in the paid field.
    with torch.no_grad():
        x=f[:,0]
        spread=(cloud-cloud.mean(1,True)).flatten(1)
        delta=x[:,9:27]-x[:,:18]
        acc=delta[:,9:]-delta[:,:9]
        summary_sets=(x[:,:75],x[:,75:150],x[:,150:300],x[:,300:],
                      delta,acc,base,q[:,0],q[:,1],spread)
        w=torch.cat([summary(y)for y in summary_sets]+[g[:,0,-5:],step.log(),
                    (p[:,75:76]//6)*.5,F.one_hot(p[:,75].long()%6,6).float()],1)
        assert w.shape[1]==53
        return w.clamp(-9.,9.)


class Census(Control):
    def __init__(self,name):
        super().__init__("SignedMLP")
        assert name in ARMS
        self.name=name
        self.mlp=nn.Sequential(dense(680,512,512),nn.SiLU(),dense(512,256,16))
        self.radius=dense(53,144,SUPPORT*4)
        self.register_buffer("low",torch.from_numpy(dct()[:,1:3].copy()),persistent=False)
        z=query_grid()
        if name=="Coupled":z=z[z[:,0]==z[:,1]]
        self.register_buffer("grid",z,persistent=False)

    def components(self,p):
        f,g,dt,_,unit=self.charts(p)
        # Renormalize temporal secants over all purchased stations.
        step=scale(dt[:,0],.005)
        if self.name!="PilotScale":
            g=torch.cat((g[:,:,:-3],g[:,:,-3:-2]*0.,g[:,:,-2:-1],
                         g[:,:,-1:]+.25*step[:,None].log()),-1)
            f=torch.cat((f[:,:,:75],f[:,:,75:150]/step[:,None],f[:,:,150:300],
                         f[:,:,300:]/step[:,None]),2)
            unit=unit*step
        a=self.mlp(torch.cat((f,g),-1))
        b=self.mlp(torch.cat((-f,g),-1))
        cloud=self.back(.5*(a-b))
        raw=cloud.mean(1)
        base=centered(raw)
        q=decompose(base,self.low)
        feat=estimates(p,cloud,base,q,f,g,step)
        if self.name=="NoEvidence":feat=feat*0.
        z=self.radius(feat).reshape(len(f),SUPPORT,4)
        # Coordinates in units of the signed proposal. Include broad outcomes.
        length=rms(q.detach()).squeeze(-1)
        size=rms(base.detach(),.015)
        xy=(z[:,:,:2]+.80)*length[:,None]
        h=F.softplus(z[:,:,2:3]+.5)*size[:,None]
        if self.name=="NoRemainder":h=h*0.
        if self.name!="NoZeros":
            # An exact flat-response alternative.
            xy=torch.cat((0.*xy[:,:1],xy[:,1:]),1)
            h=torch.cat((0.*h[:,:1],h[:,1:]),1)
        points=torch.cat((xy,h),2)
        if self.name=="OnePoint":
            points=points[:,1:2]
            z=z[:,1:2]
        weight=z[:,:,3].softmax(1)
        curve,n2=scale_free(points,length,self.grid)
        return raw,q,unit,(curve*weight[:,:,None]).sum(1),n2

    def estimate(self,p):
        raw,q,unit,curve,n2=self.components(p)
        if self.name=="Uncorrected":return raw,unit
        score=(curve+COST)*n2.sqrt()
        step=self.grid.index_select(0,score.argmin(1))
        return raw.mean(-1,True)+(step[:,:,None]*q).sum(1),unit


def objective(net,row,weight=.36):
    y=row[:,77:]
    v,q,unit,cost,_=net.components(row[:,:77])
    a,b=objective_pair(y,v,unit)
    direct=.8*risk(centered(a),centered(b))+.2*risk(a,b)
    with torch.no_grad():
        o=centered(y-y[:,:1])/unit.clamp_min(1.e-14)
        t=project(o,q.detach())
        true,_=scale_free(t[:,None],rms(q.detach()).squeeze(-1),net.grid)
    # Norm divided differences are bounded. Fit all feasible interventions.
    fit=(cost-true[:,0].clamp(-1.,1.)).square().mean(1)
    return (direct+.26*fit).mean()


if __name__=="__main__":
    train(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),ARMS,Census,objective,"control55a")
