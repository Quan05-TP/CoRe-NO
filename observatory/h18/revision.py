"""Value of revising a field estimate when the observation origin moves.

The pair shares target increments but the sets of input samples are
not nested. Condition on the common intersection first. For the *same*
fixed target, the new information in either branch can improve a
conditional estimate. Estimate how much it can correct, then couple the
forecasts to this improvement. Only single-origin inputs at deployment.
"""
from pathlib import Path
import sys,math,torch,numpy as np
from torch import nn
from ..h15 import reader,operator
from ..h15.source import norm,rms
from . import aperture,losses

def intersections(plan):
    a=np.asarray(plan,dtype=int)
    b=a+np.array([0,0,1])
    i,j=np.nonzero((a[:,None]==b[None,:]).all(-1))
    if len(i)!=len(set(i)) or len(j)!=len(set(j)):raise ValueError("duplicates")
    return torch.as_tensor(i,dtype=torch.long),torch.as_tensor(j,dtype=torch.long)


def sides(record):
    """Coordinate-wise error of the old and updated views on their overlap."""
    n=record.shape[-1]
    a=record[::2,2:].flatten(1)
    b=record[1::2,1:4].flatten(1)
    return torch.stack([a,b],1)


def scaled(z,f,t,tag):
    """Frames in units of the larger standard deviation, centered separately.

    No view has access to the other scale outside the pair supervision.
    """
    x=z*tag[:,None]
    guess=sides(losses.physical_pair(tag,f))
    truth=sides(losses.physical_pair(tag,t))
    return x,guess,truth

def value(x,y):
    return rms(y)-rms(x-y)


def attributable(base,pair,y):
    # Exact decomposition of each gain into an orientation and a curvature
    # cost under the same RMS norm as reported in the main experiments.
    # y is the shared physical answer. 'a' is the increment to a forecast.
    e=y-base
    a=pair-base
    factor=rms(e)+rms(e-a)
    align=2.*(a*e).mean(-1,keepdim=True)/factor
    cost=a.square().mean(-1,keepdim=True)/factor
    return align,cost

def excess(pair,y):
    """Return the cost relative to action a=0 for changing the first forecast."""
    a,b=pair.unbind(1)
    return rms(y-a)-rms(y-b)


class Shared(nn.Module):
    def __init__(self,plan,h=96):
        super().__init__()
        i,j=intersections(plan)
        operator.register(self,dict(i=i,j=j))
        self.model=nn.Sequential(nn.Linear(len(i),h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),
            nn.Linear(h,300))
        self.model[-1].weight.data.mul_(.18)
        self.model[-1].bias.data.zero_()

    def forward(self,a,b):
        # Subtract the offset on the subset inside *each* view. The result
        # is identical by construction, modulo float roundoff.
        x=a.index_select(1,self.i)
        y=b.index_select(1,self.j)
        z,s=norm(.5*((x-x.mean(1,keepdim=True))+(y-y.mean(1,keepdim=True))))
        return s*self.model(z)


def grounded_penalty(guess,truth,base,w=.05):
    """Only penalize disagreement unsupported by the training response.

    Compare the norm of the update to what it *saves* on the target.
    A base error e and a candidate increment a imply
    gain = 2 <a,e> / den - norm(a)^2 / den.
    The negative part keeps the per-target cost of a harmful update.
    Also track regret relative to the better view with a frozen reference.
    """
    x=guess.reshape(-1,2,3,100)
    y=truth.reshape(-1,2,3,100)
    b=base.detach().view(-1,1,3,100)
    den=.25+rms(y)
    before=rms(y-b)
    after=rms(y-x)
    other=after.flip(1).detach()
    # Gain over the intersection and regret relative to a peer.
    regret=((after-before).relu()+.5*(after-other).relu())/den
    move=rms(x[:,0]-x[:,1])
    return regret.mean()+w*(move/den[:,0]).mean()


def legal_revision(estimate,truth):
    """Disagreement is allowed when its direction explains a correction.

    The two RMSEs determine whether there is evidence for a change
    and its magnitude under the shared target. Tolerance is detached.
    """
    x=estimate.reshape(-1,2,3,100)
    y=truth.reshape(-1,2,3,100)
    err=rms(x-y)
    change=(err[:,0]-err[:,1]).abs().detach()
    diff=rms(x[:,0]-x[:,1])
    return ((diff-change).relu()/(.25+rms(y[:,0]))).mean()


class Relay(aperture.Aperture):
    def __init__(self,name,data,kind):
        super().__init__(name,data,kind)
        self.common=Shared(reader.geometry(name))

    def revision(self,z,field,target,tag):
        x,g,y=scaled(z,field,target,tag)
        h=self.common(x[::2],x[1::2])
        blind=operator.objective(h,y[:,0])
        grounded=grounded_penalty(g,y,h)
        return blind,grounded

def build(name,kind,data):
    return Relay(name,data,kind)
