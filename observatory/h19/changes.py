"""Learn propagation by rewarding information on an identical physical target.

Two adjacent views need not be nested. Condition on their intersection
first. A private observation in either view can then reduce the risk of a
change that has already happened, or of one that is yet to happen.
"""
import torch
from torch import nn
from ..h15 import operator,reader
from ..h15.source import rms
from ..h18 import losses,revision


def physical(f,tag):
    return revision.sides(f*tag[:,None,None]).reshape(-1,2,3,10,10)


def coefficients():
    # Orthogonal spatial scales. Keep the octave bands on the SAME target.
    j=torch.arange(10)
    a=torch.cos(torch.pi/10.*j[:,None]*(j[None]+.5))*(.2**.5)
    a[0]*=2**-.5
    order=(j.square()[:,None]+j.square()).flatten().argsort()
    return torch.kron(a,a)[order].T


def values(before,after,y):
    # Measured reduction in vector RMS. Stable at zero movement.
    a=after-before
    r=y-before
    unit=rms(r)+rms(r-a)
    return (a*(2.*r-a)).mean(-1,keepdim=True)/unit


def components(x):
    # Three disjoint bands plus a deeply hidden region. Score global
    # motion on every step in the overlap, so a stationary prediction
    # cannot win solely by enforcing mutual agreement.
    return [x[...,:6],x[...,6:28],x[...,28:]]


class Intersection(nn.Module):
    def __init__(self,name,h=128):
        super().__init__()
        from ..h18.revision import intersections
        i,j=intersections(reader.geometry(name))
        operator.register(self,dict(i=i,j=j,proj=coefficients()))
        self.net=nn.Sequential(nn.Linear(len(i),h),nn.SiLU(),nn.Linear(h,h),
                               nn.SiLU(),nn.Linear(h,300))

    def forward(self,x):
        # Center each view on the shared positions only.
        a,b=x[::2].index_select(1,self.i),x[1::2].index_select(1,self.j)
        c=.5*((a-a.mean(1,keepdim=True))+(b-b.mean(1,keepdim=True)))
        s=rms(c)
        return (s*self.net(c/s)).view(-1,1,3,100)


class Revisions(nn.Module):
    """Fit the attainable utility of adding each private subhistory.

    The teacher and observed score stay outside the deployment path.
    The value head reads only the orientation-aggregated hidden state.
    No observed pair or reference signal is used at inference.
    """
    def __init__(self,name,h=192):
        super().__init__()
        self.prior=Intersection(name)
        self.head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,64),nn.SiLU(),nn.Linear(64,2*3*4))
        self.head[-1].weight.data.mul_(.05)
        self.head[-1].bias.data.zero_()

    def forward(self,x,guess,y,tag,state,kind):
        pred=physical(guess,tag).flatten(3)
        truth=physical(y,tag).flatten(3)
        base=self.prior(x*tag[:,None])
        # In a training pair, entries in the second view belong to
        # earlier forecast times. The view alone must predict the
        # benefit for BOTH potential roles before the role is selected.
        h=state.mean(1)
        v=self.head(h).view(len(x)//2,2,2,3,4)
        v=torch.stack((v[:,0,0],v[:,1,1]),1)
        norm=.25+rms(truth)
        prior=(rms(base-truth)/norm).mean()
        delta=pred-base.detach()
        err=truth-base.detach()
        def parts(q):
            return components(q@self.prior.proj)+[q.view(*q.shape[:-1],10,10)[...,3:7,3:7].flatten(-2)]
        stage=[]
        for a,e in zip(parts(delta),parts(err)):
            stage.append(values(0.,a,e))
        observed=torch.cat(stage,-1)/norm
        # Regress utility on the visible history, with a bounded target.
        # No contribution of this fit can backpropagate through the labels.
        evidence=(v-observed.detach().clamp(-1.,1.)).square().mean()
        if kind=="Forecast":return .13*prior+.27*evidence-.24*observed.mean()
        if kind=="Ungated":return .13*prior-.24*observed.mean()
        if kind=="Reversed":return .13*prior+.27*evidence-.24*(v.detach().flip(1)*observed).mean()
        if kind=="Correction":
            # Permit larger changes for views that are able to correct.
            # Stop the gradient through predicted utility in this term.
            gate=.32+.68*(7.*v.detach()).sigmoid()
            return .13*prior+.27*evidence-.30*(gate*observed).mean()
        raise ValueError(kind)


def train(model,z,y,count,links,variant):
    if variant not in ("Correction","Reversed","Forecast","Ungated"):
        return losses.learn(model,z,y,count,links,variant)
    state,gain=model.encode(z)
    p,_,f=model.decode(state,gain,count)
    h=state[0]if isinstance(state,tuple)else state
    target=y[-count:,16:516].reshape(count,5,100)
    pred=f.reshape(count,5,100)
    cost=operator.objective(p,y[:,:16])+.24*operator.objective(pred,target)
    cost=cost+.06*operator.objective(pred[:,2:]-pred[:,1:-1],target[:,2:]-target[:,1:-1])
    return cost+model.revisions(z[-links:],pred[-links:],target[-links:],y[-links:,-1],h[-links:],variant)
