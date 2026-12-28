"""Recoverable components from paired keep-versus-withhold outcomes.

Learn signed templates from all views. A second head estimates, at the same
exterior packet, directional derivatives of the source loss with respect
to retaining each component at three gains. It can discard an unhelpful
contrast independently of a reliable large-scale change. No response enters
the head at inference. Compare direct, pooled and unsupervised gain controls.
"""
import torch
from torch import nn
from .frames import Reader, bands
from .operator import dense

TRIALS=("Resolve","Keep","Pooled","FreeGain","NoCues","NoHistory","NoPosition","SimpleVote")


def partition(x,u):
    """Three mutually orthogonal projections of a 4x4 output."""
    a=x.mean(-1,True).expand_as(x)
    b=(x@u[:,1:3])@u[:,1:3].T
    return torch.stack([a,b,x-a-b],-2)


def path_slope(parts,y,levels):
    """Signed marginal squared risk gain with a stable common scale per band."""
    t=(y*parts).sum(-1,True)
    s=parts.square().sum(-1,True)
    d=y.square().sum(-1,True)
    return (t-levels*s)/(d+s+.00001)


class TraceStep(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.amplitude=nn.Linear(width,width*2,bias=False)
        self.delta=nn.Linear(width,width*2)

    def forward(self,x,state):
        a,b=self.amplitude(x).chunk(2,2)
        v,w=self.delta(state).tanh().chunk(2,2)
        return x+a*v+b*w


class Resolve(Reader):
    def __init__(self,kind="Resolve",width=192):
        super().__init__()
        assert kind in TRIALS
        self.kind=kind
        d=width
        self.front=nn.Linear(54,d,bias=False)
        self.exterior=nn.Linear(513,d,bias=False)
        self.cues=nn.Sequential(nn.Linear(d*2+79,d),nn.LayerNorm(d),nn.SiLU())
        self.refine=nn.Sequential(nn.Linear(d*2,d),nn.LayerNorm(d),nn.SiLU())
        self.one,self.two=TraceStep(d),TraceStep(d)
        self.project=nn.Linear(d,48,bias=False)
        self.local=nn.Linear(d,48,bias=False)
        self.weight=nn.Linear(d,48)
        self.score=dense(d+4+27,144,54)
        self.register_buffer("levels",torch.tensor([.25,.75,1.25]),persistent=False)

    def propose(self,packet,valid=None):
        p=self.public
        k=self.kind
        z,m,code,t,scale=p(packet,valid,k=="NoHistory")
        v,meta,edge,_=p.orient(z,m,code,t)
        if k=="NoPosition":meta=torch.cat([meta[:,:,:50]*0.,meta[:,:,50:]],2)
        x=self.exterior(torch.cat([v,edge],2))
        near=v.view(len(z),8,9,25)[:,:,:,:6].flatten(2)
        front=self.front(near)
        h=self.cues(torch.cat([x.square().log1p(),(x*front).asinh(),meta],-1))
        h2=self.refine(torch.cat([h,h.mean(1,True).expand_as(h)],-1))
        signal=self.one(x,h)
        w=self.two(signal,h+h2)
        q=self.project(w)+self.local(front*(1.+h2.tanh()))
        view=p.undo(q.reshape(len(z),8,3,16))
        score=p.undo(self.weight(h+h2).view_as(view))
        if k=="SimpleVote":score=score*0.
        pred=(view*score.softmax(1)).sum(1)
        parts=partition(pred,p.unit)
        with torch.no_grad():
            disagreement=bands(view-pred[:,None],p.unit).mean(1)
            strength=bands(pred,p.unit)
            pair=bands(view-view.roll(4,1),p.unit).mean(1)
            metadata=torch.cat([disagreement,strength,pair],-1).log1p().flatten(1)
            cues=torch.cat([(h+h2).mean(1),t,metadata],1)
            if k=="NoCues":
                cues=torch.cat([cues[:,:-27],cues[:,-27:]*0.],1)
        risk,deriv=self.score(cues).view(len(z),2,3,3,3).unbind(1)
        return pred,parts,scale,risk,deriv

    def retention(self,deriv):
        # If slopes are the derivatives of a quadratic, the mean slope
        # is its value at .75, and left minus right is the curvature.
        # A small ridge around gain 1 limits unstable extrapolation.
        mid=deriv.mean(-1)
        curv=(deriv[...,0]-deriv[...,2]).clamp_min(0.)
        gain=(.75+(mid+.25*.02)/(curv+.02)).clamp(0.,1.5)
        if self.kind=="Keep":gain=gain*0.+1.
        if self.kind=="FreeGain":gain=1.+.75*mid.tanh()
        if self.kind=="Pooled":gain=gain.mean(-1,True).expand_as(gain)
        return gain

    def estimate(self,packet,valid=None):
        pred,parts,s,r,d=self.propose(packet,valid)
        gain=self.retention(d)
        return (parts*gain[...,None]).sum(-2),s,r

    def fitted_components(self,packet,labels):
        """Representation and derivative supervision share a single forward."""
        pred,parts,s,r,d=self.propose(packet)
        weight=self.retention(d)
        masked=(parts*weight[...,None]).sum(-2)
        if self.kind=="FreeGain":return masked,s,r,masked,0.*d.mean()
        with torch.no_grad():
            y=partition(labels/s,self.public.unit)
            target=path_slope(parts,y,self.levels)
        # The derivative is a conditional mean. MSE is a proper loss here.
        extra=.38*(d-target).square().mean()
        return pred,s,r,masked.detach(),extra
