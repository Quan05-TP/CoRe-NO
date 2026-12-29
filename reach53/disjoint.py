"""Can a disjoint simulation population tell where to stop continuation?

Hold the proposal frozen. No fitted hidden activation, identifier, system label
or test trajectory is an input to the support estimate.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .frames import dct
from .frontier import centered,slopes,solve,DELTA,BINS,CAP
from .aperture_reader import scale

ARMS=("SplitRoot","SignedRoot","DirectGain","TwoBand","LogRatio","Constant","NoScale")
# 75 measurement scalars, code and elapsed time -> invariant statistics only.
WIDTH=46


def rms(q):
    return q.square().mean(1,True).clamp_min(1.e-18).sqrt()


def moment(q):
    a=q.abs()
    return torch.cat((rms(q).log(),a.mean(1,True)/rms(q),a.amax(1,True)/rms(q),
            q.mean(1,True).abs()/rms(q),(a<.01*rms(q)).float().mean(1,True)),1)


def basis(device):
    return torch.as_tensor(dct()[:,1:3].copy(),device=device)


def projection(q,w):
    return (q@w)@w.T


def stats(p,net,b,unit):
    # Coherence at short and long lags, restricted to purchased sites.
    x,u=p[:,:75],p[:,:27].reshape(-1,3,9)
    x=centered(x)
    amp=rms(x)
    z=x/amp
    v,a=u[:,2]-u[:,1],u[:,1]-u[:,0]
    d=net.directions.index_select(0,p[:,75].long())
    h=torch.bmm(z[:,None],d).squeeze(1)
    slope,velocity,delta=h.split((150,75,150),1)
    lo=projection(b,basis(p.device))
    high=b-lo
    k=p[:,75:76].long()
    out=torch.cat([moment(t)for t in (z,velocity,slope,delta,v/amp,(v-a)/amp,b)]+[
          torch.cat((rms(lo).log(),rms(high).log(),(v*a).mean(1,True)/rms(v)/rms(a),
              (unit/amp).clamp_min(1.e-9).log(),(k//6).float()*.5,F.one_hot(k[:,0]%6,6).float()),1)],1)
    # 7 x 5 features + 11 more. No training-only statistics at deployment.
    assert out.shape==(len(p),WIDTH)
    return out.clamp(-9.,9.)


@torch.no_grad()
def pack(p,net,y=None):
    z,unit=net.estimate(p)
    b=centered(z)
    f=stats(p,net,b,unit)
    if y is None:return f,b,z.mean(1,True),unit
    q=centered(y)/unit.clamp_min(1.e-15)
    return torch.cat((f,b,q),1)


class Support(nn.Module):
    def __init__(self,name,dim=96):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.register_buffer("grid",torch.cat([torch.zeros(1),(torch.arange(BINS)+.5)*DELTA]))
        self.register_buffer("low",basis("cpu"))
        self.score=nn.Sequential(nn.Linear(WIDTH,dim),nn.LayerNorm(dim),nn.SiLU(),
                       nn.Linear(dim,dim),nn.SiLU(),nn.Linear(dim,BINS+1))

    def query(self,f):
        if self.name=="Constant":f=f*0.
        if self.name=="NoScale":f=torch.cat((f[:,:30],0.*f[:,30:37],f[:,37:]),1)
        r=self.score(f)
        d=F.softplus(r[:,1:]-2.5).cumsum(1)
        return torch.cat((r[:,:1],d+r[:,:1]),1)if self.name in ("SplitRoot","SignedRoot","NoScale")else r

    def amplitudes(self,r):
        if self.name in ("SplitRoot","NoScale","SignedRoot"):
            return solve(r.tanh(),"Resolvent").expand(-1,2)
        if self.name=="LogRatio":return r[:,:1].clamp(-10.,.6).exp().expand(-1,2)
        if self.name=="TwoBand":return CAP*r[:,:2].sigmoid()
        return (CAP*r[:,:1].sigmoid()).expand(-1,2)

    def adjust(self,r,b):
        c=self.amplitudes(r)
        u=projection(b,self.low)
        return c[:,:1]*u+c[:,1:]*(b-u)

    def forward(self,f,b):
        return self.adjust(self.query(f),b)


def loss(net,batch,weight=.36):
    f,b,y=batch.split((WIDTH,16,16),1)
    score=net.query(f)
    if net.name in ("SplitRoot","SignedRoot","NoScale"):
        d=slopes(y,b,net.grid)
        if net.name=="SignedRoot":
            # Direct squared loss on bounded signed derivatives.
            return (d-score.tanh()).square().mean()
        return F.binary_cross_entropy_with_logits(2.*score,.5+.5*d)
    if net.name=="LogRatio":
        # Amplitude matching ignores the possibility of a wrong direction.
        label=(rms(y).log()-rms(b).log()).clamp(-10.,.6)
        return F.smooth_l1_loss(score[:,:1],label)
    pred=net.adjust(score,b)
    # Subtract the zero objective for numerical stability at large norms.
    delta=rms(pred-y)-rms(y)
    return (delta/rms(b).clamp_min(.01)).mean()
