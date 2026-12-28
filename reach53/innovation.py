"""Conditioned update and action selection from the same hidden uncertainty.

The common 23 histories give a predictive mean for each candidate trace
and for the response. The action-specific conditional update regresses
only residuals against innovations. The expected reduction of squared
error follows from the same pair of second moments. There is no
independent selector label or access to any unpurchased value at inference.
"""
import torch
from torch import nn
from .geometry import ACTIVE, PAIRS
from .decision import common_features
from .operator import dense, Update
from .frames import dct


def conditional_table(device="cpu"):
    a=torch.tensor([[[layout.gap/16., layout.step/2.]+[v/18. for pt in layout.sites()
                                                    for v in pt]]for layout in ACTIVE],
                   dtype=torch.float32,device=device)
    return a.squeeze(1)


def six_indices():
    return torch.tensor([[3*p+i for p in a for i in range(3)]for a in PAIRS],dtype=torch.long)


def factor(X):
    """Tiny SPD solve using differentiable scalar LDL steps, with no host sync."""
    # The 6x6 positive definite matrix has one row per purchased observation.
    # PyTorch solve_ex has capture limitations in the 2.1 cluster image.
    m=X
    vectors=[]
    d=[]
    for i in range(6):
        v=m[...,i:i+1]
        p=v[...,i:i+1,:].clamp_min(1.e-6)
        vectors.append(v/p)
        d.append(p)
        m=m-v@vectors[-1].transpose(-1,-2)
    return torch.cat(vectors,-1),torch.cat(d,-2)


def solve(A,b):
    L,d=factor(A)
    eye=torch.diag_embed(torch.ones_like(d.squeeze(-1)))
    # Six-dimensional unit-lower L=I+N. Use the finite Neumann
    # polynomial (I-N)(I+N^2)(I+N^4) with N^6=0.
    v=(L-eye).tril(-1)
    sq=v@v
    inv=(eye-v)@(eye+sq)@(eye+sq@sq)
    return inv.transpose(-1,-2)@((inv@b)/d),d


def sensor_z(u,scale):
    # First coordinate is the last level. The next two are increments.
    delta=torch.diff(u,dim=1)/scale[:,None]
    return torch.cat((u[:,2:3],delta),1).transpose(1,2).flatten(1)


def labels(obs,dy,packet):
    _,_,rate,unit=common_features(packet)
    raw=packet[:,:69]
    u=(obs[:,:,23:]-raw.mean(1,True)[:,None])/unit[:,None]
    z=sensor_z(u,rate)
    y=dy[:,0]/(unit*rate)
    return z,y


def robust(v):
    return (v.square().mean(-1)+.0001).sqrt()


class Innovation(nn.Module):
    """Learn joint first/second moments of hidden traces and missing response."""
    def __init__(self,kind="Innovation",d=256,rank=20):
        super().__init__()
        assert kind in ("Innovation","Factor","UpdateOnly","Diagonal","NoMoments","JointFree")
        self.kind=kind
        self.rank=rank
        self.register_buffer("pick",six_indices(),persistent=False)
        self.register_buffer("geo",conditional_table(),persistent=False)
        self.register_buffer("unit",torch.from_numpy(dct()),persistent=False)
        self.register_buffer("six",torch.eye(6),persistent=False)
        self.incoming=nn.Linear(115+90,d,bias=False)
        self.state=dense(d+70,d,d)
        self.one,self.two,self.three=Update(d),Update(d),Update(d)
        self.location=nn.Linear(d,46,bias=False)
        self.basis=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,320),nn.SiLU(),nn.Linear(320,46*(rank+1)))
        if kind=="JointFree":
            self.value=dense(d,128,45)

    def moments(self,packet):
        assert packet.ndim==2 and packet.size(1)==71
        x,dx,rate,scale=common_features(packet)
        code=packet[:,69].long()
        q=self.geo.index_select(0,code)
        meta=torch.cat([q,packet[:,70:71].log()/4.,rate.log()*.25],1)
        sig=torch.cat((x,dx),1)
        # Preserve the three complete front lines and the fourth line.
        side=sig[:,:,:22].reshape(len(sig),5,22)
        lateral=torch.cat([torch.diff(side[:,:,i:i+4],dim=2)for i in (0,6,12,18)],2)
        curvature=torch.diff(lateral[:,:,:9].view(len(sig),5,3,3),dim=3).flatten(2)
        a=self.incoming(torch.cat([sig.flatten(1),lateral.flatten(1),curvature.flatten(1)],1))
        h=self.state(torch.cat([a.square().log1p(),meta],1))
        a,h=a[:,None],h[:,None]
        for layer in (self.one,self.two,self.three):
            a,h=layer(a,h,"SingleHead")
        a,h=a[:,0],h[:,0]
        mu=self.location(a)
        raw=self.basis(h).reshape(len(x),46,self.rank+1)
        basis=raw[:,:,1:]/self.rank**.5
        if self.kind=="Diagonal":basis=0.*basis
        var=.004+torch.nn.functional.softplus(raw[:,:,0])
        return mu,basis,var,scale*rate,h

    def gains(self,basis,var):
        B=basis[:,:30].index_select(1,self.pick.flatten()).reshape(len(basis),45,6,-1)
        D=var[:,:30].index_select(1,self.pick.flatten()).reshape(len(basis),45,6)
        C=B@basis[:,None,30:].transpose(-1,-2)
        A=B@B.transpose(-1,-2)+D[...,None]*self.six
        weight,diag=solve(A,C)
        reduction=(weight*C).sum(2).clamp_min(0.)
        return weight,reduction,A,diag

    def choose(self,packet):
        mu,b,v,scale,h=self.moments(packet)
        update,drop,A,_=self.gains(b,v)
        before=b[:,30:].square().sum(-1)+v[:,30:]
        def size(a):
            return .2*a.sum(-1).clamp_min(.00001).sqrt()+.8*a[...,1:].sum(-1).clamp_min(.00001).sqrt()
        values=size(before)[:,None]-size(before[:,None]-drop)
        if self.kind=="JointFree":values=self.value(h)
        variance=A.diagonal(dim1=-2,dim2=-1).sum(-1)
        return values,variance,before,drop

    def purchased(self,packet,actions,readings):
        """Only 2 x 3 supplementary readings can enter this routine."""
        assert readings.shape==(len(packet),3,2)
        mu,b,v,scale,h=self.moments(packet)
        weights,drop,_,_=self.gains(b,v)
        idx=self.pick.index_select(0,actions)
        _,_,rate,unit=common_features(packet)
        z=sensor_z((readings-packet[:,:69].mean(1)[:,None,None])/unit[:,None],rate)
        diff=z-mu[:,:30].gather(1,idx)
        selected=weights.gather(1,actions[:,None,None,None].expand(-1,1,6,16)).squeeze(1)
        correction=(diff[:,None]@selected).squeeze(1)
        return (mu[:,30:]+correction)@self.unit.T*scale

    def evaluate_all(self,packet,z):
        mu,b,v,scale,h=self.moments(packet)
        weights,drop,A,diag=self.gains(b,v)
        diff=(z-mu[:,:30]).index_select(1,self.pick.flatten()).view(len(z),45,6)
        delta=(diff[:,:,None]@weights).squeeze(2)
        pred=(mu[:,None,30:]+delta)@self.unit.T
        return pred,mu,b,v,A,diag,diff,h

    def loss(self,packet,z,y):
        pred,mu,b,v,A,diag,diff,h=self.evaluate_all(packet,z)
        # Weight the entire residual for rare, almost-unobserved amplitudes.
        # Common stations can all be quiet before a wave hits. Bound the
        # influence of *both* the target and the additional stations
        # during fitting, with no truncation at prediction time.
        weight=(12./torch.maximum(robust(y),robust(z))).clamp_max(1.)
        e=(pred-y[:,None])*weight[:,None,None]
        shape=e-e.mean(-1,True)
        main=(.25*robust(e)+.75*robust(shape)).mean()
        centered=(y@self.unit-mu[:,30:])*weight[:,None]
        base=robust(centered).mean()
        obs=robust((z-mu[:,:30])*(12./robust(z)).clamp_max(1.)[:,None]).mean()
        # Conditional moment equations. Bound tails symmetrically, without
        # interpreting variance as a label at application time.
        with torch.no_grad():
            err=torch.cat((z,y@self.unit),1)-mu.detach()
            err=err*(4./robust(err)).clamp_max(1.)[:,None]
            target=err[:,:,None]*err[:,None]
        cov=b@b.transpose(-1,-2)+torch.diag_embed(v)
        score=torch.nn.functional.smooth_l1_loss(cov,target,beta=.5)
        scale=torch.diagonal(cov,dim1=1,dim2=2).clamp_min(.001)
        marginal=(scale.log()+err.square()/scale).mean()
        if self.kind=="JointFree":
            truth=.25*robust(e).detach()+.75*robust(shape).detach()
            utility=1.-truth/(truth.mean(1,True)+.001)
            score=score+torch.nn.functional.mse_loss(self.value(h),utility*4.)
        if self.kind=="Factor":
            return base+.2*obs+.2*score+.02*marginal
        if self.kind=="UpdateOnly":
            return main+.12*base
        if self.kind=="NoMoments":
            return main+.12*base+.12*obs
        return main+.12*base+.12*obs+.08*score+.008*marginal
