"""Decision-time information is exactly 69 readings and public metadata.

Condition jointly on the common observations. Marginalize the unknown
constant with a flat prior. Average conditional moments across propagation
laws, *including dispersion of the different conditional means*. The
Schur reduction is exact for the optimal affine update of this mixture,
not a claim of exact nonlinear Bayes risk. A learned decision is scored
by actual paired post-purchase losses on source trajectories only.
"""
import math
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .geometry import CORE, ACTIVE, PAIRS
from .frames import dct
from .propagation import laws, COUNT


def compile_design(layout):
    coords = np.asarray(layout.sites(), dtype=float)+.5
    loc = np.asarray([(x,y,t) for t in layout.times() for x,y in coords[:23]]
                     + [(x,y,t) for x,y in coords[23:] for t in layout.times()]
                     + [(x+.5,y+.5,t) for t in (-1,0) for x,y in CORE])
    assert loc.shape==(131,3)
    kernel = laws(loc)
    # Work in [common, candidate readings, target DCT] coordinates.
    a = np.eye(131)[:99]
    core = dct().T @ (np.eye(131)[115:]-np.eye(131)[99:115])
    z = np.concatenate([a,core])
    k = z @ kernel @ z.T
    k[:,np.arange(99),np.arange(99)] += .007
    A = k[:,:69,:69]
    P = np.linalg.inv(A)
    c = P.sum(2,keepdims=True)
    t = c.sum(1,keepdims=True)
    Q = P - c@c.transpose(0,2,1)/t
    phase,det = np.linalg.slogdet(A)
    assert (phase>0).all()
    det += np.log(t[:,0,0]/69.)
    cross = k[:,:69,69:]
    d = np.r_[np.ones(30),np.zeros(16)][None,None]-c.transpose(0,2,1)@cross
    gain = P @ cross + c @ d / t
    var = k[:,69:,69:] - cross.transpose(0,2,1)@P@cross + d.transpose(0,2,1)@d/t
    var = .5*(var+var.transpose(0,2,1))
    np.testing.assert_allclose(gain.sum(1),np.tile(np.r_[np.ones(30),np.zeros(16)],(COUNT,1)),atol=1.e-8)
    assert np.linalg.eigvalsh(var).min()>-1.e-7
    return Q, det, gain, var


@lru_cache(maxsize=1)
def tables():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return tuple(np.stack(q).astype('f') for q in zip(*(compile_design(l)for l in ACTIVE)))


def common_features(packet):
    # packet has columns [69 values, layout, native dt]. dt is metadata.
    x = packet[:,:69].reshape(-1,3,23)
    x = x-x.mean((1,2),True)
    scale = x.square().mean((1,2),True).clamp_min(1.e-28).sqrt()
    x = x/scale
    dx = torch.diff(x,dim=1)
    rate = dx.square().mean((1,2),True).clamp_min(4.e-6).sqrt()
    return x, dx/rate, rate.flatten(1), scale.flatten(1)


class Design(nn.Module):
    def __init__(self):
        super().__init__()
        for key,v in zip(("precision","det","transfer","residual"),tables()):
            self.register_buffer(key,torch.from_numpy(v),persistent=False)
        pick = np.array([[3*p+i for p in a for i in range(3)]for a in PAIRS])
        self.register_buffer("pick",torch.as_tensor(pick,dtype=torch.long),persistent=False)
        self.register_buffer("six",torch.eye(6),persistent=False)
        self.register_buffer("step",torch.tensor([l.step for l in ACTIVE],dtype=torch.float32),
                             persistent=False)
        self.register_buffer("xy",torch.as_tensor(np.stack([l.sites()for l in ACTIVE]),dtype=torch.float32)+.5,
                             persistent=False)

    def moments(self,packet):
        x,dx,rate,scale = common_features(packet)
        code = packet[:,69].long()
        obs = x.flatten(1)
        P = self.precision.index_select(0,code)
        s = ((P@obs[:,None,:,None]).squeeze(-1)*obs[:,None]).sum(-1).clamp_min(1.e-5)/68.
        loge = -.5*(self.det.index_select(0,code)/68.+s.log())
        prob = (loge*16.).softmax(-1)
        estimate = (obs[:,None,None]@self.transfer.index_select(0,code)).squeeze(2)
        expected = (prob[:,None]@estimate).squeeze(1)
        err = estimate-expected[:,None]
        between = (err.transpose(1,2)*prob[:,None])@err
        conditional = self.residual.index_select(0,code)
        within = ((s*prob)[:,None]@conditional.flatten(2)).reshape(-1,46,46)
        return x,dx,rate,scale,code,prob,expected,within,between

    def reductions(self,cov):
        # Each request has all six observations, including their dependence.
        b = len(cov)
        rows = cov.index_select(1,self.pick.flatten()).view(b,len(PAIRS),6,46)
        block = rows.gather(-1,self.pick[None,:,None].expand(b,-1,6,-1))
        jitter = block.diagonal(dim1=-2,dim2=-1).mean(-1,True).clamp_min(1.e-8)
        cross = rows[...,30:]
        solve,info = torch.linalg.solve_ex(block + 1.e-5*jitter[...,None]*self.six,cross)
        if (info!=0).any():
            raise ValueError("singular purchase")
        reduction = (solve*cross).sum(-2)
        return reduction,block

    @torch.no_grad()
    def forward(self,packet):
        assert packet.ndim==2 and packet.size(1)==71
        x,dx,rate,scale,code,p,mean,w,v=self.moments(packet)
        reduction,block=self.reductions(w+v)
        var=(w+v).diagonal(dim1=1,dim2=2)
        v0=v.diagonal(dim1=1,dim2=2)
        def combine(a):
            return torch.stack((a[...,0],a[...,1:3].sum(-1),a[...,3:].sum(-1)),-1)
        amt=combine(reduction)
        total=combine(var[:,30:])
        resolved=amt/(total[:,None]+1.e-6)
        diag=block.diagonal(dim1=-2,dim2=-1)
        std=diag.clamp_min(1.e-7).sqrt()
        corr=block/std[...,None]/std[...,None,:]
        other=var[:,:30].index_select(1,self.pick.flatten()).view_as(diag)
        ambiguity=v0[:,:30].index_select(1,self.pick.flatten()).view_as(diag)
        obs_size=mean[:,:30].index_select(1,self.pick.flatten()).view_as(diag)
        step=self.step.index_select(0,code)[:,None]
        # Compare risk reductions on full and centered RMS scales.
        def size(a):
            return .2*a.sum(-1).clamp_min(0.).sqrt()+.8*a[...,1:].sum(-1).clamp_min(0.).sqrt()
        base=size(total)
        value=(base[:,None]-size(total[:,None]-amt))/(base[:,None]+1.e-6)
        variance=diag.mean(-1)
        t=packet[:,70:71].log()/4.
        xy=self.xy.index_select(0,code)/18.
        global_features=torch.cat([x.flatten(1),dx.flatten(1),rate.log(),step,t,p,total.log1p(),
                                    combine(v0[:,30:]).log1p(),xy.flatten(1)],1)
        features=torch.cat([amt.log1p(),resolved,diag.log1p(),ambiguity/(other+1.e-6),
                            obs_size.clamp(-12.,12.),corr.flatten(2),value[...,None]],2)
        return global_features,features,value,variance
