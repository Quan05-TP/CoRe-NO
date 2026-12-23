"""Learn exact chord scores of posterior geometric risk.

An action point in amplitude space is tested against the *same* response
under every orientation and scale constraint. Derivatives are bounded,
so very large rare targets need not dominate a local decision. Conditional
expectation preserves convexity and the derivative ordering in each ray.
"""
import torch
from torch import nn
from ..h15 import laws
from ..h15.source import norm,rms
from ..h17 import credit as base

designs=base.designs
allocation=base.allocation
truth=base.truth
features=base.features
unit=base.unit
KNOTS=(-.5,0.,.25,.5,.75,1.,1.25,1.5,2.)

def normalized(a,y):
    # a,b in DCT coordinates. A sample with no prediction supplies no
    # evidence to take an action. Positive gain means improving over zero.
    q=allocation(a.device)[1]
    pa=a[:,None]*q
    scale=rms(pa).squeeze(-1).clamp_min(1.e-7)
    s=rms(a).clamp_min(1.e-7)
    shift=torch.tensor(KNOTS,device=a.device,dtype=a.dtype)
    # A concave utility has nonincreasing forward secants. At zero
    # amplitude all gains and derivative labels are zero.
    rel=rms(shift[None,:,None]*a[:,None]-y[:,None]).squeeze(-1)
    slope=(rel[:,:-1]-rel[:,1:])/(shift.diff()[None]*s)
    # Evaluate the same secants for each band conditional on keeping
    # all other bands in the raw prediction.
    rest=a[:,None]-pa
    residual=y[:,None]-rest
    gap=rms(residual[:,:,None]-shift[None,None,:,None]*pa[:,:,None]).squeeze(-1)
    bands=(gap[:,:,:-1]-gap[:,:,1:])/(shift.diff()[None,None]*scale[:,:,None])
    return slope.clamp(-1.,1.),bands.clamp(-1.,1.)


def integrate(slope,steps=None):
    x=slope.new_tensor(KNOTS).diff() if steps is None else steps
    lead=slope[...,:1]*(-x[0])
    return torch.cat([lead,lead*0.,(slope[...,1:]*x[1:]).cumsum(-1)],-1)

def concave(z):
    # Any interior sequence -1 < d_m <= ... <= d_1 < 1 can be
    # expressed by positive differences from a common location.
    u=z[...,:1]
    w=nn.functional.softplus(z[...,1:]-1.8)
    return torch.cat([u,u-w.cumsum(-1)],-1).tanh()

class Claim(nn.Module):
    def __init__(self,h=48):
        super().__init__()
        self.feat=nn.Sequential(nn.Linear(34,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.local=nn.Linear(h,2)
        self.globalnet=nn.Sequential(nn.Linear(4*h,128),nn.SiLU(),nn.Linear(128,16+5*8))
        self.register_buffer("bands",allocation()[1],persistent=False)
        self.register_buffer("widths",torch.tensor(KNOTS).diff(),persistent=False)
        self.register_buffer("pick",torch.tensor([5,2,3,4,6,0]),persistent=False)
    def forward(self,f):
        q=self.feat(f)
        p,c=self.local(q).unbind(-1)
        val=(self.bands@q)/self.bands.sum(1)[None,:,None]
        h=self.globalnet(val.flatten(1))
        masks,knots=h[:,:16],h[:,16:]
        m=masks-masks[:,:1]
        path=concave(knots.view(-1,5,8))
        return p,c,m,path

    def complete(self,a,f):
        p,c,m,path=self(f)
        y=integrate(path,self.widths)
        factor=rms(a)/unit(a)
        scale=y[:,0]*factor
        # Both ends are fixed by the same anchored utility. Fit separate
        # interactions for the 14 partial choices.
        values=torch.cat([m[:,:15],scale.index_select(1,self.pick)],1)
        return p,c,values,path,y


def train(a,f,y,seed,steps=1550,batch=384):
    device=a.device
    rng=torch.Generator(device=device).manual_seed(seed+409)
    torch.manual_seed(seed)
    model=Claim().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.01,fused=a.is_cuda)
    target=y@laws.dct().to(device)
    d,shares,real=truth(a,target)
    good=(d>0).float()
    s,b=normalized(a,target)
    chords=torch.cat([s[:,None],b],1)
    active=(rms(a[:,None]*allocation(device)[1]).squeeze(-1)>.00001).float()
    mask=torch.cat([torch.ones_like(active[:,:1]),active],1)
    ids=torch.arange(batch,device=device)%len(a)
    grad=nn.functional.binary_cross_entropy_with_logits
    def step():
        p,c,s,path,_=model.complete(a[ids],f[ids])
        t=real[ids]
        # Two questions have different Bayes targets. A high hit rate
        # doesn't entitle a model to spend the full magnitude.
        loss=grad(p,good[ids])+4.*(s-t).square().mean()+20.*(c-shares[ids]).square().mean()
        loss=loss+2.*((path-chords[ids]).square()*mask[ids,:,None]).mean()
        loss=loss+3.*(s[:,15]-c.sum(1)).square().mean()
        loss.backward()
        return loss
    graph=None
    if a.is_cuda:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            step()
        graph=torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            loss=step()
    for ix in torch.randint(len(a),(steps,batch),generator=rng,device=device).unbind():
        ids.copy_(ix)
        if graph is None:
            opt.zero_grad(set_to_none=True)
            loss=step()
        else:graph.replay()
        opt.step()
    if not torch.isfinite(loss):raise ValueError("nonfinite counterfactual loss")
    return model.eval()


@torch.no_grad()
def assess(cal,a,f,s):
    p,c,q,path,actions=cal.complete(a,f)
    scale=s*unit(a)
    value=q*scale
    gate=designs(a.device)[value.argmax(1)]
    # Maximize a band at a time starting from the unmodified raw action.
    # No claim of simultaneous optimality in a non-separable loss.
    knots=a.new_tensor(KNOTS)
    band=knots[actions[:,1:,1:].argmax(-1)+1]@allocation(a.device)[1]
    return dict(prob=p.sigmoid(),credit=c*scale,soft=band,utility=value,decision=gate)
