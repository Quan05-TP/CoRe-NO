"""Counterfactual utility for *joint* reconstruction decisions.

All 16 keep/discard patterns over four orthogonal scale bands are
evaluated on a held-out numerical fold. The targets telescope exactly
in the final RMSE unit, including the gain of doing nothing. The
calibration stage sees forecasts from a frozen reader. It never sees
the final evaluation set. No independence assumption across bands.
"""
import torch,math
from torch import nn
from ..h15 import laws,modalcheck
from ..h15.source import rms,norm
from ..h16 import decision

def allocation(device="cpu"):
    a=torch.arange(16,device=device)
    zones=(a//4+a%4).clamp_max(3)
    k=torch.eye(4,device=device)[zones].T
    masks=(a[:,None]>>torch.arange(4,device=device))%2
    return masks.float()@k,k

def designs(device="cpu"):
    m,_=allocation(device)
    # Graded simultaneous concessions and sign reversal test.
    t=torch.tensor([.25,.5,.75,1.25,-.5],device=device)
    return torch.cat([m,t[:,None].expand(-1,16)],0)

def unit(p):
    # Depends only on the prediction. Bounded utility via triangle inequality.
    return .002+rms(p)

def truth(a,y):
    den=unit(a)
    d=2*a*y-a.square()
    value=(y.square().sum(1,keepdim=True)-(a-y).square().sum(1,keepdim=True))
    mag=4.*(torch.linalg.vector_norm(y,dim=1,keepdim=True)+
            torch.linalg.vector_norm(a-y,dim=1,keepdim=True))
    shares=d/mag.clamp_min(1.e-20)
    masks=designs(a.device)
    choices=a[:,None,:]*masks
    delta=torch.linalg.vector_norm(y,dim=1,keepdim=True)/4.-torch.linalg.vector_norm(
            choices-y[:,None],dim=2)/4.
    return d,shares/den,delta/den

def features(model,x):
    a,f,s=decision.describe(model,x)
    z=norm(x)[0]
    # Use decoders' same orientation agreement and an identical set
    # of observable temporal and spatial contrasts on every method.
    y=z[:,:8]
    h=y-z[:,8:16]
    e=torch.cat((rms(h),rms(y),rms(h[:,:4]),rms(h[:,4:]),
                 rms(h[:,:2]-h[:,2:4]),rms(h[:,4:6]-h[:,6:8]),
                 rms(y[:,:2]-y[:,2:4]),rms(y[:,4:6]-y[:,6:8])),1)
    return a,torch.cat([f,e.log()[:,None].expand(-1,16,-1)*.22],2),s

class Claim(nn.Module):
    def __init__(self,h=48):
        super().__init__()
        self.feat=nn.Sequential(nn.Linear(34,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.local=nn.Linear(h,3)
        self.globalnet=nn.Sequential(nn.Linear(4*h,80),nn.SiLU(),nn.Linear(80,21))
        self.register_buffer("bands",allocation()[1],persistent=False)
    def forward(self,f):
        q=self.feat(f)
        p,v,b=self.local(q).unbind(-1)
        y=(self.bands@q)/self.bands.sum(1)[None,:,None]
        scores=self.globalnet(y.flatten(1))
        return p,v,b,scores-scores[:,:1]

def train(a,f,y,seed,steps=1550,batch=384):
    device=a.device
    rng=torch.Generator(device=device).manual_seed(seed+409)
    torch.manual_seed(seed)
    model=Claim().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.01,fused=a.is_cuda)
    target=y@laws.dct().to(device)
    d,shares,real=truth(a,target)
    good=(d>0).float()
    ids=torch.arange(batch,device=device)%len(a)
    grad=nn.functional.binary_cross_entropy_with_logits
    def step():
        p,c,b,s=model(f[ids])
        t=real[ids]
        # Two questions have different Bayes targets. A high hit rate
        # doesn't entitle a model to spend the full magnitude.
        loss=grad(p,good[ids])+4.*(s-t).square().mean()+20.*(c-shares[ids]).square().mean()
        x=a[ids];y=target[ids]
        v=1.+torch.tanh(b)
        continuous=(rms(v*x-y)-rms(y))/unit(x)
        loss=loss+.65*continuous.mean()+3.*(s[:,15]-c.sum(1)).square().mean()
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
    p,c,b,u=cal(f)
    scale=s*unit(a)
    value=u*scale
    mult=designs(a.device)[value.argmax(1)]
    return dict(prob=p.sigmoid(),credit=c*scale,soft=1.+b.tanh(),utility=value,
                decision=mult)
