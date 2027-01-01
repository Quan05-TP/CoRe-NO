"""Full-history velocity inversion. Learn offset moveout families from exterior records."""
from pathlib import Path
import sys,time,math
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from . import profiles466 as db
from .registry import ar,table
from .report69 import archive
from .mesh303 import tick
LOCK="f5f8255f58ba9455e464f0fe139685b4c0f2b5b6c7c2f7c74e088ee62325a7a7"
NAMES=("propagate","envelope","flat","signed","resnet","gather","mlp","reference")
def trainset(home,dev):
    assert ar.stamp(home/db.ROOT/"sealed.json")==LOCK
    x,y=(torch.as_tensor(db.read(home,k),device="cuda")for k in list(db.CATALOG)[:2])
    keep=torch.arange(len(x),device="cuda")%6!=5 if dev else torch.ones(len(x),dtype=torch.bool,device="cuda")
    return x[keep],y[keep],x[~keep],y[~keep]
def analytic(x):
    # Retain all 271 samples. Half-spectrum projection with the correct odd-length convention.
    w=torch.fft.fft(x,dim=-2)
    m=torch.arange(x.shape[-2],device=x.device)
    w=w*((m==0).float()+2*((m>0)&(m<=x.shape[-2]//2)).float())[:,None]
    return torch.fft.ifft(w,dim=-2)
class Paths(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        self.steps=nn.Parameter(torch.zeros(20))
        self.curve=nn.Parameter(torch.logit(torch.linspace(.09,.81,12)))
        self.shift=nn.Parameter(torch.zeros(12))
        self.bend=nn.Parameter(torch.zeros(12))
        self.register_buffer("u",torch.linspace(0.,.975,120)[None,:,None])
        self.register_buffer("offset",torch.linspace(-1.,1.,20)[None,None,:])
        # Three overlapping aperture windows and a full array.
        a=torch.arange(20).float()
        modes=torch.exp(-.5*((a[None]-torch.tensor([2.,9.5,17.])[:,None])/4.5)**2)
        modes=torch.cat([torch.ones(1,20),modes])
        self.register_buffer("modes",modes/modes.sum(1,keepdim=True))
    def grid(self):
        xi=(F.softplus(self.steps)+.05).cumsum(0)
        xi=xi/xi[-1]
        tau=self.u
        q=(xi[None,None,:]*torch.sigmoid(self.curve)[:,None,None]).square()
        delay=.055+.05*self.shift[:,None,None].tanh()
        if self.key=="flat":
            # All offsets read at the same time with one intercept shift per head.
            q=q.mean(-1,keepdim=True).expand_as(q)
        t=tau.square()+q+1.e-6
        time=delay+torch.sqrt(t+.3*self.bend.tanh()[:,None,None]*q.square()/t)
        return torch.stack((self.offset.expand_as(time),2*time-1),-1).reshape(1,-1,20,2)
    def forward(self,x):
        z=analytic(x)
        a,b=z.real,z.imag
        if self.key=="envelope":
            a=torch.sqrt(a.square()+b.square()+1.e-9)
            b=torch.zeros_like(a)
        if self.key=="signed":b=torch.zeros_like(a)
        data=torch.stack((a,b),1)
        grid=self.grid().expand(x.shape[0],-1,-1,-1)
        r=F.grid_sample(data,grid,align_corners=True,mode="bilinear",padding_mode="zeros")
        modes=self.modes.t()
        pair=r@modes
        p=r.square().sum(1)
        diag=p@modes.square()
        cross=pair.square().sum(1)-diag
        power=p@modes
        signed=pair.transpose(1,2).flatten(-2)
        out=torch.cat((signed,cross,(cross/(.25+power)),power),-1)
        if self.key=="signed":out=torch.cat((signed,signed,signed[...,:4]),-1)
        return out.reshape(len(x),12,120,20).permute(0,3,2,1)
def block(cin,cout,k=3,stride=1):
    pad=k//2 if isinstance(k,int)else tuple(j//2 for j in k)
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,pad,bias=False),nn.BatchNorm2d(cout),nn.SiLU())
class Residual(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.layer=nn.Sequential(block(w,w),nn.Conv2d(w,w,3,padding=1,bias=False),nn.BatchNorm2d(w))
    def forward(self,x):return F.silu(x+self.layer(x))
class Image(nn.Module):
    def __init__(self,paths):
        super().__init__()
        self.front=nn.Sequential(block(20,32,(5,3),(2,1))) if paths else nn.Sequential(
            block(1,24,(7,3),(2,1)),block(24,32,(5,3),(2,2)))
        self.net=nn.Sequential(Residual(32),block(32,48,3,2),Residual(48),
             block(48,64,3,2),Residual(64),nn.AdaptiveAvgPool2d((10,3)),nn.Flatten(),
             nn.Linear(1920,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,9))
    def forward(self,x):return self.net(self.front(x))
class Gather(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for c,d in ((20,64),(64,96),(96,128)):
            layers.extend([nn.Conv1d(c,d,7,stride=2,padding=3,bias=False),nn.BatchNorm1d(d),nn.GELU(),
                           nn.Conv1d(d,d,3,padding=1,bias=False),nn.BatchNorm1d(d),nn.GELU()])
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(2048,128),
                          nn.GELU(),nn.Dropout(.15),nn.Linear(128,9))
    def forward(self,x):return self.net(x.transpose(1,2))
class Model(nn.Module):
    def __init__(self,x,y,key):
        super().__init__()
        self.key=key
        self.register_buffer("std",x.std())
        self.register_buffer("center",x.mean())
        self.register_buffer("mean",y.mean(0))
        self.register_buffer("scale",y.std(0))
        if key=="reference":
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(5420,25),nn.Sigmoid(),nn.Linear(25,9),nn.Sigmoid())
        elif key=="mlp":
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(5420,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.1),
                      nn.Linear(256,128),nn.GELU(),nn.Linear(128,9))
        elif key=="gather":self.net=Gather()
        elif key=="resnet":self.net=Image(False)
        else:
            assert key in NAMES[:4]
            self.net=nn.Sequential(Paths(key),Image(True))
    def forward(self,raw):
        x=(raw-self.center)/self.std
        v=self.net(x[:,None]if self.key=="resnet"else x)
        if self.key=="reference":return 4000.*v
        return self.mean+v*self.scale
def build(x,y,key,seed):
    torch.manual_seed(seed)
    return Model(x,y,key).to(x.device)
def configure():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
def train(model,x,y,seed,steps,wall,batch=48):
    assert (steps>0)^(wall>0)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.012,foreach=True)
    rng=torch.Generator(device=x.device).manual_seed(373+seed*17)
    t0=tick()
    j=0;elapsed=0.;prev=0;rate=0.
    while True:
        j+=1
        ids=torch.randint(len(x),(batch,),generator=rng,device=x.device)
        data=x[ids]
        sigma=torch.randint(3,(batch,1,1),generator=rng,device=x.device)
        data=data+sigma*model.std*torch.randn(data.shape,device=x.device,generator=rng)
        out=model(data)
        err=out-y[ids]
        loss=(err/450.).square().mean()+.2*(err/model.scale).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        frac=j/steps if steps else min(1.,(elapsed+rate*(j-prev-1))/wall)
        opt.param_groups[0]["lr"]=(.003 if model.key=="reference"else .0015)*min(1.,j/80.+.08)*(.06+.47*(1+math.cos(math.pi*frac)))
        opt.step()
        if j==1 or j%10==0 or j==steps or (wall and elapsed>=wall-.5):
            now=tick()-t0
            rate=(now-elapsed)/(j-prev) if j>1 else 0.
            elapsed=now;prev=j
            if j==1 or j%1200==0:
                assert torch.isfinite(norm) and torch.isfinite(loss)
                print("step",model.key,j,round(elapsed,3),round(float(loss),6),flush=True)
            if j==steps or (wall and elapsed>=wall):break
    assert torch.isfinite(loss) and torch.isfinite(norm)
    model.eval()
    return dict(elapsed=tick()-t0,steps=j,parameters=sum(p.numel()for p in model.parameters()),loss=float(loss))
@torch.no_grad()
def estimate(model,hold):
    assert not model.training
    # No coupling between test profiles, surveys or noise levels.
    return torch.cat([model(x) for x in hold.split(48)]).clamp(0.,4000.)
def proof():
    torch.manual_seed(4)
    x=torch.randn(8,271,20)
    y=torch.randn(8,9)*300+2100.
    assert (analytic(x).real-x).abs().max()<2.e-5
    for k in NAMES:
        m=build(x,y,k,41)
        loss=((m(x)-y)/400.).square().mean()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        if k=="propagate":
            u=m.net[0]
            assert u.steps.grad.norm()>.00001 and u.curve.grad.norm()>.00001
        m.eval()
        a=estimate(m,x)
        b=estimate(m,x[:1])
        assert (a[:1]-b).abs().max()<.015
        print(k,round(float(loss),4),sum(p.numel()for p in m.parameters()))
    print("gradient and case isolation checks passed")
if __name__=="__main__":proof()
