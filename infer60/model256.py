"""H256. Learn conditional reliability under a fixed observation plan.

One encoder, the same bounded proposals, input stream, parameter budget
and final decision tensor for every loss. All estimates are independent
of other examples, including the second request on the same trajectory.
"""
from pathlib import Path
import torch,time,math,numpy as np
from torch import nn
import torch.nn.functional as F
from . import features254 as f
from .design80 import ctr,rms
from .registry import ar,save
from . import report150 as rep

METHODS=("Cohere","Shrink","Rank","Quantile","Simplex","Taper","Robust","Modes")
EPS=1.e-9
D=15
H=112
OUT=2*D+4
BATCH=128
AMP=.02


class Net(nn.Module):
    def __init__(self,dx,dg,dr,width=H):
        super().__init__()
        self.dx,self.dg,self.dr=dx,dg,dr
        d=width
        # An explicit access path to every raw observation is common.
        self.wave=nn.Sequential(nn.Linear(dr,64),nn.SiLU(),nn.Linear(64,d))
        self.film=nn.Sequential(nn.Linear(dg,d),nn.SiLU(),nn.Linear(d,2*d))
        self.local=nn.Sequential(nn.Linear(dx,d),nn.SiLU(),nn.Linear(d,d))
        self.code=nn.Parameter(.2*torch.randn(f.M,d))
        self.fuse=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.output=nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,OUT))

    def forward(self,x,g,r,m):
        z=self.local(x)+self.code[None]
        gain,bias=self.film(g).chunk(2,-1)
        z=z*(1.+.5*gain.tanh()[:,None])+(bias+.17*self.wave(r))[:,None]
        y=self.fuse(z)+z
        avg=(y*m[...,None]).sum(1,True)/m.sum(1,True)[...,None]
        ext=y.masked_fill(~m[...,None],-1.e4).amax(1,True)
        return self.output(torch.cat([y,avg.expand_as(y),ext.expand_as(y)],-1))


def ticks():
    torch.cuda.synchronize()
    return time.perf_counter()


def read_label(home,i,j):
    k=f"Dev{i}_{j}"
    return f.a.source(home,k,i,True)[-1].flatten(0,1)@f.r.dct("cuda").T


def frames(home,rng,groups=range(8),doc=None):
    parts=[]
    for i in groups:
        for j in rng:
            v=f.read(home,f"Dev{i}_{j}",i,doc)
            v["y"]=read_label(home,i,j)
            v["group"]=torch.full((len(v["y"]),),i,dtype=torch.long,device="cuda")
            parts.append(v)
    return {k:torch.cat([v[k]for v in parts],0)for k in parts[0]}


def normalize(data):
    # Fitted on train only. A spurious constant channel cannot be used as
    # a large out-of-domain feature. Keep candidate statistics shared.
    out={}
    for k in ("x","g","r"):
        x=data[k].flatten(0,-2)
        s,m=torch.std_mean(x,dim=0)
        out[k]=(m,torch.where(s<1.e-4,torch.ones_like(s),s))
    return out


def convert(data,norm,labels=False):
    source=[]
    for k in ("x","g","r"):
        mu,s=norm[k]
        source.append(((data[k]-mu)/s).clamp(-5.,5.))
    z=data["z"].float()
    m=data["m"]
    level=data["scale"]
    freq=data["coef"].float().clamp(.0005,2.)
    source.extend([m,z,freq])
    if labels:
        y=(data["y"]/level[:,None]).clamp(-12.,12.).float()
        # A smoothed scale is shared across the entire target patch.
        # Keep nearly stationary trajectories in the objective.
        band=y.norm(dim=1).clamp_min(.025)
        source.extend([y,band])
    assert all(x.isfinite().all()for x in source)
    return tuple(source)


def dimensions(data):return tuple(data[k].size(-1)for k in ("x","g","r"))


def builder(fields):
    return Net(*[fields[k][-1]for k in ("x","g","r")])


def terms(out):
    return out.split((D,D,1,1,1,1),-1)


def weights(g,m):
    return g.masked_fill(~m[...,None],-1.e4).softmax(1)


def answer(key,out,z,m,freq,mode="base"):
    a,b,c,d,e,v=terms(out)
    mu=freq[:,None]
    residual=b.clamp(-8.,4.)
    dev=(mu*residual.exp()+.0001).clamp(.0001,4.)
    # Every head can output a spatially varying scale.
    if key=="Vector":
        p=weights(c,m)
        val=(z+2.*mu*a.tanh())
        pred=(p*val).sum(1)
    elif key in ("Simplex","Rank","Quantile"):
        score=c if key!="Quantile" else -1.6*d
        p=weights(score,m)
        pred=(p*z).sum(1)
    elif key=="Modes":
        p=weights(a+c,m)
        pred=(p*z).sum(1)
    elif key in ("Cohere","Shrink","Taper","Robust"):
        # Conservative group pooling. Individual cosine coefficients
        # share an error metric and are adjusted only on resolved bands.
        a0=torch.sigmoid(a+1.).mean(-1,True)*1.22
        residual0=residual.mean(-1,True)
        if key=="Taper":
            # Retain directional differences only when the simulated local
            # variability of that mode is high relative to the first pair.
            power=freq.square()
            contrast=power/(power.sum(1,True)*.04+power+EPS)
            a0=a0+.30*contrast[:,None]*(torch.sigmoid(a+1.)*1.22-a0)
        if mode=="no_gain":a0=torch.ones_like(a0)
        value=z*a0
        logits=c+.25*e
        if key!="Shrink"and mode!="no_risk":logits=logits-1.35*residual0
        p=weights(logits,m)
        pred=(value*p).sum(1)
        if mode!="no_median":
            for _ in range(3):
                smooth=((value-pred[:,None]).square()+dev.square()).mean(-1,True).clamp_min(1.e-8)
                p=weights(logits-.45*smooth.detach().log(),m)
                pred=(p*value).sum(1)
    elif key=="Evidence":
        # Shared tilt and a heteroscedastic location score. The learnt
        # innovation is a shrinkage of each directed candidate toward
        # the null estimate. Each spatial component has a separate gain.
        shift=(1.22*torch.sigmoid(a+1.)) if mode!="no_gain"else torch.ones_like(a)
        value=z*shift
        risk=dev
        if mode=="collapsed":
            risk=risk.square().mean(-1,True).sqrt().expand_as(dev)
            shift=shift.mean(-1,True)
            value=z*shift
        base=c+.25*e
        logits=base-1.35*residual if mode!="no_risk"else base+residual*0.
        if mode=="collapsed":logits=logits.mean(-1,True)
        p=weights(logits,m)
        pred=(p*value).sum(1)
        # This is a smoothed geometric-median iteration using the
        # remaining conditional spread, not an exact Student-t integral.
        if mode!="no_median":
            for _ in range(3):
                smooth=((value-pred[:,None]).square()+risk.square()).mean(-1,True).clamp_min(1.e-8)
                p=weights(logits-.45*smooth.detach().log(),m)
                pred=(p*value).sum(1)
    else:raise ValueError(key)
    var=(p*((z-pred[:,None]).square()+dev.square())).sum(1)
    if key in ("Evidence","Cohere","Shrink","Taper","Robust"):var=(p*((value-pred[:,None]).square()+dev.square())).sum(1)
    radius=var.sum(1).clamp_min(EPS).sqrt()
    return pred,radius,p


def objective(key,out,z,m,freq,y,band):
    a,b,c,d,e,v=terms(out)
    mask=m.float()
    avg=lambda val:((val*mask).sum(1)/mask.sum(1)).mean()
    pred,radius,wt=answer(key,out,z,m,freq)
    diff=(pred-y).square().sum(1).add(1.e-9).sqrt()
    # Unscaled error matters to the ratio of sums. Also give small
    # signals nonzero influence, with a finite limit near zero.
    direct=(diff/(.35+.65*band)+.10*(diff+.02).log()).mean()
    baseline=(z-y[:,None]).square().sum(-1).add(1.e-8).sqrt()
    logerr=(baseline+.01).log()
    ranks=weights(-2.3*logerr[:,:,None],m).squeeze(-1)
    score=c.squeeze(-1).masked_fill(~m,-1.e4)
    kl=-(ranks*score.log_softmax(1)).sum(1).mean()
    delta=logerr-d.squeeze(-1)
    qloss=avg(torch.maximum(.8*delta,-.2*delta))
    aux=avg(F.smooth_l1_loss(e.squeeze(-1),logerr,reduction="none"))
    # Shared supervision for the mode-specific dispersion. Limit
    # sensitivity to isolated extreme innovations.
    anchor=z if key not in ("Evidence","Cohere","Shrink","Taper","Robust")else z*(1.22*torch.sigmoid(a+1.)).mean(-1,True).detach()
    goal=((anchor-y[:,None]).abs()+.005*freq[:,None]+.0001).log()-freq[:,None].log()
    proper=avg(F.smooth_l1_loss(b,goal.clamp(-8.,5.),reduction="none").mean(-1))
    calibration=(radius.clamp_min(.005).log()-diff.detach().clamp_min(.005).log()).abs().mean()
    if key in ("Robust","Shrink","Taper"):
        # Train to estimate both the vector error and the conditional
        # ordering. Bounded per-record gradients near flat targets.
        gain=logerr-logerr[:,-1:]
        teach=avg(F.smooth_l1_loss(d,gain[:,:,None],reduction="none").squeeze(2))
        main=.47*direct+.36*kl+.24*qloss+.1*teach
    elif key=="Rank":main=kl+.2*direct
    elif key=="Quantile":main=qloss+.2*direct
    else:main=direct+.025*kl+.025*qloss
    return main+.04*proper+.015*aux+.01*calibration+.0005*out.square().mean()


def train(key,src,dims,seed,steps,limit=None,batch=BATCH):
    torch.manual_seed(seed)
    net=Net(*dims).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.015,fused=True)
    stream=torch.Generator(device="cuda").manual_seed(712459+seed)
    sample=torch.randint(len(src[0]),(steps,batch),generator=stream,device="cuda")
    start=ticks()
    ratio=0.
    for j in range(steps):
        if j%16==0:
            elapsed=ticks()-start if limit is not None else None
            if limit is not None and elapsed>=limit and j>0:break
            ratio=j/steps if limit is None else elapsed/limit
            opt.param_groups[0]["lr"]=.00016+.00134*math.cos(math.pi*.5*ratio)**2
        idx=sample[j]
        x,g,r,m,z,coef,y,band=[v[idx]for v in src]
        opt.zero_grad(set_to_none=True)
        out=net(x,g,r,m)
        loss=objective(key,out,z,m,coef,y,band)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        done=j+1
    seconds=ticks()-start
    assert torch.isfinite(loss)and all(v.isfinite().all()for v in net.parameters()),key
    return net.eval(),dict(seconds=seconds,steps=done,loss=float(loss),parameters=sum(t.numel()for t in net.parameters()))


@torch.no_grad()
def infer(net,src,key,mode="base",n=128):
    results=[]
    for j in range(0,len(src[0]),n):
        x,g,r,m,z,coef=[t[j:j+n]for t in src[:6]]
        out=net(x,g,r,m)
        a,b,p=answer(key,out,z,m,coef,mode)
        results.append((a,b,p))
    return tuple(torch.cat(v)for v in zip(*results))
