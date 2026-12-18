"""A shared scalar correction acting on six nested response estimates.

No routing by dataset, branch, target channel or grid size. All methods see
exactly the same nondimensional response, coordinates and discordance.
"""
import math
import time

import torch
from torch import nn

ARMS=("Shared","Anchor","Second","Third","Fourth","Fifth","Sixth","Ridge","Kernel","Direct","Residual","Tether","NoGate","Scalar")
NEURAL=("Direct","Residual","Tether","NoGate","Scalar","Shared")


def packet(data, device):
    f,q,w=[torch.as_tensor(data[k],device=device,dtype=torch.float32) for k in ("f","q","w")]
    n,m,c,d=f.shape
    assert d==6 and w.shape==(n,m)
    q=q[:,:,None,:].expand(-1,-1,c,-1).reshape(-1,2)
    f=f.reshape(-1,d)
    # Homogeneous up to the numerical floor. No test-batch normalization.
    amplitude=f.square().mean(1,True).sqrt().clamp_min(1.e-8)
    delta=f[:,1:]-f[:,:1]
    spread=delta.square().mean(1,True).sqrt()
    unit=spread+.02*amplitude
    sign=torch.where(f[:,:1]<0,-1.,1.)
    a=amplitude*sign
    z=torch.cat([f/a,delta/(unit*sign),spread/amplitude,
                 q*2-1,torch.minimum(q,1-q)*2],1)
    # Object context from the response cloud, separately per channel.
    # Ratios and signed inner products are invariant to output units.
    norm=lambda x:(w[:,:,None,None]*x.square()).sum(1,True).sqrt().clamp_min(1.e-10)
    cube=f.reshape(n,m,c,d)
    reference=cube[...,:1]
    s=norm(reference)
    diff=cube-reference
    gap=norm(diff)
    ratios=gap/(gap+s)
    aligned=(diff*reference*w[:,:,None,None]).sum(1,True)/(s*gap)
    context=torch.cat([ratios,aligned],-1).expand(-1,m,-1,-1).reshape(-1,12)
    r=(q-.5).abs().sort(1).values
    z=torch.cat([z,context,r,r.square()],1)
    if "context" in data:
        inv=torch.as_tensor(data["context"],device=device).reshape(-1,8)
        inv=torch.cat([inv[:,:4]*sign,inv[:,4:]],1)
        z=torch.cat([z,torch.asinh(inv/unit)],1)
    else:
        z=torch.cat([z,torch.zeros_like(z[:,:8])],1)
    p=dict(z=z,d=delta/a,base=f[:,:1]/a,a=a,
           w=w[:,:,None].expand(-1,-1,c).reshape(-1)/(n*c))
    if "y" in data:
        p["y"]=torch.as_tensor(data["y"],device=device).float().reshape(-1,1)/a
    return p


def mixture(parts):
    if not parts or any("y" not in b for b in parts):
        raise ValueError("training requires labeled sources")
    return {k:torch.cat([b[k] for b in parts])/(len(parts) if k=="w" else 1) for k in parts[0]}


def network(device):
    return nn.Sequential(nn.Linear(40,128),nn.SiLU(),nn.Linear(128,128),
                         nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,5)).to(device)


def fit_gate(b):
    z=b["z"].double()
    h=(z.T*b["w"].double())@z+.001*torch.eye(z.shape[1],device=z.device)
    inv=torch.linalg.inv(h).float()
    scale=((b["z"]@inv)*b["z"]).sum(-1,True)
    return inv,torch.quantile(scale[b["w"]>0],.95).clamp_min(.01)


def gate(b,state):
    inv,limit=state
    z=b["z"]
    r=((z@inv)*z).sum(-1,True)
    return (limit/r.clamp_min(.01)).clamp_max(1)


def readout(arm,out,d,base,g):
    if arm=="Direct":
        return out.mean(1,True)
    if arm=="Residual":
        return base+out.mean(1,True)
    if arm=="Tether":
        return base+g*.5*out.mean(1,True).tanh()
    if arm=="Scalar":
        return base+g*d.square().mean(1,True).sqrt()*out.mean(1,True).tanh()
    corr=(d*(.5*out.tanh())).sum(1,True)
    return base+(corr if arm=="NoGate" else g*corr)


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize()


def fit(b,arm,seed,steps=1536,batch=8192,cap=45.):
    if arm not in ARMS:
        raise ValueError(arm)
    z=b["z"]
    device=z.device
    sync(device)
    t=time.perf_counter()
    torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed+317)
    result=dict(arm=arm)
    count=params=0
    if arm in ("Ridge","Kernel"):
        # Same weighted residual regression. Robust reweighting and a
        # mixture of local bandwidths for the kernel control.
        if arm=="Kernel":
            ids=torch.multinomial(b["w"],384,replacement=True,generator=rng)
            result["centers"]=z[ids]
        x=design(result,z)
        y=b["y"]-b["base"]
        params=x.shape[1]
        wt=b["w"][:,None]
        eye=torch.eye(params,device=device,dtype=torch.float64)
        for _ in range(5):
            xt=(wt*x).T
            beta=torch.linalg.solve((xt@x).double()+1.e-5*eye,(xt@y).double()).float()
            wt=b["w"][:,None]/torch.hypot(torch.ones_like(y),(x@beta-y)/.05)
        result["beta"]=beta
    elif arm in NEURAL:
        model=network(device)
        params=sum(x.numel() for x in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,
                              fused=True if device.type=="cuda" else None)
        result["gate"]=fit_gate(b)
        g=gate(b,result["gate"])
        cdf=b["w"].double().cumsum(0)
        cdf/=cdf[-1].clone()
        for i in range(steps):
            if i%64==0:
                sync(device)
                if time.perf_counter()-t>cap*.90:
                    break
                opt.param_groups[0]["lr"]=.00005+.000975*(1+math.cos(math.pi*i/steps))
                ix=torch.searchsorted(cdf,torch.rand((64,batch),generator=rng,
                                      device=device,dtype=torch.float64))
            j=ix[i%64]
            out=model(z[j])
            pred=readout(arm,out,b["d"][j],b["base"][j],g[j])
            loss=((pred-b["y"][j]).square()+.05**2).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            count+=1
        result["weights"]=model.state_dict()
    sync(device)
    cost=dict(seconds=time.perf_counter()-t,steps=count,params=params,budget=cap)
    return result,cost


def design(fit,z):
    parts=[torch.ones_like(z[:,:1]),z]
    if "centers" in fit:
        centers=fit["centers"]
        parts.append(torch.cat([torch.exp(-torch.cdist(x,centers).square()/
            z.new_tensor([.25,1.,4.,16.]).repeat(len(centers)//4)) for x in z.split(32768)]))
    return torch.cat(parts,dim=1)


@torch.no_grad()
def predict(result,b):
    arm=result["arm"]
    base=b["base"]
    if arm=="Anchor":
        y=base
    elif arm in ("Second","Third","Fourth","Fifth","Sixth"):
        i=("Second","Third","Fourth","Fifth","Sixth").index(arm)
        y=base+b["d"][:,i:i+1]
    elif arm in ("Ridge","Kernel"):
        y=base+design(result,b["z"])@result["beta"]
    else:
        model=network(base.device)
        model.load_state_dict(result["weights"])
        out=model(b["z"])
        y=readout(arm,out,b["d"],base,gate(b,result["gate"]))
    return y*b["a"]
