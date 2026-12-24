"""A local response map trained on co-temporal changes in the source.

No time, class or sampling rate is provided by the challenge. The
small-clock contribution is O(measured rate) at every spatial depth.
"""
import numpy as np
import torch
from torch import nn
from . import tangent as J
O,I=J.O,J.I


def receivers(mode):
    q=I.sites()[I.arrays()[mode]]
    idx={tuple(p):i for i,p in enumerate(q)}
    pos=q[q[:,2]==0]
    def fetch(j):
        x,y,t=pos.T
        pairs=list(zip(19-x if j&1 else x,19-y if j&2 else y))
        return [[idx[i,k,t]for i,k in pairs] for t in (0,-1)]
    return np.stack([fetch(j) for j in range(4)]).astype(np.int64)


def physical(x,index):
    r=x.index_select(1,index.flatten()).reshape(len(x),4,2,-1)
    a,b=r.unbind(2)
    d=a-b
    level=a[:,0].mean(1,keepdim=True)
    polarity=(19.*(level-.244)).sigmoid()
    z=(a+b)*.5-.5*polarity[:,None]
    sd=((z-z.mean(-1,keepdim=True)).square().mean(-1,keepdim=True)+.000009).sqrt()
    # Strictly zero for a time-independent trace. No shrinkage floor.
    v=d.square().mean(-1,keepdim=True).sqrt()
    return z/sd*v,d,polarity[:,None],v


def prepare(x,index,flip,kind):
    z,d,b,v=physical(x,index)
    side=1.-2.*b*flip
    if kind in ("NoRate","PairNoRate"):
        d=d*0.
    if kind in ("NoShape","PairNoShape"):
        z=z*0.
    return torch.cat([z,d],2)*side,side,b,v


def statistics(data,mode,kind):
    device=data[0].device
    index=torch.as_tensor(receivers(mode),device=device)
    flip=torch.tensor([0.,0.,1.,1.],dtype=torch.double,device=device).view(1,4,1)
    inverse=torch.as_tensor(O.grid(mode)[1][:,:40],device=device)
    width=index.shape[-1]*2
    stats=[]
    for part in data:
        g=torch.zeros((4,width+40,width+40),device=device,dtype=torch.float64)
        # Each contiguous run of eight study quartets keeps both ages.
        # Use complete groups, spreading groups across study shards.
        chunks=part.view(-1,8,4,235)
        selected=chunks[::max(1,len(chunks)//8192)][:8192].flatten(0,1)
        for raw in selected.split(3072):
            a=raw.flatten(0,1).double()
            obs,f,_,r=prepare(a[:,:75],index,flip,kind)
            y=40.*a[:,75:].reshape(-1,4,40)
            if kind in ("PairLead","Lead"):
                y0=y[:,3]
            elif kind=="Center":
                y0=J.tangent(y.flatten(1))
            else:
                y0=y[:,1]
            target=torch.gather(y0[:,None].expand(-1,4,-1),2,
                                inverse[None].expand(len(y0),-1,-1))*f
            v=torch.cat([obs,target],2)
            n,b,k=v.shape
            w=J.C.contrast(v.view(n,-1)).reshape(n//4,4,b,k).transpose(0,1).reshape(4,n,k)
            g+=w.transpose(1,2)@w
        stats.append(g/(len(selected)*16))
    a,b,d=stats
    def solve(g):
        total=g.sum(0)
        # Metric on common, polarity, scale and interaction directions.
        mu=g[:,width:,width:].diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(.0002)
        var=(mu[0]/mu).clamp(.25,100.)
        if kind in ("PairRate","PairLead","PairNoShape","PairNoRate"):
            total=(g*var[:,None,None]).sum(0)
        u=total[:width,:width]
        ridge=.04*torch.trace(u).clamp_min(1.e-9)/width
        return torch.linalg.solve(u+ridge*torch.eye(width,device=device),total[:width,width:])
    return torch.stack((solve((a+b)*.5),solve(d))).float()


class Present(nn.Module):
    def __init__(self,mode,kind,data):
        super().__init__()
        self.kind=kind
        i=torch.as_tensor(receivers(mode))
        self.register_buffer("indices",i)
        self.register_buffer("flip",torch.tensor([0.,0.,1.,1.]).view(1,4,1))
        self.register_buffer("restore",torch.as_tensor(O.grid(mode)[1][:,:40]))
        w=statistics(data,mode,kind) if data is not None else torch.zeros(2,i.shape[-1]*2,40)
        self.register_buffer("weights",w)

    def forward(self,x):
        z,f,b,v=prepare(x,self.indices,self.flip,self.kind)
        a,d=self.weights.unbind(0)
        v=(1.-b)*(z@a)+b*(z@d)
        return torch.gather(v,2,self.restore[None].expand(len(x),-1,-1))*f


def bridge(x,net):
    # Distinguish a well-excited finite horizon from a smooth local
    # continuation. The observable quantity is a relative clock proxy.
    r,sd,a,b,z,cur=J.observe(x,net)
    # alpha ~ h and beta ~ h in the smooth, nondegenerate regime.
    cs=.28 if net.lag==4 else .36
    scale=((a*b).clamp_min(0.)/(.32*cs)).sqrt()
    if net.name=="Slope":
        scale=b/.31
    elif net.name=="Curve":
        scale=a/cs
    if net.name=="SharpClock":
        scale=scale*.75
    if net.name=="SoftClock":
        scale=scale*1.4
    if net.name=="Keep":
        return r*0.+1.
    if net.name=="Static":
        return r*0.
    # Positive floor only appears in the denominator. Cap anticipation
    # of apparent fast motion by the evidence for any time variation.
    scale=torch.minimum(scale,b*12.)
    w=(scale/.625).clamp(0.,1.)
    if net.name=="LinearClock":
        return w
    return w*w*(3.-2.*w)
