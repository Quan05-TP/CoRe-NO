"""Raw-history controls adapted to the same 32 receiver spectral map.

Use the exact same training-fitted spectral approximation as the proposed
reconstructor. The controls also get a train-derived image warm start,
the complete observed history in the retained 320 bins and the same
artificial perturbations. The operator has no trainable parameters.
"""
import torch
from torch import nn
from torch.nn import functional as F
from restoration import Restore,conv,tiny
from structure514 import Structure

class Sensor(nn.Module):
    """Update the dual state on the receiver x frequency grid."""
    def __init__(self):
        super().__init__()
        self.block=nn.Sequential(conv(16,32),nn.PReLU(32),conv(32,32),
                                 nn.PReLU(32),tiny(conv(32,8)))
    def forward(self,observed,pred,residual,last,state):
        def to_grid(t):
            return t.view(len(t),32,-1,2).permute(0,3,1,2)
        t=torch.cat([to_grid(x) for x in (observed,pred,residual,last)]+[state],1)
        return self.block(t.clamp(-12.,12.).contiguous(memory_format=torch.channels_last)).float()

class Inverse(nn.Module):
    """Paired image memories, with shared vs stage-specific regularizers."""
    def __init__(self,op,mode,scale,width=32,k=3):
        super().__init__()
        self.op=op
        self.mode=mode
        self.k=k
        self.scale=scale
        self.dual=mode in ('lpd','corrected','plpd')
        self.tied=mode=='modl'
        assert mode in ('lpd','corrected','plpd','modl','primal')
        self.encoder=nn.ModuleList(Restore(16,width,7,1) for _ in range(1 if self.tied else k))
        if self.dual:self.measure=nn.ModuleList(Sensor() for _ in range(k))
        t=torch.linspace(-1.,1.,256)
        a,b=torch.meshgrid(t,t,indexing='ij')
        self.register_buffer('coords',torch.stack([a,b,a*a+b*b,a*b])[None],persistent=False)
    def forward(self,batch):
        hist,v=batch
        scale=self.scale
        h0,h1,x0,r0=hist.unbind(1)
        state=x0.new_zeros(len(x0),4,256,256)
        z=x0
        static=torch.cat([torch.stack((5*x0,12*(h0-x0),16*(h1-x0),30*r0),1),
                          self.coords.expand(len(v),-1,-1,-1)],1)
        if self.dual:
            dstate=v.new_zeros(len(v),8,32,v.shape[1]//64)
            prev=torch.zeros_like(v)
        for j in range(self.k):
            sim=z.flatten(1)@self.op.A.T
            raw=v-sim
            if self.dual:
                d=raw/scale
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    t=self.measure[j](v/scale,sim/scale,d,prev,dstate)
                dstate=(dstate+t).clamp(-8.,8.)
                prev=d
                raw=raw+scale*dstate[:,:2].permute(0,2,3,1).reshape(len(v),-1)
            back=(raw@(self.op.A if self.mode in ('lpd','primal') else self.op.P)).view_as(z)
            aux=torch.stack([z*5.,(z-x0)*14.,back*(4. if self.mode in ('lpd','primal')else 25.),
                             (z-h0)*10.],1)
            netin=torch.cat([static,aux,state],1).clamp(-10.,10.)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=self.encoder[0 if self.tied else j](netin.contiguous(memory_format=torch.channels_last))
            proposal=z+.12*y[:,0]
            state=(state+y[:,1:5]).clamp(-6.,6.)
            if self.mode in ('modl','corrected'):
                known=self.op.update(proposal.flatten(1),v).view_as(z)
                # MoDL has a fixed ridge solve, whereas the model-error
                # branch learns how much of the correction to apply.
                gain=1. if self.tied else state[:,0].sigmoid()
                z=proposal+gain*(known-proposal)
            else:z=proposal
            z=z.clamp(-.15,1.15)
        return z,y[:,5].clamp(-7.,5.),y[:,6].clamp(-7.,5.)

class Pair:
    def __init__(self,x,v):
        self.x=x
        self.v=v
        assert len(x)==len(v) and x.device==v.device
        self.device=x.device
    def __len__(self):return len(self.x)
    def __getitem__(self,idx):return Pair(self.x[idx],self.v[idx])
    def float(self):return self.x.float(),self.v.float()
    def split(self,n):
        return (Pair(a,b) for a,b in zip(self.x.split(n),self.v.split(n)))

class Learned(nn.Module):
    """An end-to-end, non-geometric receiver-to-pixel competitor.

    Shared per-receiver temporal encoding followed by a learned linear map
    from all encoded receiver histories to a multichannel 64 x 64 image.
    No access to A, its calibration fit, sparse BP or image warm starts.
    """
    def __init__(self,n=320):
        super().__init__()
        self.sensor=nn.Sequential(nn.Conv1d(2,32,7,2,3),nn.SiLU(),nn.Conv1d(32,32,5,2,2),
                   nn.SiLU(),nn.Conv1d(32,16,5,2,2),nn.SiLU(),nn.Conv1d(16,4,3,1,1))
        self.mapping=nn.Linear(32*4*(n//8),4096*4)
        self.decode=nn.Sequential(nn.Conv2d(4,64,1),nn.PixelShuffle(4))
        self.image=Restore(4,48,3,2)
    def forward(self,v):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            u=self.sensor(v.view(-1,v.shape[-1]//64,2).transpose(1,2))
            x=self.mapping(u.reshape(len(v),-1)).view(len(v),4,64,64)
            y=self.decode(x)
            z=self.image(y.contiguous(memory_format=torch.channels_last))
        return .15*z[:,0],z[:,1].clamp(-7.,5.),z[:,2].clamp(-7.,5.)
