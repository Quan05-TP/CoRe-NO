"""Observed aperture to volumetric field. Baselines and joint conditional response."""
import math,torch
from torch import nn
from torch.nn import functional as F
# Names of competing maps, all trained on identical positions and records.
METHODS=("global","tokens","local","cross","splat","joint","decouple","hybrid")
def mlp(n,h,m):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,m))
class Block(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(8,n),nn.SiLU(),nn.Conv2d(n,n,3,padding=1),
                               nn.GroupNorm(8,n),nn.SiLU(),nn.Conv2d(n,n,3,padding=1))
    def forward(self,x):return x+self.net(x)
class Vol(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.first=nn.Sequential(nn.Conv2d(n,96,1),Block(96),Block(96),Block(96))
        self.full=nn.Sequential(nn.Conv2d(96,64,3,padding=1),Block(64),Block(64),nn.Conv2d(64,24,1))
    def forward(self,a):
        h=self.first(a)
        return self.full(F.interpolate(h,size=25,mode="bilinear",align_corners=False)).permute(0,2,3,1).reshape(-1,25,25,12,2)
class Pool(nn.Module):
    # Dale-inspired attention scores with count/mask-aware pooling.
    def __init__(self,d=96,n=2):
        super().__init__()
        self.embed=nn.Linear(24,d)
        self.context=mlp(d+4,d,d)
        self.norm=nn.LayerNorm(d)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d,4,2*d,dropout=0.,batch_first=True,norm_first=True,activation="gelu")for _ in range(n)])
    def forward(self,a,p,m):
        x=self.embed(a)
        x=x+self.context(torch.cat((x,p),-1))
        for layer in self.layers:x=layer(x,src_key_padding_mask=~m)
        return self.norm(x)
def average(x,m):
    return (x*m[...,None]).sum(1)/m.sum(1,keepdim=True).to(x.dtype)
def encode(x,p,m):
    # Local contrast, amplitude and phase slopes use only the available six numbers.
    q=average(x,m)
    a=x-q[:,None]
    sd=average(a.square(),m).clamp_min(2e-4).sqrt()
    dx=torch.cat((a[:,:,:2]-a[:,:,1:3],a[:,:,3:5]-a[:,:,4:]),-1)
    cnt=m.sum(1,keepdim=True).float()
    return torch.cat([x,a*3,(a/sd[:,None]).clamp(-5,5),dx*7,p[:,:,2:]],2),torch.cat([q,sd,cnt.log()/5.55],1)
def query(n):
    g=torch.linspace(-1+1./n,1-1./n,n)
    u,v=torch.meshgrid(g,g,indexing="ij")
    return torch.stack((v,u),-1).reshape(1,n*n,2)
class Model(nn.Module):
    def __init__(self,key,n=10):
        super().__init__()
        self.key=key;self.n=n
        self.register_buffer("query",query(n))
        self.pool=Pool(96,4 if key=="global"else 2)
        self.global_head=mlp(96+13,128,32)
        self.base=mlp(96+13,128,2)
        if key=="global":
            self.compress=mlp(96+13,192,6*6*32)
        elif key=="tokens":
            self.project=nn.Linear(96,96)
            self.query_head=mlp(2,128,96)
            self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        else:
            self.relative=mlp(10,32,8)
            self.values=nn.Linear(96,96)
            self.context=mlp(96+13,64,8)
            self.skew=nn.Linear(96,8)
            self.proj=nn.Linear(8*12,96)
            self.mix=nn.Linear(8*12,96)
        self.volume=Vol(32+32 if key=="global"else 32+96)
    def geometry(self,p):
        delta=self.query[:,None]-p[:,:,None,:2]
        angle=p[:,:,None,2:]
        a=(delta*angle).sum(-1,keepdim=True)
        b=delta[...,0:1]*angle[...,1:]-delta[...,1:]*angle[...,0:1]
        r=delta.square().sum(-1,keepdim=True)
        return torch.cat([a,b,a.abs(),b.abs(),a.square(),b.square(),r,(-r*4).exp(),(-r*12).exp(),(-r*40).exp()],-1)
    def spatial(self,h,p,m,glob):
        b,s,d=h.shape
        n=self.n**2
        g=self.geometry(p)
        kernel=self.relative(g).float()
        bias=self.skew(h).float()
        length=g[...,6:7]
        scale=h.new_tensor([2.,5.,10.,16.,22.,36.,50.,82.]).float()
        k=kernel-length*scale
        valid=m[:,None,None,:]
        k=k.permute(0,3,2,1)
        value=self.values(h).view(b,s,8,12).permute(0,2,1,3)
        u=torch.softmax((k+bias.transpose(1,2)[:,:,None]).masked_fill(~valid,-1e7),-1)
        att=u@value
        if self.key=="local":out=self.proj(att.transpose(1,2).flatten(2))
        else:
            # Detection sensitivity lives on the actual sampled aperture.
            # Signed mixing in value space, independent kernels for aperture modes.
            amp=(.6+.8*torch.sigmoid(bias.transpose(1,2)[:,:,None]))
            A=(k.clamp(-25.,3.).exp()*amp*valid).float()
            A=A/(A.sum(2,keepdim=True)+.03)
            t=F.softplus(self.context(glob).float())*.1+.01
            with torch.autocast("cuda",enabled=False):gram=A@A.transpose(-1,-2)
            diag=gram.diagonal(dim1=2,dim2=3)
            with torch.autocast("cuda",enabled=False):v=A@value.float()
            if self.key=="splat":f=v/(A.sum(-1,keepdim=True)+.02)
            elif self.key=="cross":f=v/(diag[...,None]+t[:,:,None,None])
            else:
                eye=torch.eye(n,device=h.device)
                # Disable autocast at the linear solve. One factorization for all channels.
                with torch.autocast("cuda",enabled=False):
                    G=gram.float()+t[:,:,None,None]*eye
                    f=torch.linalg.solve_ex(G,v.float())[0]
                    if self.key=="decouple":f=v.float()/(diag[...,None]+t[:,:,None,None])
            out=self.proj(f.transpose(1,2).flatten(2))
            if self.key in ("decouple","hybrid"):out=out+self.mix(att.transpose(1,2).flatten(2))
        return out
    def forward(self,x,p,m):
        a,c=encode(x,p,m)
        h=self.pool(a,p,m)
        glob=torch.cat((average(h,m),c),1)
        glob0=self.global_head(glob)
        if self.key=="global":f=self.compress(glob).view(-1,6,6,32)
        elif self.key=="tokens":
            h=self.project(h)
            q=self.query_head(self.query.expand(len(h),-1,-1))
            f=self.attn(q,h,h,key_padding_mask=~m,need_weights=False)[0].reshape(-1,self.n,self.n,96)
        else:f=self.spatial(h,p,m,glob).reshape(-1,self.n,self.n,96)
        g=glob0[:,None,None].expand(-1,f.shape[1],f.shape[2],-1)
        z=self.volume(torch.cat((f,g),-1).permute(0,3,1,2))
        return self.base(glob).float()[:,None,None,None]+z.float()
