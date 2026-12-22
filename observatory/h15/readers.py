"""Fixed-layout competitors. Each reader gets exactly one 75-vector per case."""
import torch
from torch import nn
import numpy as np
from .operator import mlp,register
from .layout import CENTER

class Spectral(nn.Module):
    def __init__(self,d=20,k=6):
        super().__init__()
        self.k=k
        self.weight=nn.Parameter(torch.randn(2,d,d,k,k,2)*(.7/d))
        self.local=nn.Conv2d(d,d,1)
    def forward(self,x):
        z=torch.fft.rfft2(x)
        k=self.k
        w=torch.view_as_complex(self.weight)
        f=torch.zeros_like(z)
        for j,s in enumerate((slice(0,k),slice(-k,None))):
            f[:,:,s,:k]=torch.einsum("bcxy,cdxy->bdxy",z[:,:,s,:k],w[j])
        return torch.nn.functional.gelu(self.local(x)+torch.fft.irfft2(f,s=x.shape[-2:]))

class Blocks(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(d,32,3,padding=1),nn.GELU(),nn.Conv2d(32,32,3,padding=1),nn.GELU())
        self.mid=nn.Sequential(nn.Conv2d(32,48,3,2,1),nn.GELU(),nn.Conv2d(48,64,3,2,1),
                nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GELU(),nn.Conv2d(64,32,3,padding=1))
        self.dec=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.Conv2d(32,20,3,padding=1))
    def forward(self,x):
        a=self.enc(x)
        b=nn.functional.interpolate(self.mid(a),size=(20,20),mode="bilinear",align_corners=False)
        return self.dec(torch.cat([a,b],1))

class GRURead(nn.Module):
    def __init__(self,plan):
        super().__init__()
        # Compress by time, retaining the exact vector plus reading masks.
        times=sorted(set(plan[:,2]))
        mask=torch.tensor((np.array(times)[:,None]==plan[None,:,2]).astype("f4"))
        register(self,dict(mask=mask))
        self.layers=nn.GRU(150,96,2,batch_first=True)
        self.decoder=mlp(96,128,16)
    def forward(self,z):
        x=torch.cat((z[:,None]*self.mask,self.mask.expand(len(z),-1,-1)),2)
        return self.decoder(self.layers(x)[1][-1])

class Competitor(nn.Module):
    def __init__(self,arm,plan):
        super().__init__()
        self.arm=arm
        p=torch.tensor(plan,dtype=torch.float32)
        self.register_buffer("meta",torch.cat((p[:,:2]/9.5-1,p[:,2:]/20.),1))
        self.register_buffer("coords",torch.tensor((CENTER-9.5)/2.,dtype=torch.float32))
        if arm=="MLP":
            self.body=nn.Sequential(nn.Linear(75,256),nn.SiLU(),nn.Linear(256,256),
                           nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,16))
        elif arm=="DeepONet":
            self.branch=mlp(75,192,64)
            self.trunk=mlp(2,64,64)
        elif arm=="SHRED":self.body=GRURead(plan)
        elif arm=="Set":
            self.encoder=mlp(4,80,80)
            self.body=mlp(160,128,16)
        elif arm=="Attention":
            self.encoder=nn.Linear(4,64)
            self.transform=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                64,4,128,dropout=0.,activation="gelu",batch_first=True),2)
            self.query=nn.Linear(2,64)
            self.attend=nn.MultiheadAttention(64,4,batch_first=True)
            self.out=mlp(64,48,1)
        elif arm in ("UNet","FNO"):
            # For a fixed layout, scatter to distinct lag channels, followed by
            # trainable lifting. Static coordinates and mask are visible.
            times=sorted(set(plan[:,2]))
            ids=[times.index(t)*400+20*x+y for x,y,t in plan]
            self.register_buffer("ids",torch.tensor(ids,dtype=torch.long))
            self.times=len(times)
            m=torch.zeros(400*len(times))
            m[self.ids]=1.
            xx,yy=torch.meshgrid(torch.linspace(-1.,1.,20),torch.linspace(-1.,1.,20),indexing="ij")
            self.register_buffer("support",torch.cat([m.view(-1,20,20),torch.stack([xx,yy])]))
            channels=2*self.times+2
            self.body=Blocks(channels) if arm=="UNet" else nn.Sequential(
                nn.Conv2d(channels,20,1),Spectral(),Spectral(),Spectral())
            self.out=nn.Sequential(nn.Conv2d(20,24,1),nn.GELU(),nn.Conv2d(24,1,1))
        elif arm=="AdaptiveLinear":
            self.maps=nn.Linear(75,32*16,bias=False)
            self.router=mlp(75,128,32)
        elif arm=="RidgeNet":self.body=nn.Linear(75,16)
        else:raise ValueError(arm)

    def forward(self,z):
        arm=self.arm
        if arm in ("MLP","SHRED","RidgeNet"):return self.body(z)
        if arm=="AdaptiveLinear":
            return (self.maps(z).view(len(z),32,16)*self.router(z).softmax(-1)[:,:,None]).sum(1)
        if arm=="DeepONet":return self.branch(z)@self.trunk(self.coords).T
        if arm in ("Set","Attention"):
            h=self.encoder(torch.cat((self.meta.expand(len(z),-1,-1),z[:,:,None]),-1))
            if arm=="Set":return self.body(torch.cat((h.mean(1),h.amax(1)),1))
            enc=self.transform(h)
            qry=self.query(self.coords).expand(len(z),-1,-1)
            return self.out(self.attend(qry,enc,enc,need_weights=False)[0]).squeeze(-1)
        a=z.new_zeros((len(z),self.times*400)).scatter(1,self.ids.expand(len(z),-1),z)
        mat=torch.cat([a.view(len(z),-1,20,20),self.support.expand(len(z),-1,-1,-1)],1)
        return self.out(self.body(mat))[:,0,8:12,8:12].reshape(len(z),16)
