"""H265. Four end-to-end neural references on all measured values.

The layout and coordinate code are fixed and independent of data.
The only affine statistics come from training records. Spatial packing
into 16x16 cells preserves each subpixel address explicitly.
"""
from functools import lru_cache
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from . import prepare188 as prior,network80 as geo,features261 as features
from . import model262 as n
BATCH=n.BATCH
D=15
METHODS=("Branch265","Tokens265","Fourier265","Filter265")
N=16


@lru_cache(None)
def addresses():
    a=prior.layout(64)[0]
    lo,hi=geo.keys(14,"cpu")[-2:]
    b=geo.l.array(14)[0]
    ix=np.r_[lo.numpy(),hi.numpy(),:9]
    assert len(set(ix))==75
    q=b[ix].copy()
    q[:,2]+=13
    xy=np.vstack((a,q))
    (x,y,t)=xy.T
    x=x+32
    y=y+32
    col=16*t+4*(x%4)+y%4
    p=(N*(x//4)+y//4)*224+col
    ids,ix=np.unique(p,return_index=True)
    assert len(ix)==3916+75 and min(ids)>=0 and max(ids)<N*N*224
    remap=np.full(N*N*224,4135,dtype=np.int64)
    remap[ids]=ix
    return torch.from_numpy(remap).reshape(N,N,224)


def convert(data,norm,labels=False):
    mu,s=norm["r"]
    r=((data["r"]-mu)/s).clamp(-5.,5.)
    # Summary moments independent of any physics solver or fitted rule.
    mu,s=norm["g"]
    g=((data["g"][:,:-45]-mu[:-45])/s[:-45]).clamp(-5.,5.)
    coeff=data["coef"].float().clamp(.0005,2.)
    raw=data["r"][:,4060:4135].float()
    result=[r,g,raw,coeff]
    if labels:
        y=(data["y"]/data["scale"][:,None]).clamp(-12.,12.).float()
        result.extend((y,y.norm(dim=1).clamp_min(.025)))
    assert all(v.isfinite().all()for v in result)
    return tuple(result)


def dimensions(data):
    return [data["r"].size(-1),data["g"].size(-1)-45]


def mlp(*dims):
    layers=[]
    for k,(a,b)in enumerate(zip(dims,dims[1:])):
        if k:layers.append(nn.SiLU())
        layers.append(nn.Linear(a,b))
    return nn.Sequential(*layers)


class Spectral(nn.Module):
    def __init__(self,h=32,m=4):
        super().__init__()
        self.m=m
        self.weights=nn.Parameter(torch.randn(2*m,m,h,h,2)/np.sqrt(2*h))
        self.local=nn.Linear(h,h)
    def forward(self,x):
        m=self.m
        z=torch.fft.rfft2(x,dim=(1,2),norm="ortho")
        a=torch.cat([z[:,:m,:m],z[:,-m:,:m]],1)
        h=torch.einsum("bxyc,xycd->bxyd",a,torch.view_as_complex(self.weights))
        out=torch.zeros_like(z)
        out[:,:m,:m]=h[:,:m]
        out[:,-m:,:m]=h[:,m:]
        y=torch.fft.irfft2(out,s=(N,N),dim=(1,2),norm="ortho")
        return F.gelu(y+self.local(x))


class Model(nn.Module):
    def __init__(self,key,dr,dg):
        super().__init__()
        self.key=key
        self.context=mlp(dg+83,192,128)
        if key=="Branch265":
            self.history=mlp(4060,88,192,128)
            self.branch=mlp(256,160,96)
            t=geo.l.TARGET[:16,:2].astype(np.float32)+.5
            self.register_buffer("xy",torch.from_numpy(t))
            self.trunk=mlp(2,64,96,96)
            self.register_buffer("dct",features.r.dct("cpu").float())
        elif key=="Tokens265":
            _,ix,iy=geo.l.past(14)
            # Twenty disjoint sensor-history packets with known positions.
            raw=prior.short.l.past(14)[0]
            group=(raw[:,2]-1)//5
            origin=(raw[:,0]>0).astype(int)*2+(raw[:,1]>0)
            j=np.stack([np.where(5*origin+group==i)[0]for i in range(20)])
            assert j.shape==(20,203)and len(np.unique(j))==4060
            self.register_buffer("idx",torch.from_numpy(j).long())
            self.embed=mlp(203,128,128)
            self.pos=nn.Parameter(.2*torch.randn(1,21,128))
            self.attn=nn.ModuleList([nn.TransformerEncoderLayer(128,4,384,dropout=.1,activation="gelu",
                            batch_first=True,norm_first=True)for _ in range(2)])
            self.out=mlp(256,128,D)
        elif key=="Fourier265":
            self.register_buffer("idx",addresses())
            self.embed=nn.Linear(224,32)
            self.spec=nn.Sequential(*[Spectral()for _ in range(3)])
            self.out=mlp(128+128+32,224,128,D)
        elif key=="Filter265":
            self.history=mlp(4060,64,128)
            self.coefficients=mlp(256,160,128,15*66)
            self.shrink=mlp(256,128,15)
        else:raise ValueError(key)
    def forward(self,r,g,raw,coef):
        cv=self.context(torch.cat((r[:,4060:],g),1))
        hist=F.dropout(r[:,:4060],.12,self.training)
        if self.key=="Branch265":
            code=self.branch(torch.cat((self.history(hist),cv),1))
            y=(code@self.trunk(self.xy).T)@self.dct.T
        elif self.key=="Tokens265":
            a=torch.cat((cv[:,None],self.embed(hist[:,self.idx])),1)+self.pos
            for layer in self.attn:a=layer(a)
            y=self.out(torch.cat([a[:,0],a[:,1:].mean(1)],1))
        elif self.key=="Fourier265":
            s=torch.cat([hist,r[:,4060:4135],r[:,:1]*0.],1)
            y=self.spec(self.embed(s[:,self.idx]))
            core=y[:,7:9,7:9].flatten(1)
            y=self.out(torch.cat([cv,core,y.mean((1,2))],1))
        else:
            pool=torch.cat((self.history(hist),cv),1)
            filt=self.coefficients(pool).unflatten(1,(15,66))
            y=(filt*raw[:,None,:66]).sum(2)*torch.sigmoid(self.shrink(pool))
        return 2.*coef*y.tanh()


def objective(pred,y,band):
    diff=(pred-y).square().sum(1).add(1.e-9).sqrt()
    return (diff/(.35+.65*band)+.10*(diff+.02).log()).mean()


@torch.no_grad()
def infer(net,src):
    return torch.cat([net(*(v[j:j+128]for v in src[:4]))for j in range(0,len(src[0]),128)])
