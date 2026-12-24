"""Learned comparison methods with a common input budget and strip target.

Models are task adaptations. Grid operators here act on a sparse
perimeter-time cylinder. All original samples survive the embedding.
No input feature is computed from an unobserved value.
"""
import numpy as np
import torch
from torch import nn
from . import practice as P, channels as C, secant as S

NAMES=("Perceptron","BranchTrunk","Temporal","Fourier","EncoderDecoder",
       "Local","Attention","LinearLift","Operator","Unpaired")


def positions(mode):
    return P.I.sites()[P.I.arrays()[mode]]


def chart(mode):
    # Receiver coordinate on a 4 x 8 cylinder. Rows 0 and 2 sample
    # opposing faces. Channels code the second ring explicitly.
    # Every reading has a distinct sparse feature.
    a=positions(mode)
    indices=[]
    for i,j,t in a:
        if j<=4 or j>=15:
            side=int(j>10)*2
            q=min(j,19-j)
            u=i-6
        elif i<=4 or i>=15:
            side=1+int(i<10)*2
            q=min(i,19-i)
            u=j-6
        else:
            raise ValueError("inside")
        assert 0<=u<8 and q in (3,4)
        vertex=(side*8+(u if side<2 else 7-u))
        indices.append((vertex,(4-q)*13-t))
    e=np.zeros((75,32,26),dtype="f4")
    for n,(i,j)in enumerate(indices):
        e[n,i,j]=1.
    assert len(set(indices))==75 and e.sum()==75
    return e


def temporal(mode):
    a=positions(mode)
    states=np.unique(a[:,:2],axis=0)
    assert len(states)<=32
    cube=np.zeros((75,13,32),dtype="f4")
    for i,(r,c,t)in enumerate(a):
        j=np.nonzero((states==[r,c]).all(1))[0][0]
        cube[i,t+12,j]=1.
    assert cube.sum()==75 and cube.sum(0).max()==1.
    return cube


def matrix(k):
    # Real orthonormal Fourier decomposition at 32 ordered positions.
    x=np.arange(32)
    f=(np.arange(k)+1)[:,None]*x*np.pi/16
    re=np.vstack([np.ones(32)/np.sqrt(32),np.cos(f)/4.])
    im=np.vstack([np.zeros(32),np.sin(f)/4.])
    return np.stack([re.T,im.T],axis=0)


class Fourier(nn.Module):
    def __init__(self,d=64,k=10):
        super().__init__()
        self.register_buffer("ft",torch.tensor(matrix(k),dtype=torch.float32))
        self.spec=nn.Parameter(torch.randn(2,k+1,d,d)/(d**.5))
        self.local=nn.Linear(d,d)
        self.norm=nn.LayerNorm(d)

    def forward(self,a):
        x=self.norm(a)
        c,s=self.ft.unbind()
        u,v=self.spec.unbind()
        r=(c.T@x).transpose(0,1)
        i=(s.T@x).transpose(0,1)
        y=c@(r@u-i@v).transpose(0,1)+s@(r@v+i@u).transpose(0,1)
        return a+.5*nn.functional.gelu(self.local(x)+y)


class Attention(nn.Module):
    def __init__(self,d=80,heads=5):
        super().__init__()
        self.h=heads
        self.inp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*3))
        self.out=nn.Linear(d,d)
        self.ff=C.Unit(d)

    def forward(self,x):
        n,p,d=x.shape
        q,k,v=self.inp(x).reshape(n,p,3,self.h,d//self.h).permute(2,0,3,1,4).unbind()
        a=(q@k.transpose(-2,-1)/(d//self.h)**.5).softmax(-1)
        return self.ff(x+.5*self.out((a@v).transpose(1,2).reshape(n,p,d)))


class Local(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d*3),nn.Linear(d*3,d*2),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x):
        return x+.5*self.net(torch.cat([x.roll(1,1),x,x.roll(-1,1)],2))


class UNet(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.fine=Local(d)
        self.mid=Local(d)
        self.deep=nn.Sequential(Local(d),Local(d))
        self.up=nn.Sequential(nn.Linear(2*d,d),Local(d))
        self.out=nn.Sequential(nn.Linear(2*d,d),Local(d))

    def forward(self,x):
        def pool(t):
            return (t[:,::2]+t[:,1::2])*.5
        def combine(a,b):
            return torch.cat([a,b.repeat_interleave(2,1)],2)
        f=self.fine(x)
        m=self.mid(pool(f))
        h=self.deep(pool(m))
        t=self.up(combine(m,h))
        return self.out(combine(f,t))


class Shallow(nn.Module):
    # Gated recurrence written explicitly to allow CUDA graph capture.
    # Missing time slices carry a mask, including entirely empty times.
    def __init__(self,d=192):
        super().__init__()
        self.gates=nn.Linear(68,3*d)
        self.hidden=nn.Linear(d,3*d,bias=False)
        self.out=nn.Sequential(nn.Linear(d*3,448),C.Unit(448),nn.LayerNorm(448))

    def forward(self,x):
        y=self.gates(x)
        h=torch.zeros_like(y[:,0,:y.shape[2]//3])
        history=[]
        for q in y.unbind(1):
            a,b,c=q.chunk(3,1)
            i,j,k=self.hidden(h).chunk(3,1)
            r=(a+i).sigmoid()
            z=(b+j).sigmoid()
            h=z*h+(1.-z)*(c+r*k).tanh()
            history.append(h)
        return self.out(torch.cat([history[j]for j in (8,11,12)],1))


def targets():
    # Distinct coordinates and multi-resolution Fourier features.
    a=np.indices((4,4,10)).reshape(3,160).T
    x=(a+.5)/np.array([[4.,4.,10.]])
    u=(np.pi*x[:,:,None]*np.array([1,2,4,8,12])[None,None,:]).reshape(160,-1)
    return np.column_stack([x,np.cos(u),np.sin(u)])


class Baseline(nn.Module):
    def __init__(self,scheme,mode,w):
        super().__init__()
        self.scheme=scheme
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("white",w[0])
        self.register_buffer("diff",torch.tensor(S.changes(mode),dtype=torch.float32))
        d=448
        if scheme=="Temporal":
            enc=temporal(mode)
            self.backbone=Shallow()
        elif scheme in ("Fourier","Attention","EncoderDecoder","Local"):
            enc=chart(mode)
            dim=64 if scheme!="Attention"else 80
            if scheme=="EncoderDecoder":
                chain=[UNet(dim)]
            else:
                block={"Fourier":Fourier,"Attention":Attention,"Local":Local}[scheme]
                chain=[block(dim)for _ in range(3)]
            self.backbone=nn.Sequential(nn.Linear(56,dim),*chain,nn.LayerNorm(dim),
                                        nn.Linear(dim,24),nn.Flatten(),nn.Linear(768,d),
                                        C.Unit(d),nn.LayerNorm(d))
        else:
            enc=None
            self.backbone=nn.Sequential(nn.Linear(240,d),*(C.Unit(d)for _ in range(5)),nn.LayerNorm(d))
        if enc is not None:
            self.register_buffer("map",torch.tensor(enc.reshape(75,-1)))
            self.register_buffer("mask",torch.tensor(enc.sum(0)))
        if scheme=="BranchTrunk":
            self.register_buffer("grid",torch.tensor(targets(),dtype=torch.float32))
            self.trunk=nn.Sequential(nn.Linear(33,192),nn.SiLU(),C.Unit(192),nn.Linear(192,256))
            self.head=nn.Sequential(nn.Linear(d,768),nn.SiLU(),nn.Linear(768,256))
        else:
            self.head=nn.Sequential(nn.Linear(d,1152),nn.SiLU(),nn.Linear(1152,160))
        if scheme=="Operator":
            self.left=nn.Linear(d,768)
            self.right=nn.Linear(75,768,bias=False)
            self.return_map=nn.Linear(768,160,bias=False)
        if scheme=="LinearLift":
            self.left=nn.Linear(d,75)
            self.match=nn.Linear(75,160,bias=False)
        self.probe=nn.Sequential(nn.Linear(d+32,224),nn.SiLU(),nn.Linear(224,6))

    def forward(self,x):
        mu=x.mean(1,keepdim=True)
        u=x-mu
        amp=(u.square().mean(1,keepdim=True)+.000025).sqrt()
        a=x@self.diff
        v=(a.square().mean(1,keepdim=True)+.000001).sqrt()
        g=x[:,:8]-x[:,8:16]
        t=(g.square().mean(1,keepdim=True)+.000001).sqrt()
        b=torch.cat([2.*mu,torch.tanh(8.*mu-2.),torch.log(20.*amp),torch.log(v/amp)],1)
        if hasattr(self,"map"):
            m=self.mask.expand(len(x),-1,-1)
            z=((u/amp)@self.map).view_as(m)
            f=torch.cat([z,m,b[:,None].expand(-1,z.shape[1],-1)],2)
        else:
            f=torch.cat([u/amp,u@self.white,a/v,g/t,b,torch.log(t/amp),t/amp,torch.log(35.*v)],1)
        h=self.backbone(f)
        y=self.head(h)
        if self.scheme=="BranchTrunk":
            y=y@self.trunk(self.grid).T/8.
        elif self.scheme=="Operator":
            y=y+self.return_map(self.left(h)*self.right(u@self.white))
        elif self.scheme=="LinearLift":
            y=y+self.match(self.left(h)+u/amp)
        c=y.detach().index_select(1,self.core)
        q=self.probe(torch.cat([h.detach(),c,c.abs()],1))
        return y,q


def objective(y,t,q,model):
    return C.objective(y,t,q,model,pair=model.scheme!="Unpaired",coefficient=.15)


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(55234)
    a=[torch.randn(24,4,235)*.04 for _ in range(3)]
    for mode in P.I.MODES[:2]:
        for arm in NAMES:
            net=Baseline(arm,mode,S.metric(a))
            x=a[0].flatten(0,1)[:,:75]
            y=a[0].flatten(0,1)[:,75:]*40.
            p,q=net(x)
            cost=objective(p,y,q,net)
            assert torch.isfinite(cost)
            cost.backward()
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters())
            torch.testing.assert_close(p[:1],net(x[:1])[0],rtol=1.e-4,atol=1.e-5)
            print(arm,mode,sum(t.numel()for t in net.parameters()),float(cost))


if __name__=="__main__":
    smoke()
