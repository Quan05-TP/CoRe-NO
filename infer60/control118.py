"""Matched source-trained spatial operator references with a common history adapter.

All methods use the normalized H91 packet and its common six non-neural
proposals and the same frozen H53 in all 21 windows as H117. Each must infer a 16-component response without a reading at
a single internal location. No target code, other query or simulation ID.
"""
import torch,numpy as np
from torch import nn
from . import reader117 as b,cov79 as cv
from .transfer83 import amp,dot,signed,dense
from .network80 import ctr

ARMS=("Fourier118","Graph118","Branch118","Perceiver118","Recurrent118","Ridge118")
N=20
K=7
W=96
F=84+K*16+14
B=b.base.D+F+16


def mesh(g):
    # Exactly represent locations and single landmark, with no interpolation
    # of the observations. Restrict nonuniform Fourier sums to the sensor set.
    pos=cv.offsets(g)[0].astype('d')+.5
    grid=pos[np.r_[0:33,81:97]]
    cell=2*(g+2)
    scale=grid/cell
    wave=np.array([(i,j) for i in range(-3,4)for j in range(-3,4)if i>0 or i==0 and j>=0])
    angle=scale@wave.T*(2.*np.pi)
    norm=np.full(len(wave),2./len(grid))
    norm[0]=1./len(grid)
    dist=np.linalg.norm(scale[:,None]-scale[None],axis=-1)
    sig=np.array([.09,.25,.42,.80])
    ker=np.exp(-.5*(dist[None]/sig[:,None,None])**2)
    kn=ker/ker.sum(-1,keepdims=True)
    xy=np.column_stack((scale,scale**2,np.linalg.norm(scale,axis=-1)))
    return xy,np.cos(angle),np.sin(angle),norm,kn


def fields():
    a=[mesh(g) for g in (4,14)]
    return [torch.tensor(np.stack(z),dtype=torch.float)for z in zip(*a)]


class Spectral(nn.Module):
    """Truncated spatial Fourier integral on the irregular instrument grid.

    Conjugate mode partners use shared real weights and opposite imaginary
    parts. Use explicit sums for the given addresses, without rasterizing.
    """
    def __init__(self,w):
        super().__init__()
        self.w=w
        self.freq=nn.Parameter(torch.randn(25,w,w,2)*(.48/w**.5))
        self.local=nn.Linear(w,w)
        self.norm=nn.LayerNorm(w)

    def forward(self,x,c,s,r):
        z=self.norm(x)
        re=(c.transpose(-1,-2)@z).transpose(0,1)
        im=-(s.transpose(-1,-2)@z).transpose(0,1)
        u,v=self.freq.unbind(-1)
        a=(re@u-im@v).transpose(0,1)
        b=(re@v+im@u).transpose(0,1)
        return x+nn.functional.gelu(self.local(z)+(c*r)@a-(s*r)@b)


class Graph(nn.Module):
    """Normalized coordinate kernels and learned messages at four radial scales."""
    def __init__(self,w):
        super().__init__()
        self.message=dense(5*w,2*w,w)
        self.norm=nn.LayerNorm(w)

    def forward(self,x,kn):
        feature=self.norm(x)
        msg=kn@feature[:,None]
        return x+self.message(torch.cat((feature,msg.transpose(1,2).flatten(2)),-1))


class Attention(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.query=nn.Linear(w,w)
        self.source=nn.Linear(w,2*w)
        self.read=nn.Linear(w,w)
        self.norm=nn.LayerNorm(w)
        self.ff=dense(w,2*w,w)

    def forward(self,x,y):
        heads=lambda u:u.unflatten(-1,(4,-1)).transpose(1,2)
        q=heads(self.query(x))
        k,v=map(heads,self.source(y).chunk(2,-1))
        w=(q@k.transpose(-1,-2)/q.size(-1)**.5).softmax(-1)
        h=x+self.read((w@v).transpose(1,2).flatten(2))
        return h+self.ff(self.norm(h))


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.register_buffer("paired",torch.ones(()))
        for key,v in zip(("points","cosine","sine","mult","edges"),fields()):self.register_buffer(key,v)
        self.register_buffer('prior',torch.tensor([-.5,-1.,-.6,-.9,-.7,-.7,1.6]))
        self.history=dense(B,128,W)
        self.context=dense(F,W,W)
        self.position=nn.Parameter(torch.randn(20,W)*.05)
        self.relate=nn.Linear(W,W,bias=False)
        self.scorer=dense(W*3+K*2,96,K+2)
        self.use_grid=name in ("Graph118","Fourier118","Perceiver118")
        if self.use_grid:
            G={"Graph118":48,"Fourier118":24,"Perceiver118":64}[name]
            self.lift=nn.Linear(5+4+1+K+1,G)
            self.modulate=nn.Linear(W*3,2*G)
            self.read=dense(G,48,1)
            if name=="Graph118":
                self.layers=nn.ModuleList(Graph(G)for _ in range(4))
            elif name=="Fourier118":
                self.layers=nn.ModuleList(Spectral(G)for _ in range(3))
            else:
                self.hidden=nn.Parameter(torch.randn(8,G)*.1)
                self.aux=nn.Linear(W,G)
                self.layers=nn.ModuleList(Attention(G)for _ in range(3))
        elif name=="Branch118":
            self.trunk=dense(5,112,128)
            self.branch=dense(3*W+F,192,128)
        elif name=="Recurrent118":
            self.embed=nn.Linear(4*W,3*W)
            self.transition=nn.Linear(W,3*W)
            self.read=dense(3*W+F,128,16)
        else:
            self.q=nn.Linear(W,96)
            self.h=nn.Linear(W,96)
            self.eta=nn.Linear(W*3,1)
            self.head=dense(3*W+F,144,16)
            self.value=signed(16*2,16)
            self.lift=nn.Linear(W,16)

    def forward(self,t):
        raw,e,p,y,h,anchor=b.read(t)
        p=torch.cat((p,anchor.unsqueeze(2)),2)
        src=torch.cat((raw,e,p.flatten(2)),-1)
        l=self.history(torch.cat((h,src[:,:N],y),-1))+self.position
        u=self.context(src[:,N])
        assoc=(self.relate(l)*u[:,None]).sum(-1)/W**.5
        memory=(assoc.softmax(-1)[:,None]@l).squeeze(1)
        info=torch.cat((u,l.mean(1),memory),-1)
        err=amp(y[:,:,None]-p[:,:N]).squeeze(-1)
        tau=amp(y)
        risk=err.mean(1)/(.02+tau.mean(1))
        spread=err.unflatten(1,(4,5)).mean(2).std(1,unbiased=False)/(.02+tau.mean(1))
        logits,g=self.scorer(torch.cat((info,risk,spread),-1)).split((K,2),-1)
        weights=(logits+self.prior-14.*(.06+risk).log()).softmax(-1)
        baseline=(weights[...,None]*p[:,N]).sum(1)
        # Each input has a single gap and the same relative grid system.
        index=(e[:,N,0]>0).long()
        xy=self.points.index_select(0,index)
        if self.use_grid:
            d,m,v,a=raw[:,N].split(b.p.S,-1)
            pad=nn.functional.pad
            feat=torch.stack((pad(d,(0,16)),pad(m,(0,16)),pad(v,(0,40)),pad(a,(0,40)),
                             pad(torch.ones_like(v),(0,40)),pad(torch.ones_like(d),(0,16))),-1)
            field=pad(p[:,N],(33,0)).transpose(1,2)
            state=self.lift(torch.cat((xy,feat,field),-1))
            alpha,beta=self.modulate(info).chunk(2,-1)
            state=state*(1.+alpha[:,None].tanh())+beta[:,None]
            if self.name=="Graph118":
                graph=self.edges.index_select(0,index)
                for layer in self.layers:state=layer(state,graph)
            elif self.name=="Fourier118":
                c=self.cosine.index_select(0,index)
                s=self.sine.index_select(0,index)
                r=self.mult.index_select(0,index)[:,None]
                for layer in self.layers:state=layer(state,c,s,r)
            else:
                z=torch.cat((state,self.aux(l)),1)
                hidden=self.hidden[None].expand(len(t),-1,-1)
                hidden=self.layers[0](hidden,z)
                hidden=self.layers[1](hidden,hidden)
                state=self.layers[2](state[:,33:],hidden)
            diff=self.read(state[:,-16:]).squeeze(-1)
        elif self.name=="Branch118":
            branch=self.branch(torch.cat((info,src[:,N]),-1))
            diff=(branch[:,None]*self.trunk(xy[:,33:])).sum(-1)/128.**.5
        elif self.name=="Recurrent118":
            z=self.embed(l.unflatten(1,(4,5)).transpose(1,2).flatten(2))
            state=u.tanh()
            for a in z.unbind(1):
                r,i,x=a.chunk(3,-1)
                R,I,X=self.transition(state).chunk(3,-1)
                alpha=(i+I).sigmoid()
                state=alpha*state+(1.-alpha)*(x+(r+R).sigmoid()*X).tanh()
            diff=self.read(torch.cat((u,state,memory,src[:,N]),-1))
        else:
            key=nn.functional.normalize(self.h(l),dim=-1)
            target=nn.functional.normalize(self.q(u),dim=-1)
            gram=key@key.transpose(1,2)
            rhs=key@target[...,None]
            # Damped fixed-iteration conjugate gradients in the sample space.
            ridge=(.01+1.5*self.eta(info).sigmoid())[:,:,None]
            a=rhs*0.
            w=rhs
            d=w
            mag=lambda z:z.square().sum(1,True)
            size=mag(w)
            for _ in range(7):
                z=gram@d+ridge*d
                step=size/(d*z).sum(1,True).clamp_min(1.e-7)
                a=a+d*step
                w=w-z*step
                new=mag(w)
                d=w+new/size.clamp_min(1.e-7)*d
                size=new
            fit=(weights[:,None,:,None]*p[:,:N]).sum(2)
            value=self.value(torch.cat((y-fit,y),-1))+self.lift(l)
            read=(a.transpose(1,2)@value).squeeze(1)
            diff=self.head(torch.cat((info,src[:,N]),-1))+read
        return ctr(baseline*(1.+g[:,:1].tanh())+diff*(.55+g[:,1:].tanh()))


def make(name):return Model(name)
