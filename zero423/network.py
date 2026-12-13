"""Continuous shared/private conditional operator with a variable source context."""
import math
import torch
from torch import nn
from conditional_layer import posterior


class Positions(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('freq',math.pi*2**torch.arange(5))
        self.project=nn.Linear(22,width)

    def forward(self,q):
        theta=(q[...,None]*self.freq).flatten(-2)
        return self.project(torch.cat((q,theta.sin(),theta.cos()),dim=-1))


class ResponseOperator(nn.Module):
    """Learn pressure/temperature/etc response fields under episodic supervision.

    One episode consists of S other labeled instances and one target. A target
    has zero interior labels; only input-side response instruments may be used.
    All integrations in this implementation take discrete point or cell tokens.
    """
    def __init__(self,din,dout,width=64,method='P',task='LDC',rank=24,local=12):
        super().__init__()
        if method not in ('P','S','I') or width%4:
            raise ValueError('invalid variant or width')
        self.task,self.method,self.dout=task,method,dout
        self.r,self.l=rank,local
        self.pos=Positions(width)
        self.lift=nn.Sequential(nn.Linear(din,width),nn.SiLU(),nn.Linear(width,width))
        self.slots=nn.Parameter(torch.randn(1,16,width)/math.sqrt(width))
        self.pool=nn.MultiheadAttention(width,4,batch_first=True)
        self.mix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                               nn.GELU(),nn.Linear(2*width,width))
        self.read=nn.MultiheadAttention(width,4,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),
                               nn.SiLU(),nn.Linear(width,dout*(2+rank+local)))
        self.instrument=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),
                                     nn.SiLU(),nn.Linear(width,2+rank+local))

    def split_driver(self,x):
        if self.task in ('AR','AA','AG'):
            # Wall pressure is a response, not a second copy of the input.
            return torch.cat((x[...,:8],x[...,8:9]*0,x[...,9:]),-1),x[...,8],x[...,7]
        if self.task=='CH':
            return torch.cat((x[...,:-1],x[...,-1:]*0),-1),x[...,-1],torch.ones_like(x[...,0])
        return x,None,None

    def unpack(self,v):
        m,noise,F,B=torch.split(v,(1,1,self.r,self.l),-1)
        if self.method=='S':
            B=B*0
        return m,.05+torch.nn.functional.softplus(noise),F.tanh()/math.sqrt(self.r),B.tanh()/math.sqrt(self.l)

    def rows(self,x,q):
        x,z,mask=self.split_driver(x)
        t=self.lift(x)+self.pos(x[...,:2])
        a=self.pool(self.slots.expand(len(x),-1,-1),t,t,need_weights=False)[0]
        a=a+self.mix(a)
        key=self.pos(q)
        response=self.read(key,a,a,need_weights=False)[0]
        features=key+response+a.mean(1,keepdim=True)
        m,n,F,B=self.unpack(self.head(features).reshape(len(x),-1,self.r+self.l+2))
        external=None
        if z is not None:
            u,e,A,D=self.unpack(self.instrument(t+a.mean(1,keepdim=True)))
            inv=mask.unsqueeze(-1)/e
            external=(A*inv,D*inv,(z.unsqueeze(-1)-u)*inv)
        return m,n,F,B,external

    def moments(self,x,q,ctx=None):
        N=len(x)
        m,n,p,b,ob=self.rows(x,q)
        pieces=[]
        if ctx is not None and self.method!='I' and ctx['x'].size(1):
            s=ctx['x'].size(1)
            grouped=all(ctx[k].stride(0)==0 for k in ('x','q','y')) and N>1
            take=lambda k:ctx[k][:1] if grouped else ctx[k]
            source=take('x')
            M,E,A,D,aux=self.rows(source.flatten(0,1),take('q').flatten(0,1))
            sy=take('y').reshape(len(A),-1,1)
            src=[A/E,D/E,(sy-M)/E]
            if aux is not None:
                src=[torch.cat([a,c],1) for a,c in zip(src,aux)]
            pieces=[a.reshape(len(source),s,*a.shape[1:]).expand(N,-1,-1,-1) for a in src]
        if ob is None:
            ob=(p[:,:0],b[:,:0],m[:,:0])
        if pieces:
            F,B,y=[torch.cat((a,torch.nn.functional.pad(c,(0,0,0,a.size(2)-c.size(1))).unsqueeze(1)),1)
                   for a,c in zip(pieces,ob)]
        else:
            F,B,y=[a.unsqueeze(1) for a in ob]
        # Keep all covariance algebra outside AMP. Do not whiten twice.
        with torch.autocast(x.device.type,enabled=False):
            mu,v_local,v_shared=posterior(*(a.float() for a in (F,B,y,p,b)))
        return tuple(z.reshape(N,-1,self.dout) for z in
                     (m.squeeze(-1)+mu,v_local,v_shared,n.squeeze(-1).square()))

    def forward(self,x,q,ctx=None):
        return self.moments(x,q,ctx)[0]

    def loss(self,x,q,ctx,y):
        pred,v1,v2,noise=self.moments(x,q,ctx)
        err=(pred-y).square()
        v=(v1+v2+noise).clamp_min(1e-5)
        return (err+.1*(err/v+v.log())).mean()


def create(method,task,din,dout,width):
    if method in ('P','I','S'):
        return ResponseOperator(din,dout,width,method,task)
    from baselines import build_baseline
    return build_baseline(method,din,dout,width)
