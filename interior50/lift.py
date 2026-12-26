"""Conditional transfer of signed changes via exterior contrasts.

Each orientation uses the same weights. The four-site exterior line
is registered with the four columns of the target patch. Lateral
and normal contrasts determine an even state. Multiplicative coupling
acts on signed channels without pooling away their propagation sign.
"""
from pathlib import Path
import sys,time
import torch
from torch import nn
from torch.nn import functional as F
from interval46 import baseline as B
from orbit48 import response as H
from . import runner as U

BASE="1f609a742fea1a90570e4db7bc4c92017e65b50844f6a947c0f6eed12a29a0d9"
PRIMARY="Lift"
REFIT=()
NAMES=(PRIMARY,"NoStencil","NoAgreement","NoCascade","LocalOnly","NoLinear","NoReadout","Folded","SignedTrunk","DeepWide")
REPLAYS=("Incoming","Remote","Guarded","Uniform")
WIDTH=192


class Layer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.mix=nn.Linear(d,d,bias=False)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.condition=nn.Sequential(nn.Linear(d*2,d),nn.LayerNorm(d),nn.SiLU())

    def forward(self,o,e,global_state):
        # Information about relative phase survives simultaneous reversal.
        z=self.mix(o)
        q=(z*o).asinh()
        c=self.condition(torch.cat((e,q),-1))
        mod=self.gate(torch.cat((c,global_state),-1)).tanh()
        return o+z*mod,e+c


class Lift(H.Reader):
    def __init__(self,p,k):
        assert p=="Cross"and k in NAMES
        super().__init__(p,"GroupDeep")
        del self.body,self.trunk
        self.kind=k
        d=WIDTH
        # Four sides, each with four near and two farther sites.
        # Twenty-five positions expand to 32 with orientation metadata.
        # 5 channels x 4 sides x (4 + 3 + 2 + 2 + 1) = 240.
        self.embed=nn.Linear(160+240,d,bias=False)
        self.anchor=nn.Linear(5*4,d,bias=False)
        self.state=nn.Sequential(nn.Linear(2*d+8,d),nn.LayerNorm(d),nn.SiLU())
        self.a=Layer(d)
        self.b=Layer(d)
        self.normal=nn.Linear(d,3*16,bias=False)
        self.free=nn.Linear(d,3*16,bias=False)
        self.conf=nn.Sequential(nn.Linear(d,96),nn.SiLU(),nn.Linear(96,3*16))
        self.price=B.block(2*d+9,128,12)

    def encode_views(self,b):
        v,bits=self.pack(b)
        edges=v.view(len(b),8,5,32)
        side=edges[:,:,:,:24].reshape(len(b),8,5,4,6)
        front=side[...,:4]
        back=side[...,4:]
        radial=front[...,1:3]-back
        transverse=torch.diff(front,dim=-1)
        laplace=torch.diff(transverse,dim=-1)
        stencil=torch.cat((front,transverse,laplace,radial,torch.diff(back,dim=-1)),-1)
        stencil=stencil.flatten(2)
        if self.kind=="NoStencil":stencil=stencil*0.
        o=self.embed(torch.cat((v,stencil),2))
        incoming=self.anchor(front[:,:,:,0].flatten(2))
        # Equal additions to all exterior readings disappear before this step.
        e=self.state(torch.cat([o.square().log1p(),(incoming*o).asinh(),bits],2))
        return o,incoming,e

    def paths(self,b):
        o,line,e=self.encode_views(b)
        def average(x):
            z=x.mean(1,True).expand_as(x)
            return z*0. if self.kind in ("NoAgreement","LocalOnly") else z
        u,h=self.a(o,e,average(e))
        z,t=self.b(u,h,average(h))
        if self.kind=="NoCascade":z=u+z*0.;t=h+t*0.
        wave=self.free(z).view(len(b),8,3,16)
        local=self.normal(line*(1.+t.tanh())).view_as(wave)
        if self.kind=="NoLinear":local=0.*local
        if self.kind=="LocalOnly":wave=0.*wave
        logits=self.conf(t).view_as(wave)
        if self.kind=="NoReadout"or self.mode=="Uniform":logits=logits*0.
        idx=self.back[None,:,None,:].expand_as(wave)
        weights=logits.gather(3,idx).softmax(1)
        remote=wave.gather(3,idx)
        near=local.gather(3,idx)
        left=(near*weights).sum(1)
        right=(remote*weights).sum(1)
        y=left+right
        cost=((remote+near-y[:,None]).square()*weights).sum(1).mean(2)
        a=torch.cat([cost,y.square().mean(2),(left*right).mean(2)],1).asinh()
        feat=torch.cat([t.mean(1),t.square().mean(1).log1p(),a],1)
        return y,left,right,self.price(feat.detach()).view(len(y),3,4)

    def dispatch(self,x):
        b,s=B.normalize(x)
        y,left,right,v=self.paths(b)
        odds,merit,risk,align=v.unbind(2)
        cost=F.softplus(risk)
        if self.mode=="Incoming":y=left
        if self.mode=="Remote":y=right
        if self.mode=="Guarded":y=y*(merit>.25*cost)[:,:,None]
        return y,s,odds,merit,cost,align.tanh()

    def estimate(self,x):return self.dispatch(x)[:2]

    def loss(self,v,_):
        u,s,q,r,b,d=self.dispatch(v[:,:75])
        y=v[:,75:].view(-1,3,16)/s
        def size(t):return (t.square().mean(-1)+1.e-5).sqrt()
        e,h=size(u-y),size(y)
        skill=(h-e.detach())/(h+e.detach())
        align=(u.detach()*y).mean(2)/(size(u.detach())*h)
        aux=F.binary_cross_entropy_with_logits(q,(e.detach()<h).float())
        aux=aux+F.smooth_l1_loss(r,skill)+F.smooth_l1_loss(b,F.relu(-skill))+F.mse_loss(d,align)
        return e.mean()+.045*aux


class Reference(H.Reader):
    def __init__(self,p,k):
        super().__init__(p,"GroupDeep")
        self.kind=k
        self.body=B.block(168,512,192)
        if k=="Folded":
            del self.trunk
            self.body=B.block(168,512,48)

    def estimate(self,x):
        b,s=B.normalize(x)
        v,bits=self.pack(b)
        z=torch.cat([v,bits],2)
        if self.kind!="DeepWide":z=torch.cat([z,torch.cat([-v,bits],2)])
        a=self.body(z)
        if self.kind!="DeepWide":
            pos,neg=a.chunk(2)
            a=.5*(pos-neg)
        a=a.reshape(len(b),8,3,-1)
        if self.kind!="Folded":a=a@self.trunk(self.center).T*.125
        return self.average(a[:,:,None])[:,0],s

    def loss(self,v,_):return B.Objective.loss(self,v,None)


def factory(p,k):
    return Reference(p,k)if k in ("Folded","SignedTrunk","DeepWide")else Lift(p,k)


def launch(home,code,slot):
    import fcntl
    U.pinned(home,code)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"base50{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=U.R.read(U.V.root(home,BASE)/f"complete{slot}.json")
        assert p["slot"]==slot and p["code"]==BASE
        U.run(home,code,slot,NAMES+REFIT,factory,BASE)


if __name__=="__main__":launch(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
