"""Learn the directional derivative of the posterior field loss.

The gradient of expected Euclidean distance at zero is the negative
conditional mean direction, up to an atom at zero. Fit the direction of
the entire field in orthogonal spatial bands. Also fit how quickly
evidence for a step disappears as its amplitude grows. No dynamics class
or extra measurement enters either estimate.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C,orbit as O
from escape30 import innovation as V,response as E


def orthogonal():
    a=np.arange(4)
    phi=np.cos(np.pi/4*a[:,None]*(a[None]+.5))
    phi=phi/np.linalg.norm(phi,axis=1,keepdims=True)
    op=np.kron(phi,phi)
    freqs=(a[:,None]**2+a[None]**2).ravel()
    which=np.searchsorted([0,2,6],freqs)
    mask=np.eye(4)[which]
    assert np.all(mask.sum(0)>0)
    assert np.max(np.abs(op@op.T-np.eye(16)))<2.e-14
    return torch.from_numpy(op).float(),torch.from_numpy(mask).float()


def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-6)


def bandwise(y,op,mask):
    z=y@op.T
    return (z[:,None]*mask.T[None])@op


def norm(y):
    return y.square().sum(-1,keepdim=True).clamp_min(1.e-20).sqrt()


class Propagate(nn.Module):
    """Apply a single inferred oscillatory evolution at several travel distances."""
    def __init__(self,dim,style):
        super().__init__()
        self.style=style
        self.init=nn.Linear(336,256,bias=False)
        self.control=nn.Linear(dim,128*4)
        self.readout=nn.Linear(256,16,bias=False)
        self.register_buffer("distance",torch.arange(1,11).float()[:,None])

    def forward(self,h,z):
        # Each mode advances through the strip with the same generator.
        # A positive scalar lapse can stretch or compress physical depth.
        a,b=self.init(z).chunk(2,-1)
        f,g,d,l=self.control(h).chunk(4,-1)
        # Avoid one explicit FFT or matrix exponential per example.
        loc=self.distance
        if self.style=="Frozen":loc=loc*0.+1.
        t=loc*(1.+.42*l.tanh().unsqueeze(-2)*((loc-5.5)/5.5))
        if self.style=="Uniform":t=loc
        w=2.75*f.tanh().unsqueeze(-2)*t
        if self.style=="Static":w=w*0.
        shift=(.13*d.tanh().unsqueeze(-2)*(t-5.)).exp()
        c,s=w.cos(),w.sin()
        a,b=(a*g.sigmoid()).unsqueeze(-2),(b*g.sigmoid()).unsqueeze(-2)
        q=torch.cat(
            [(a*c-b*s)*shift,(b*c+a*s)*shift],-1)
        return self.readout(q).transpose(-1,-2).flatten(-2)


class Reader(nn.Module):
    def __init__(self,mode,key,data):
        super().__init__()
        self.key=key
        self.scheme="Regular"
        ends,lev,lift,white=V.stats(mode,data)
        op,bands=orthogonal()
        for k,v in dict(ends=ends,level=lev,lift=lift,white=white,op=op,
                        bands=bands,pairs=torch.triu_indices(8,8,1)).items():
            self.register_buffer(k,v)
        for k,r in E.tables(mode).items():
            if k not in ("edge","station"):
                self.register_buffer(k,torch.as_tensor(r).long() if k=='core' else torch.as_tensor(r))
        d=384 if key in ("Compact","Fast") else 512
        self.mlp=nn.Sequential(nn.Linear(432,d),C.Unit(d),C.Unit(d),C.Unit(d),
                               *( [C.Unit(d)]if d==512 else []),nn.LayerNorm(d))
        self.direct=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,160))
        self.section=Propagate(d,key)
        self.align=nn.Linear(d,16*2+4)
        self.atoms=nn.Sequential(nn.Linear(d,256),nn.SiLU(),nn.Linear(256,8*16))
        self.probe=nn.Sequential(nn.Linear(d+48,192),nn.SiLU(),nn.Linear(192,6))

    def encode(self,x):
        lev,inc,r,size=V.normalize(x,self.ends,self.level,self.lift)
        # Set one orientation to be the acquisition frame. Offer reflection
        # as a competing interpretation rather than assuming reciprocity.
        slow=((.19-r)*15.).sigmoid()
        contrast=lev[:,:,0:2].mean(2,keepdim=True)-lev[:,:,2:4].mean(2,keepdim=True)
        if self.key=="Invariance":
            sign=1.-2.*self.flip*slow[:,None]
        else:
            sign=1.-2.*self.flip*slow[:,None]*torch.sigmoid((contrast.abs()-.41)*5.)
        if self.key=="NoLevel":lev=lev*0.
        if self.key=="NoMotion":inc=inc*0.
        z=torch.cat((lev,inc),2)*sign
        a=z@self.white
        aux=torch.cat([r,slow,r.clamp_min(1.e-8).log().clamp(-9.,2.)*.48,r.sqrt()],1)
        flag=self.flip.expand(len(z),-1,-1)
        if self.key=="Invariance":flag=flag*0.
        # Additional horizontal and cross-profile cues are scale free.
        more=torch.cat((aux[:,None].expand(-1,4,-1),flag,contrast*sign,
                    E.root(lev),E.root(inc),E.root(a),
                    (lev*inc).mean(-1,keepdim=True),E.root(inc[:,:,40:56]),
                    E.root(lev[:,:,:16])),2)
        both=torch.cat((z,a),2)
        features=torch.cat([both,self.mask.expand(len(z),-1,-1),more],2)
        return features,both,sign.expand(len(x),-1,-1),size*r*40.

    def evaluate(self,x):
        u,z,sg,r=self.encode(x)
        h=self.mlp(u)
        gain=sg*r[:,None]
        block=self.section(h,z) if self.key not in ("NoTravel","Fast") else 0.
        raw=self.direct(h) if self.key!="Exact" else 0.
        v=(raw+.45*block).gather(2,self.undo[None].expand(len(x),-1,-1))*sg
        past=v.mean(1)
        local=past.index_select(1,self.core)
        q=self.align(h)
        canonical=self.inner[None].expand(len(x),-1,-1)
        a=q[:,:,:16].gather(2,canonical)*sg
        b=q[:,:,16:32].gather(2,canonical)*sg
        g=a.mean(1)
        # The second field learns an extrapolated direction at a
        # positive radius. The four coordinates can shrink separately.
        direction=bandwise(g,self.op,self.bands)
        delta=bandwise(b.mean(1),self.op,self.bands)
        amp=(q[:,:,32:].mean(1)*.82-1.).clamp(-5.,2.5).exp()
        base=bandwise(local,self.op,self.bands)
        step=(direction+.36*delta)*amp[:,:,None]
        move=step.sum(1)
        if self.key=="NoBands":move=(g+.36*b.mean(1))*amp.mean(1,keepdim=True)
        if self.key in ("Free","Fast"):move=local*0.
        field=(local+.34*move) if self.key!="Radial" else move
        center=field*r
        strip=(past*r).index_copy(1,self.core,center)
        views=v*r[:,None]
        m=center.detach()
        cloud=self.atoms(h.detach()).reshape(len(x),4,8,16)
        cloud=cloud.gather(3,canonical[:,:,None].expand(-1,-1,8,-1))
        atom=(cloud*gain[:,:,None]).mean(1)+m[:,None]
        context=torch.cat([h.detach().mean(1),g.detach(),field.detach(),
                          local.detach().abs()],1)
        aux=self.probe(context)
        return strip,aux,views,atom,r,g,b.mean(1),local,base

    def forward(self,x):
        p,q,v,z,r,g,b,t,_=self.evaluate(x)
        if not self.training:return p,q
        return p,torch.cat([q,v.flatten(1),z.flatten(1),r,g,b,t],1)

    def forecast(self,x):
        p,q,v,z,*_=self.evaluate(x)
        return p/40.,q,z/40.,v.index_select(2,self.core)/40.

    def directional(self,x):
        _,_,_,_,r,g,b,t,_=self.evaluate(x)
        return g,b,t,r/40.


def objective(p,y,q,net):
    ref=y.index_select(1,net.core)
    pred=p.index_select(1,net.core)
    v=q[:,6:646].reshape(-1,4,160)
    z=q[:,646:774].reshape(-1,8,16)
    r=q[:,774:775].clamp_min(1.e-7)
    g,b,base=q[:,775:].chunk(3,1)
    # Predict two subgradients of field risk, once at zero and once
    # after taking a stationary half step in the learned direction.
    truth=unit(ref/r)
    after=unit(ref/r-.62*unit(g.detach()))
    moment=((g-truth).square()+.6*(b-after).square()).sum(1)
    # Bound the influence of a single nearly invisible wavefront.
    e=(pred-ref)/r
    l=(p-y)/r
    m=(base-ref/r)
    point=E.root(e,.000004)+.24*E.root(l,.00002)+.19*E.root(m,.000004)
    mag=E.root(y).reshape(-1,4).mean(1,keepdim=True)
    w=(mag+.02).rsqrt().clamp(.15,4.)
    risk=E.root(pred-ref,.000009)+.31*E.root(p-y,.00005)
    shape=E.root(v-y[:,None],.0001).mean()
    scatter=E.energy(z/r[:,None],ref/r,net.pairs)
    stat=O.loss(p,y,q[:,:646],net)
    angle=.0 if net.key=="NoDirection" else .28
    pairing=.0 if net.key=="NoPair" else .155
    match=.45 if net.key=="Weak" else .93
    return (match*point.mean()+angle*moment.mean()+.23*scatter.mean()+
            .47*(w*risk.reshape(-1,4)).mean()+.069*shape+pairing*stat+
            (.12 if net.key=="NoPair" else .0)*C.objective(p,y,q[:,:6],net,pair=False))


def build(mode,key,data):
    return Reader(mode,key,data),objective
