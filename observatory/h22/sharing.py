"""Conditional sharing based on the response of training laws to common disturbances.

Estimate transferable directions of propagation at training time. At
inference infer a distribution over them from the observed trace alone.
Changing this latent distribution changes both the nonlinear interaction
between channels and the linear operator used at the receiver.
"""
import torch
from torch import nn
from . import sector as S,balance as V,accord as A,bank as B,relay as K,reveals as R
from ..h15.source import norm,rms
from ..h15 import operator

RULES=("Sharing","SmoothShare","TurnShare","FixedShare","LiftShare","OnlyTrace",
       "Confuse","OneFamily","FineShare","CoarseShare","MuteShare","ColdShare",
       "TiedShare","OnlyDepth","OnlyReceiver","NoDepthShare","BlindShare","PaceShare")

def normalize(a):
    flat=a.flatten(1)
    return flat/flat.norm(dim=1,keepdim=True).clamp_min(1.e-10)

def cosine(features):
    v=normalize(features)
    return v@v.T

def detector(f,dev):
    # Filter returns the transfer function of a regularized linear
    # system relative to the 75 observables. Remove the intercept from
    # the harmonic and nested-scale maps.
    directions=K.apertures(dev)
    h=f[:,:-1].reshape(10,75,5,100)[:,:,1:]
    q=h-h.mean(-1,keepdim=True)
    re=(q[:,:,0]-q[:,:,2])[:,:,directions]
    im=(q[:,:,3]-q[:,:,1])[:,:,directions]
    # The two halves of this real block are the in-phase and quadrature
    # responses at all receivers along the same four normal sections.
    wave=torch.stack([re,im],4).flatten(2)
    nested,ring=K.regions(dev)
    avg=h@nested
    change=avg[:,:,:,1:]-h@ring[:,:4]
    heat=torch.stack((change[:,:,:-1],change[:,:,1:]),-1).flatten(2)
    return wave,heat

def gram(c,fit,dense):
    # Mean squared agreement over common disturbances with second
    # moment c. For complete laws add angular agreement between the
    # signed responses at every range and across adjacent scales.
    root=torch.linalg.cholesky(c).T
    intercept=fit[:,-1:]
    e=root@fit[:,:-1]
    mean=e.mean(-1,keepdim=True)
    texture=e-mean
    t=.43*cosine(mean)+.52*cosine(texture)+.05*cosine(intercept)
    wave,heat=detector(dense,c.device)
    p=.5*(cosine(root@wave)+cosine(root@heat))
    # Endpoint only sources have zero extension into dense space,
    # followed by a unit normalization.
    s=t.clone()
    s[6:,6:]+=p
    scale=s.diagonal().clamp_min(1.e-8).sqrt()
    return t,s/scale[:,None]/scale[None],p

@torch.no_grad()
def channel(data,kind):
    factors=[]
    cov=[]
    for i,(x,y) in enumerate(data["fit"]):
        # Equal number of deterministic rows from selected training sets.
        j=torch.arange(min(len(x),6144),device=x.device)
        j=j*(len(x))//len(j)
        z,s=norm(x[j].double())
        a=y[j].double()/s
        level=rms(a)+.19*rms(z[:,:8]-z[:,8:16])+.006
        t=a if i<6 else data["aux"][i][j].double()/s
        factors.append(A.reference(z,(t/level).clamp(-6.,6.)))
        cov.append(z.T@z/len(z))
    full=torch.stack(factors[6:])
    centre=torch.cat([torch.stack(factors[:6]),full[:,:,B.CENTER]])
    C=torch.stack(cov).mean(0)+.005*torch.eye(75,device=full.device,dtype=full.dtype)
    t,v,p=gram(C,centre,full)
    if kind=="OnlyReceiver":v=t
    if kind=="OnlyDepth":
        v=torch.zeros_like(v)
        v[6:,6:]=p
    if kind=="Confuse":v=v.roll(5,0).roll(5,1)
    if kind=="OnlyTrace":v=torch.eye(16,device=v.device,dtype=v.dtype)
    if kind=="OneFamily":v=torch.ones_like(v)
    if kind=="SmoothShare":v=v.abs()
    if not torch.isfinite(v).all():raise ValueError("similarity")
    return v.float()

def score(info,cold=False):
    return ((info[:,20:36]+.51*info[:,36:])*(3.5 if cold else 1.75)).softmax(-1)

def pilot(a,model):
    # One global coordinate system across laws. Signed cosines reduce
    # the mass of oppositely responding training laws.
    return a@model

def hidden(layer,x,gate):
    g=layer.n(x)
    u,v=layer.s(g).chunk(2,2)
    shared=torch.cat([layer.c(g[:,:8].mean(1,keepdim=True)).expand(-1,8,-1),
                      layer.c(g[:,8:].mean(1,keepdim=True)).expand(-1,4,-1)],1)
    w=nn.functional.silu(v+shared)*u
    return x+layer.o(S.lifted(w,gate))

class Share(S.Model):
    def __init__(self,mode,data,kind="Sharing",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        del self.map
        self.variant=kind
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        operator.register(self,dict(affinity=channel(data,kind)))
        self.adapt=nn.Sequential(nn.Linear(52+32,64),nn.SiLU(),nn.Linear(64,4*(depth+2)))
        self.adapt[-1].weight.data.mul_(.26)
        self.adapt[-1].bias.data.zero_()
        self.reference=nn.Parameter(torch.randn(16,4)*.46)
        self.intensity=nn.Parameter(torch.zeros(depth+2))

    def evidence(self,info):
        m=score(info,self.variant=="ColdShare")
        q=pilot(m,self.affinity)
        if self.variant=="BlindShare":q=q*0.;m=m*0.
        tag=(q*2.).softmax(1)
        p,a,b=self.routing(info)
        v=torch.cat([info,m,q],1)
        offsets=self.adapt(v).view(len(v),-1,4)
        if self.variant=="TiedShare":offsets=offsets.mean(1,keepdim=True).expand_as(offsets)
        if self.variant=="FixedShare":offsets=offsets*0.
        gain=(self.intensity.tanh()+1.)[None,:,None]
        path=(tag@self.reference)[:,None]
        if self.variant=="TurnShare":
            path=(q@self.reference)[:,None]*.41
        u=gain*(offsets+path)
        if self.variant=="LiftShare":u=u*1.85
        if self.variant=="MuteShare"or self.action=="mute":u=u*0.
        l=S.split_channel(2.*a.log()+u[:,0])
        g=2.*S.split_channel(u[:,1:-1],.024)
        out=S.split_channel(2.*b.log()+u[:,-1])
        if self.variant=="NoDepthShare":g=1.+g*0.
        return p,l,g,out,q

    def read(self,z):
        x,info,rate=self.coordinates(z)
        p,a,g,b,q=self.evidence(info)
        h=S.lifted(x,2.*a)
        for i,layer in enumerate(self.layers):
            h=hidden(layer,h,g[:,i])
        v=self.out(V.lift(h,b))
        signed=v.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        return ((1.-p)*signed[:,:8].mean(1)+p*signed[:,8:].mean(1))*rate

def objective(m,z,y,n):
    f=m.read(z)
    rate=rms(z[:,:8]-z[:,8:16])
    a=f[:,m.central]
    t=y[:,:16]
    pred=f[-n:].reshape(n,5,100)
    true=y[-n:,16:516].reshape_as(pred)
    e=R.joint_error(a,t,rate)+.29*R.joint_error(pred,true,rate[-n:,None])
    e=e+.0725*R.joint_error(pred[:,2:]-pred[:,1:-1],true[:,2:]-true[:,1:-1],rate[-n:,None])
    if m.variant in ("FineShare","CoarseShare"):
        def band(x):
            l=x.mean(-1,keepdim=True)
            return (x-l) if m.variant=="FineShare"else l
        e=e+.19*R.joint_error(band(a),band(t),rate)
    if m.variant=="PaceShare":
        # Emphasize the short-step scale where the contrast is low.
        e=e+.27*(rms(a-t)/(.44*rms(t)+.2*rate+.006)).mean()
    return e
