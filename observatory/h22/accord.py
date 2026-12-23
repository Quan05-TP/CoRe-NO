"""Which dynamics should update the same readout?

Compute predicted SIGNED local responses, then align physically distinct
families through those predictions on common inputs. Full-field responses
determine whether sharing is warranted at each time and length scale.
"""
import numpy as np
import torch
from torch import nn
from ..h15 import operator
from ..h15.source import norm,rms
from . import sector as S,balance as V,relay as K,bank as B,reveals as R

RULES=("Accord","BlindAccord","Disagree","Discord","SourceOnly","RawAccord",
        "NoLevelAccord","SignedAccord","SharedAccord","SplitAccord","PriorAccord",
        "AnchoredAccord","OnlyAccord","ScalarAccord")

def projections(dev):
    # Two orthogonal projections of the center. For the whole interval,
    # the five global means and all spatial details are complements.
    identity=torch.eye(16,device=dev,dtype=torch.float64)
    U=identity[:,:1]*0.+1./4.
    G=U@U.T
    return G,identity-G

def signature(y):
    # Signed center change and its variation. The remaining coordinates
    # use fixed linear time and space filters, NO on-query response scale.
    p,q=projections(y.device)
    c=y[:,B.CENTER]
    m=c@p
    d=c@q
    v=y.view(len(y),5,100)[:,1:]
    low=v.mean(2,keepdim=True)
    t=v-low
    eye=K.apertures(y.device)
    q1=t[:,0]-t[:,2]
    q2=t[:,3]-t[:,1]
    harmonics=.5*torch.stack([q1[:,eye[:,[0,4]]],q2[:,eye[:,[0,4]]]],1).flatten(1)
    roi,rings=K.regions(y.device)
    flux=((v@roi)[:,:,1:]-(v@rings)[:,:,:4]).flatten(1)
    return torch.cat([m,d,harmonics,flux],1)

def reference(z,y,l2=.014):
    # Include the intercept since many unknown waves have a positive
    # mean. No source-specific constants are supplied in physical units.
    X=torch.cat((z,torch.ones_like(z[:,:1])),1)
    d=X.shape[1]
    cov=X.T@X/len(X)
    cross=X.T@y/len(X)
    ridge=torch.eye(d,device=X.device,dtype=X.dtype)*l2
    return torch.linalg.solve(cov+ridge,cross)

@torch.no_grad()
def operators(data,kind):
    # Limit transient allocations by stratified fit-fold sampling. The
    # prior computation is charged against the training time.
    fields=[]
    for i in range(6,16):
        x=data["fit"][i][0]
        h=min(6144,len(x))
        idx=(torch.arange(h,device=x.device)*len(x))//h
        z,s=norm(x[idx].double())
        d=data["aux"][i][idx].double()/s
        u=signature(d)
        scale=rms(d[:,B.CENTER])+.19*rms(z[:,:8]-z[:,8:16])+.006
        v=(u/scale).clamp(-6.,6.)
        fields.append(reference(z,v))
    F=torch.stack(fields)
    if kind=="Discord":
        gen=np.random.default_rng(446854)
        # Same size and energy, invalid cross-family sign and phase.
        flip=torch.as_tensor(gen.choice([-1.,1.],size=(10,1,112)),device=F.device)
        F=F*flip
    return F.transpose(0,1).flatten(1).float().contiguous()

def rels(q,w):
    # For each candidate projection q and positive source weights w,
    # compute coherence with the other sources with no self term.
    # Effective support 1 leaves zero innovation. Keep mass separate.
    v=q/(.035+rms(q))
    f=v*w[:,:,None]
    g=f.sum(1,keepdim=True)-f
    # Opposite signs subtract even if the competing scales differ.
    size=g.square().mean(2)
    own=v.square().mean(2)
    dot=(v*g).mean(2)
    relation=dot/(.0035+size*own).sqrt()
    return relation

def representation(q,w):
    a,b,c,d=torch.split(q,(16,16,64,16),dim=2)
    # Weighting by the reference likelihood means weakly supported
    # transfers can be discarded. All 4 bands use identical observations.
    signs=torch.stack([rels(i,w)for i in (a,b,c,d)],1)
    amp=torch.stack([rms(i).squeeze(-1)for i in (a,b,c,d)],1)
    return signs,.22*(amp+.001).log()

class Accord(S.Model):
    def __init__(self,mode,data,kind="Accord",h=112,k=24,depth=3):
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        if kind not in RULES:raise ValueError(kind)
        self.variant=kind
        del self.map
        operator.register(self,dict(transfer=operators(data,kind)))
        self.out=nn.Linear(h*4,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        # One simplex per scale and a separate control on the readout.
        self.distribution=nn.Sequential(nn.Linear(52+80,96),nn.SiLU(),nn.Linear(96,40))
        self.distribution[-1].weight.data.mul_(.15)
        self.distribution[-1].bias.data.zero_()
        self.bank=nn.Parameter(torch.randn(10,4)*.58)
        self.band=nn.Parameter(torch.zeros(4))
        self.credibility=nn.Sequential(nn.Linear(52+80,64),nn.SiLU(),nn.Linear(64,8))
        self.credibility[-1].weight.data.mul_(.1)
        self.credibility[-1].bias.data.zero_()

    def weights(self,z,info):
        features=torch.cat((z,torch.ones_like(z[:,:1])),1)
        v=(features@self.transfer).view(len(z),10,112)
        base=info[:,26:36]+.5*info[:,42:52]
        prior=(1.63*base).softmax(1)
        sign,level=representation(v,prior)
        if self.variant=="NoLevelAccord":level=level*0.
        if self.variant=="ScalarAccord":sign=sign[:,:1].expand_as(sign);level=level[:,:1].expand_as(level)
        if self.variant=="SourceOnly":sign=sign*0.;level=level*0.
        if self.variant=="PriorAccord":sign=sign.roll(4,2);level=level.roll(4,2)
        if self.variant=="RawAccord":sign=sign.abs()
        if self.variant=="Disagree":sign=-sign
        u=torch.cat((info,sign.flatten(1),level.flatten(1)),1)
        residual=self.distribution(u).view(len(z),4,10)
        strength=(self.band.tanh()+1.)[None,:,None]
        logits=base[:,None]*1.63+strength*sign+residual
        q=logits.softmax(2)
        features=self.bank.softmax(-1)
        v=q@features
        controls=self.credibility(u).view(len(z),2,4)
        alpha=torch.sigmoid(controls[:,0]+.36*controls[:,1]-.25)
        if self.variant=="OnlyAccord":alpha=alpha*0.+1.
        if self.variant=="BlindAccord"or self.action=="mute":alpha=alpha*0.
        if self.variant=="SharedAccord":v=v.mean(1,keepdim=True).expand_as(v)
        return v,alpha,q,sign,controls[:,1]

    def stages(self,z):
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        v,alpha,q,sign,c=self.weights(z,info)
        # Signed confidence communicates through the convex readout gates
        # even when no extrapolation in scale is permitted.
        s=b.square()
        # The four routes use one matrix of channel factors. Every
        # scale is a separate normalized mixture over that same basis.
        mix=s[:,None]+alpha[:,:,None]*(v-s[:,None])
        mix=mix.clamp_min(.0001).sqrt()
        h=S.lifted(x,2.*a)
        for layer in self.layers:
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        # Avoid 4 full fields. Centered detail and mean adjustments
        # need 5 spatial means and 16 endpoint coefficients only.
        mat=self.out.weight.view(5,100,4*self.h)
        low=mat.mean(1)
        detail=mat[4].index_select(0,self.central-400)
        if self.variant=="SignedAccord":mix=mix*torch.exp(.28*c.tanh())[:,:,None]
        # Route 2 for all fine dynamics, 3 for averages, 0 and 1
        # for the core's mean and detail. Overwrite the core after
        # coarse-field interpolation. This also changes the area mean.
        value=self.out(V.lift(h,mix[:,2]))
        offset=V.lift(h,mix[:,3]-mix[:,2])@low.T
        f=value.view(len(z),self.g,5,100)+offset[:,:,:,None]
        f=f.flatten(2)
        dx=V.lift(h,mix[:,0]-mix[:,2])@detail.T
        dy=V.lift(h,mix[:,1]-mix[:,2])@detail.T
        core=value[:,:,self.central]+dy+(dx-dy).mean(-1,keepdim=True)
        signed=f.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        raw=(1.-p)*signed[:,:8].mean(1)+p*signed[:,8:].mean(1)
        index=self.order[:,self.central]-400
        idx=(index//10-3)*4+index%10-3
        fixed=core.gather(2,idx.expand(len(z),-1,-1))*self.sign[None,:,None]
        y=(1.-p)*fixed[:,:8].mean(1)+p*fixed[:,8:].mean(1)
        return raw.scatter(1,self.central.expand(len(z),-1),y)*rate,q,sign,c
    def read(self,z):return self.stages(z)[0]

def objective(m,z,y,n):
    f,q,sign,c=m.stages(z)
    rate=rms(z[:,:8]-z[:,8:16])
    a=f[:,m.central]
    t=y[:,:16]
    e=R.joint_error(a,t,rate)
    pred=f[-n:].reshape(n,5,100)
    true=y[-n:,16:516].reshape_as(pred)
    e=e+.29*R.joint_error(pred,true,rate[-n:,None])
    e=e+.0725*R.joint_error(pred[:,2:]-pred[:,1:-1],true[:,2:]-true[:,1:-1],rate[-n:,None])
    if m.variant=="SplitAccord":
        e=e+.16*R.joint_error(a-a.mean(1,keepdim=True),t-t.mean(1,keepdim=True),rate)
    return e
