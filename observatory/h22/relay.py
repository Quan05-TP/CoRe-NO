"""Pull back propagation between distant receivers into observable directions.

For each fit population, estimate ridge-transfer operators from exterior
contrasts to signed interior harmonics. A quadratic form in exterior
space measures oriented phase propagation or scale transport under this
linear predictor. Its covariance-metric gradient is another exterior
trace. The learned reader uses those directions and the original readings.
"""
import numpy as np
import torch
from torch import nn
from ..h15.source import norm,rms
from ..h15 import operator
from . import bank,balance as V,sector as S,reveals as R

RULES=("Relay","OnlyPhase","OnlyScale","MuteRelay","FalseRelay","NoDepth","FlatRelay",
       "NoMetric","NoLevel","LagRelay",
       "EnergyRelay","LateRelay","Crest","DetailRelay","SameScale")

def apertures(device):
    # Four normal sections with equal tangential coordinates at every depth.
    grid=np.arange(100).reshape(10,10)
    pos=np.stack([grid[3:7,:5],grid[3:7,::-1][:,:5],grid.T[3:7,:5],grid.T[3:7,::-1][:,:5]])
    return torch.tensor(pos.reshape(16,5),device=device)

def regions(device):
    # Four nested squares plus the last central pair. Every projection is
    # a physical average. Coarse scale gain and redistribution are distinct.
    i,j=np.indices((10,10))
    rad=np.minimum.reduce((i,9-i,j,9-j)).ravel()
    a=np.array([rad>=k for k in range(5)]).T.astype(float)
    m=a/a.sum(0)
    ring=np.eye(5)[rad]
    return (torch.tensor(m,device=device),torch.tensor(ring/ring.sum(0),device=device))

def product(a,b):
    n=a.shape[0]
    return a.reshape(n,-1)@b.reshape(n,-1).T

def operators(L,rule):
    # L is the response map's cross moment, [75,5,100].
    # The left axis is indexed by the actual 75 physical observations.
    dev=L.device
    v=L[:,1:]
    if rule=="FalseRelay":
        # Break spatial receiver correspondence between depths and scramble
        # nested coordinates, keeping endpoint supervision unchanged.
        idx=np.random.default_rng(262707).permutation(100)
        v=v[:,:,torch.as_tensor(idx,device=dev)]
    rays=apertures(dev)
    unit=v.mean(2,keepdim=True)
    w=v-unit
    if rule=="NoLevel":w=v
    q=w[:,:,rays]
    re=(q[:,0]-q[:,2])*.5
    im=(q[:,3]-q[:,1])*.5
    # Inputs at layers 1,2 and outputs at layers 4,5 on the same ray.
    def pair(re,im):
        a,b=re[:,:,:2],im[:,:,:2]
        c,d=re[:,:,3:],im[:,:,3:]
        if rule=="NoDepth":c,d=a,b
        lag=product(a,d)-product(b,c)
        same=product(a,c)+product(b,d)
        energy=product(c,c)+product(d,d)
        return same,lag,energy
    same,lag,energy=pair(re,im)
    nested,ring=regions(dev)
    # The first temporal difference and its signed quadrature transform
    # on the adjacent scales. Subtract exterior-profile drift.
    n=v@nested
    b=v@ring
    link=(n[:,:,1:]-b[:,:,:4])
    a=n[:,:,:4]
    if rule=="SameScale":link=b[:,:,:4]
    grow=product(a[:,:-1],link[:,1:])-product(a[:,1:],link[:,:-1])
    flux=product(a,link)
    if rule=="NoDepth":lag=energy
    if rule=="EnergyRelay":
        return [energy,product(re,re),product(a,a),product(link,link)]
    if rule=="LagRelay":
        return [lag,product(re,im),grow,product(link[:,:-1],link[:,1:])]
    if rule=="LateRelay":
        end=w[:,-1,bank.CENTER-400]
        return [product(end,end),product(n[:,-1],n[:,-1]),grow,flux]
    return [same,lag,grow,flux]

def filters(C,J,rule):
    # J = E[z^T y]. a supplied trace z has linear prediction z C^-1 J.
    # The derivative of its quadratic contrast, returned as a row in the
    # C^-1 metric, is z C^-1 (T+T^T). Normalize to unit average variance.
    dev=C.device
    A=torch.stack(operators(J.view(75,5,100),rule))
    T=.5*(A+A.mT)
    H=torch.eye(75,dtype=C.dtype,device=dev)-1./75.
    W=torch.linalg.solve(C,T)@H
    if rule=="NoMetric":W=torch.linalg.solve(C,W.mT).mT@H
    W=H@W
    d=((W*(C@W)).sum((1,2))/75.).clamp_min(1.e-25).sqrt()
    return W/d[:,None,None]

@torch.no_grad()
def construct(fit,aux,rule,l2=.019):
    maps=[]
    if sorted(aux)!=list(range(6,16))or len(fit)!=16:raise ValueError("dense")
    for j in sorted(aux):
        x,y=fit[j]
        v=aux[j]
        if v.shape!=(len(x),500):raise ValueError(j)
        # Float64 reductions in chunks bound transient memory. Normalize the
        # entire response by one rate, never separately by phase or depth.
        dev=x.device
        C=torch.zeros((75,75),device=dev,dtype=torch.float64)
        J=torch.zeros((75,500),device=dev,dtype=torch.float64)
        for xx,yy in zip(x.split(4096),v.split(4096)):
            z,s=norm(xx.double())
            rate=rms(z[:,:8]-z[:,8:16])
            cy=yy.double()/s
            motion=rms(cy[:,bank.CENTER])
            t=cy/(motion+.24*rate+.007)
            C+=z.T@z
            J+=z.T@t.clamp(-6.,6.)
        C=C/len(x)+l2*torch.eye(75,device=dev,dtype=C.dtype)
        maps.append(filters(C,J/len(x),rule))
    K=torch.stack(maps)
    if not torch.isfinite(K).all():raise ValueError("kernel")
    return K.permute(2,0,1,3).reshape(75,-1).float().contiguous()

class Relay(S.Model):
    def __init__(self,mode,data,kind="Relay",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        self.variant=kind
        del self.map
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        K=construct(data["fit"],data["aux"],kind)
        operator.register(self,dict(direct=K,channels=torch.tensor([[1.,1.,0.,0.],[0.,0.,1.,1.]])[:,:,None]))
        self.project=nn.Linear(self.s*4,h,bias=False)
        self.project.weight.data.mul_(.36)
        self.model=nn.Sequential(nn.Linear(20+2*16+40,64),nn.SiLU(),nn.Linear(64,40))
        self.model[-1].weight.data.mul_(.15)
        self.model[-1].bias.data.zero_()
        self.steer=nn.Linear(40,h,bias=False)
        self.steer.weight.data.mul_(.25)
    def bridge(self,z,info):
        n=len(z)
        v=(z@self.direct).reshape(n,10,4,75)
        strength=rms(v)
        u=v/(strength+.025)
        s=(z[:,None,None,:]*u).mean(-1)
        if self.variant=="OnlyPhase"or self.action=="phase":s=s*self.channels[0,:,0]
        if self.variant=="OnlyScale"or self.action=="scale":s=s*self.channels[1,:,0]
        joined=torch.cat([info,s.flatten(1)],1)
        a=self.model(joined).view(n,10,4)
        score=info[:,26:36]+.55*info[:,42:52]
        if self.variant=="FlatRelay":score=score*0.
        q=(a+score[:,:,None]*1.65).softmax(1)
        v=(q[:,:,:,None]*u).sum(1)
        if self.variant=="OnlyPhase"or self.action=="phase":v=v*self.channels[0]
        if self.variant=="OnlyScale"or self.action=="scale":v=v*self.channels[1]
        # Feature and summary controls. All read the same input.
        x=(v@self.mat).view(n,4,self.g,self.s).transpose(1,2).flatten(2)
        c=(q*s).flatten(1)

        y=self.project(x)+self.steer(c)[:,None]
        if self.variant=="MuteRelay"or self.action=="mute":y=y*0.
        return y,q
    def decode_state(self,z):
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        k,q=self.bridge(z,info)
        h=S.lifted(x+k,2.*a)
        for layer in self.layers:
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        v=self.out(V.lift(h,b))
        signed=v.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        f=(1.-p)*signed[:,:8].mean(1)+p*signed[:,8:].mean(1)
        return f*rate,q
    def read(self,z):return self.decode_state(z)[0]

def objective(m,z,y,n):
    v=m.read(z)
    rate=rms(z[:,:8]-z[:,8:16])
    err=R.joint_error(v[:,m.central],y[:,:16],rate)
    a=v[-n:].view(n,5,100)
    t=y[-n:,16:516].reshape_as(a)
    score=err+.29*R.joint_error(a,t,rate[-n:,None])
    score=score+.0725*R.joint_error(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1],rate[-n:,None])
    if m.variant in ("Crest","DetailRelay"):
        A=v[:,m.central]
        T=y[:,:16]
        score=score+.27*R.joint_error(A-A.mean(-1,keepdim=True),T-T.mean(-1,keepdim=True),rate)
    if m.variant=="Crest":
        # Regression of signed quadratures. A global sign reversal is a
        # failure even if cross products or amplitudes are unchanged.
        def harmonic(q):
            w=q[:,1:]
            w=w-w.mean(2,keepdim=True)
            return torch.stack((w[:,0]-w[:,2],w[:,3]-w[:,1]),1)*.5
        score=score+.11*R.joint_error(harmonic(a),harmonic(t),rate[-n:,None])
    return score
