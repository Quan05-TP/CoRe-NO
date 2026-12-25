"""Infer travel constraints on complete exterior space-time cells.

There are two parallel rows on each flank. On a space-time cell of
four lateral sites, two depths and four frames, compute a local
structure tensor. Its level set in velocity coordinates describes all
motions consistent with the exterior gradients, including the aperture
ambiguity. Feed the tensor and the local motion fits to a cheap reader.
"""
import numpy as np
import torch
from torch import nn
from . import chain,gauge,losses
from inverse29.generators import grid

TYPES=("Travel","TravelBig","TravelOdd","TravelUnit","TravelTrim","TravelFree",
       "NoVector","NoMetric","NoJet","JetOnly","WrongJet","Disorder","TravelStep",
       "FlatJet","JetBig","JetPlain","TravelLinear","FlowJet","BothJet",
       "JetWide","JetFull","JetEven","NoCoupling","JetTime")
PILOT=("Travel","JetOnly","TravelBig","TravelUnit","NoVector","NoMetric",
       "WrongJet","NoJet","Disorder","TravelOdd","TravelTrim","JetBig",
       "JetPlain","TravelStep","FlowJet","BothJet","JetWide","JetFull",
       "JetEven","NoCoupling","JetTime","TravelLinear","TravelFree","FlatJet")


def derivative():
    loc={tuple(u):i for i,u in enumerate(grid(chain.MODE)[:75])}
    design=np.zeros((84,9,3))
    for i in range(9):
        for a,b,c in np.ndindex(2,2,2):
            j=loc[i%3-1.5+a,-6.5+b,i//3-3+c]
            design[j,i]=(np.asarray([a,b,c])-.5)*.5
    # The derivatives are exact on affine functions of cell position
    # and local time. Exclude the padded coordinates in the check.
    p=grid(chain.MODE)[:75].T@design[:75].reshape(75,-1)
    np.testing.assert_allclose(p,np.tile(np.eye(3),9))
    assert not design.sum(0).any()
    return torch.tensor(design.reshape(84,27),dtype=torch.float32)


def pooling():
    # Overall, local times and local positions, two different widths.
    z=np.arange(9).reshape(3,3)
    names=[z]+list(z)+list(z.T)
    names+=[z[:2,:2],z[:2,1:],z[1:,:2],z[1:,1:]]
    p=np.zeros((9,len(names)),dtype="f4")
    for n,a in enumerate(names):
        p[a.flatten(),n]=1./a.size
    return torch.tensor(p)


def constraints(h,pool,k):
    # Exact centered derivative, normalized jointly in all coordinates.
    x,y,t=h.reshape(*h.shape[:2],9,3).unbind(-1)
    if k=="WrongJet":y=-y
    if k=="Disorder":t=t.roll(4,-1)
    parts=torch.stack((x*x,y*y,t*t,x*y,x*t,y*t),2)
    gram=parts@pool
    denom=.0004+gram[:,:,:3].sum(2,keepdim=True)
    a,b,c,d,e,f=(gram/denom).unbind(2)
    if k=="JetEven":e=e.abs();f=f.abs()
    if k=="NoCoupling":d=d*0.
    # ||d_t + v*d_n + u*d_s||^2 + ridge*||velocity||^2.
    # Divide after pooling to avoid giving noisier cells equal leverage.
    lam=.017
    det=(a+lam)*(b+lam)-d*d
    u=(d*f-(b+lam)*e)/det.clamp_min(.0001)
    v=(d*e-(a+lam)*f)/det.clamp_min(.0001)
    power=-(e*u+f*v)/(.007+c)
    if k=="NoVector":u=u*0.;v=v*0.;power=power*0.
    metric=torch.stack([a,b,c,d,e,f],2)
    if k=="NoMetric":metric=metric*0.
    if k=="FlatJet":metric=metric[:,:,:,:1].expand_as(metric)
    cone=torch.stack([u,v,power,det*4.],2)
    amp=(denom[:,:,0].log()+3.)*.21
    r=torch.cat([metric*2.,cone,amp.unsqueeze(2)],2)
    return r.flatten(2)


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None):
        assert k in TYPES
        j=k in ("JetOnly","JetBig","JetPlain","JetWide","JetFull")
        cue="NoChain" if j else ("Chain" if k=="TravelStep" else "Cues")
        w=width or (512 if k in ("TravelBig","JetBig","JetWide","JetFull")else 384)
        super().__init__(cue,None,w)
        self.kind=k
        unit=k in ("TravelUnit","TravelOdd","TravelFree","JetWide")
        if unit:self.enc=gauge.Invariants("ClockOdd" if k=="TravelOdd"else "Clock",data)
        else:self.enc=chain.Lift(data,native=True)
        self.register_buffer("jet",derivative())
        self.register_buffer("pool",pooling())
        self.curve=k in ("BothJet","JetFull")
        size=242 if self.curve else 121
        # Match the extra projectors under the masked-input controls.
        self.field=nn.Linear(size,w,bias=False)
        if k=="FlowJet":
            self.post=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,w))
        if k=="TravelLinear":self.body=nn.Sequential(*self.body[1:])

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        k=self.kind
        v=self.read(f)
        frame=f[...,84:168]
        if self.cue:
            a,b=(frame@self.basis).chunk(2,-1)
            a=a.index_select(-1,self.pair)
            b=b.index_select(-1,self.pair)
            r,s=chain.cross(a,b)
            obs=torch.cat((r,s,.27*a),2).clamp(-3.,3.)
            v=v+self.extra(obs)*.6
        if self.curve:
            h=torch.cat([f[...,:84],frame],1)@self.jet
        else:
            h=(frame if k=="JetTime" else f[...,:84])@self.jet
        jets=constraints(h,self.pool,k)
        if self.curve:jets=torch.cat(jets.chunk(2,1),-1)
        if k in ("NoJet","JetPlain"):jets=jets*0.
        z=self.field(jets)
        if k=="FlowJet":z=z+self.post(z)*v
        v=v+.42*z
        h=self.body(v)
        c=self.out(h)
        if self.link:c=c+self.decode(a,r,s,h)
        parts=c.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        return parts.mean(1)*(40.*t),(40.*t,)


def loss(p,y,q,net):
    if net.kind in ("TravelTrim","TravelFree"):
        s=1./(.33+q[0])
        return losses.fit_loss(p*s,y*s,(torch.ones_like(s),),net)
    return losses.fit_loss(p,y,q,net)


def check():
    from . import source
    torch.manual_seed(3512140)
    torch.set_num_threads(1)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([v[:2].flatten(0,1) for v in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        net=Reader(k,bank,96)
        p,q=net(x)
        obj=loss(p,y,q,net)
        assert torch.isfinite(obj)
        obj.backward()
        assert all(r.grad is not None and torch.isfinite(r.grad).all()for r in net.parameters()),k
        with torch.no_grad():
            b=Reader(k,None,96)
            b.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(b(x[:1])[0],p[:1],atol=.0001,rtol=.0001)
    # Affine positive-going signal, then reverse velocity. Ridge keeps
    # the unresolved tangential component at its minimum-norm value.
    for speed in (-.67,1.,.15):
        g=torch.tensor(grid(chain.MODE)[:75])
        z=(g[:,1]-speed*g[:,2])@derivative()[:75]
        q=constraints(z[None,None],pooling(),"Travel").reshape(11,11)
        torch.testing.assert_close(q[6],torch.zeros(11))
        expect=speed/(1.+.017*(1.+speed*speed+.0004))
        torch.testing.assert_close(q[7],torch.full((11,),expect))
    print("checked",len(TYPES))
