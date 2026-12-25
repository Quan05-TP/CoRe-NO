"""Learn an interior response field from conditionally independent innovations.

All context coefficients and latent directions depend on 67 values.
Eight new exterior differences then enter through a learned lower
triangular whitening transform. A shared linear map transfers these
innovations, and one optional nonlinear term updates the response
when the propagation state itself changes. The small set of modes
covers space, time and the entire strip. The likelihood score of the
new readings and the realized conditional change are separate tests.
"""
import math
import torch
from torch import nn
from . import branch
from relay35 import chain,jets,dispersion as D,martingale as M
from reach33 import innovation as I
from continuum25 import channels as C
from inverse29.generators import grid


TYPES=("Aperture","ApertureSmall","ApertureWide","ApertureDirect","AperturePast",
       "ApertureNoFlow","ApertureNoLag","ApertureNoMoment","ApertureStatic",
       "ApertureNoScore","ApertureFree","ApertureOne","ApertureLinear",
       "ApertureNoMix","ApertureLocal","ApertureNoPhase","ApertureSkip",
       "ApertureSwap","ApertureReverse","ApertureRandom","ApertureAdd",
       "ApertureFast","ApertureRisk","ApertureBridge","ApertureMean")
PILOT=("Aperture","ApertureFree","ApertureDirect","ApertureLinear","AperturePast",
       "ApertureNoMix","ApertureSmall","ApertureWide","ApertureNoPhase","ApertureReverse",
       "ApertureNoMoment","ApertureNoScore","ApertureSwap","ApertureFast","ApertureRisk",
       "ApertureNoFlow","ApertureNoLag","ApertureBridge","ApertureMean")


def rays(nodes,frequency,kind):
    # Conditional complex amplitudes, global translation law. Phases
    # are tied for every location and extrapolated on one shared grid.
    v=nodes@frequency
    if kind=="ApertureNoPhase":v=v*0.
    return torch.cat((v.cos(),v.sin()),1)/math.sqrt(frequency.size(1))


def coordinates(k):
    g=torch.as_tensor(grid(chain.MODE),dtype=torch.float32)
    u=g[75:235].clone()
    if k=="ApertureSwap":
        order=torch.randperm(160,generator=torch.Generator().manual_seed(365734))
        u=u[order]
    if k=="ApertureReverse":u[:,2].neg_()
    if k=="ApertureLocal":u[:,1]=u[:,1].sign()*.5
    return u


def map_step(a,z,h):
    # a: modal response on a normalized innovation basis. z: realized
    # innovations. h: map from complex coefficients to the field.
    v=z.unsqueeze(-2)@a
    return v.squeeze(-2)@h.T


def explain(a,h,idx):
    # Under the working linear conditional model, E||J z||^2/16
    # before revealing z equals the sum of these eight importances.
    v=a@h.index_select(0,idx).T
    return v.square().mean(-1)


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,size=None):
        assert k in TYPES
        w=width or (512 if k=="ApertureWide"else 272 if k=="ApertureSmall"else 384)
        n=size or (32 if k=="ApertureFast"else 64)
        super().__init__("Cues",None,w)
        self.kind=k
        self.size=n
        self.enc=I.Encode(data,k=="ApertureDirect")
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.proj=nn.Linear(121,w,bias=False)
        self.register_buffer("nodes",coordinates(k))
        f=D.directions(n)
        if k=="ApertureRandom":self.register_buffer("frequencies",f)
        else:self.frequencies=nn.Parameter(f)
        self.register_buffer("mask",torch.ones(8,8).tril(-1))
        self.front=nn.Linear(w,80)
        self.map=nn.Linear(w,n*16)
        self.loose=nn.Parameter(torch.randn(160,2*n)*(.7/math.sqrt(n)))
        self.extra_lift=nn.Linear(w,2*n)
        self.short=k not in ("ApertureLinear","ApertureOne","AperturePast")
        if k not in ("ApertureFast","ApertureSmall"):
            self.body=nn.Sequential(*list(self.body.children())[:-1],C.Unit(w),nn.LayerNorm(w))
        if self.short:
            self.adapt=nn.Sequential(nn.Linear(w+24,w),C.Unit(w),nn.LayerNorm(w),
                             nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
        self.statistics=nn.Sequential(nn.Linear(w+32,160),nn.SiLU(),nn.Linear(160,8))
        self.moment=nn.Linear(w,16)
        self.register_buffer("relocate",torch.searchsorted(self.core,self.enc.undo.cpu().index_select(1,self.core)))

    def parameters_before_reveal(self,x):
        k=self.kind
        f,obs,sign,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
        r,s=chain.cross(a,b)
        lag=torch.cat([r,s,a*.27],2).clamp(-3.,3.)
        jet=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if k=="ApertureNoLag":lag=lag*0.
        if k=="ApertureNoFlow":jet=jet*0.
        h=self.body(self.read(f)+.60*self.extra(lag)+.42*self.proj(jet))
        a,b,c=self.front(h).split((8,8,64),-1)
        precision=.04+nn.functional.softplus(.8+b)
        entries=self.mask*c.reshape(len(h),4,8,8)
        law=rays(self.nodes,self.frequencies,k)
        if k=="ApertureFree":law=self.loose+0.*law
        elif k=="ApertureAdd":law=law+.47*self.loose
        else:law=law+0.*self.loose
        J=self.map(h).reshape(len(h),4,8,2*self.size)*.32
        base=self.out(h)
        head=self.extra_lift(h)@law.T
        if k in ("ApertureBridge","ApertureOne"):base=base*.15+head*.78
        else:base=base+head*0.
        return h,a,precision,entries,law,J,base,sign,t,obs

    def forward(self,x):
        k=self.kind
        h,m,diag,lower,law,J,base,sign,t,obs=self.parameters_before_reveal(x)
        e=obs-m
        u=e*diag+(lower@e.unsqueeze(-1)).squeeze(-1)
        nll=(.5*u.square()-diag.log()).mean((1,2))
        v=u.detach() if k!="ApertureNoScore"else u
        z=4.*(v*.25).tanh()
        if k=="ApertureNoMix":z=4.*(.25*obs).tanh()
        if k in ("AperturePast","ApertureDirect"):z=z*0.
        change=map_step(J,z,law)
        if k=="ApertureSkip":change=0.*change
        if k=="ApertureStatic":change=.2*change
        linear=base+change
        full=linear
        if self.short:
            # Paired innovations resolve which side changed first.
            cross=z*z.roll(4,-1)
            residual=self.adapt(torch.cat([h,z,z.square(),cross],2))
            if k=="ApertureMean":
                residual=residual-residual.reshape(len(x),4,4,40).mean(-1,True).expand(-1,-1,-1,40).flatten(2)
            full=full+residual
        def restore(a):return branch.align(a,self.enc.undo,sign)
        unit=t*40.
        views=restore(full)
        start=restore(base)
        core=lambda a:a.index_select(-1,self.core)
        delta=core(restore(change))
        point=core(views)
        prob=self.statistics(torch.cat((h.detach(),point.detach(),delta.detach()),-1)).mean(1)
        moment=self.moment(h).gather(2,self.relocate[None].expand(len(x),-1,-1))*sign
        score=moment.mean(1)
        score=score*torch.rsqrt(1.+score.square().mean(-1,True))
        mean=views.mean(1)*unit
        prior=start.mean(1)*unit
        frame=delta.mean(1)*unit
        if k=="ApertureRisk":
            adjust=prob[:,1:2].sigmoid()
            mean=mean.index_copy(1,self.core,core(mean)*adjust)
        return mean,(unit,prior,views*unit[:,None],frame,nll,prob,score,v)

def loss(p,y,q,net):
    k=net.kind
    scale,prior,view,frame,nll,stat,moment,innov=q
    f=lambda a:a.index_select(-1,net.core)
    rms=I.rms
    err=rms(f(p-y),.00002)
    risk=rms(f(prior-y),.00002)
    ref=rms(f(y),.00002)
    cost=.6*(.01+rms(y)).rsqrt().clamp(.25,5.)+.4/scale.clamp_min(.05)
    final=err+.28*rms(p-y,.00004)+.10*rms(view-y[:,None],.0001).mean(1)
    linear=rms(f(prior-y)+frame,.00002)
    obj=final+.15*risk+.075*linear
    norm=rms(f(p),.00001)
    step=rms(f(p-prior),.00001)
    tag=torch.cat([err<risk,err<ref,2.*err<ref,linear<risk,risk<ref,linear<ref],1).float()
    prob=nn.functional.binary_cross_entropy_with_logits(stat[:,:6],tag)
    value=torch.cat(((risk-err)/step,(ref-err)/norm),1).detach().clamp(-1.,1.)
    extra=(stat[:,6:]-value).square().mean()
    direction=(moment-f(y)/rms(f(y))).square().mean()
    if k=="ApertureNoMoment":direction=direction*0.
    if k in ("ApertureNoScore","ApertureDirect"):nll=nll*0.
    return (cost*obj).mean()+.044*nll.mean()+.033*prob+.033*extra+.037*direction


def check():
    from relay35 import source
    torch.set_num_threads(1)
    torch.manual_seed(362779)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([u[:1].flatten(0,1)for u in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,64,11)
        p,q=m(x)
        obj=loss(p,y,q,m)
        assert torch.isfinite(obj)
        obj.backward()
        for name,t in m.named_parameters():
            assert t.grad is not None and torch.isfinite(t.grad).all(),(k,name)
        with torch.no_grad():
            v=Reader(k,None,64,11)
            v.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(v(x[:1])[0],p[:1],atol=.00003,rtol=.0002)
            if k!="ApertureDirect":
                a=m.parameters_before_reveal(x)
                x1=x.clone()
                x1[:,m.enc.probe[0]]+=.051
                b=m.parameters_before_reveal(x1)
                for c,d in zip(a[:-1],b[:-1]):torch.testing.assert_close(c,d,atol=0.,rtol=0.)
                assert (a[-1]-b[-1]).abs().max()>.001
                if k=="AperturePast":
                    torch.testing.assert_close(v(x1)[0],p,atol=0.,rtol=0.)
                if k=="Aperture":
                    J,h=a[5],a[4]
                    var=explain(J,h,m.core)
                    z=torch.eye(8)[:,None,None].expand(-1,len(x),4,-1)
                    inc=map_step(J,z,h).index_select(-1,m.core).square().mean(-1)
                    torch.testing.assert_close(var,inc.permute(1,2,0))
    print("response checks",len(TYPES))
