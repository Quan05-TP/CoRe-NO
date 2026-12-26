"""Localization of a propagated field by how much of the exterior it explains.

Each candidate contributes a dictionary atom on reported levels or
increments, and another on hidden increments. Displacements and report
times are common to both. Energy-normalized score, inferred phase and
inner amplitude are different quantities. Allow a free inner dictionary
as a control under the identical input transform.
"""
import math
import torch
from torch import nn
from inverse29.generators import grid
from pulse38 import cone
from continuum25 import channels as C


TYPES=("Span","SpanWide","SpanFast","SpanThin","SpanLearn","SpanFull",
       "SpanOnly","SpanLoose","SpanSimple","SpanDirect","SpanNoFit",
       "SpanNoRoute","SpanNoHeat","SpanNoWave","SpanNoPath",
       "SpanUnit","SpanShift","SpanGain","SpanPressure","SpanDual",
       "SpanHeavy","SpanPlain","SpanScale","SpanFixed","SpanSmall")


def positions():
    xyz=grid("Thermal1Now")
    ids={tuple(v):i for i,v in enumerate(xyz[:75])}
    # A symmetric 72-report dictionary. The context sees all 75.
    aid=torch.tensor([ids[x,s*y,t]for t in (-3,-2,-1,0) for s in (-1,1)
                      for y in (5.5,6.5)for x in (-1.5,-.5,.5,1.5)]+
                     [ids[x,y,t] for t in (-1,0) for x in (-5.5,5.5) for y in (-.5,.5)])
    z=torch.tensor(xyz)
    view=torch.cat((z[aid],z[75:]),0)
    return aid,view


def optics(n):
    a=torch.quasirandom.SobolEngine(7,scramble=True,seed=411715).draw(n)
    angle=a[:,0]*math.tau
    k=(1.-a[:,1].square()).sqrt()*2.15984
    speed=torch.where(a[:,2]<.5,1.,5./3.)
    time=(a[:,3]-.5)*20.
    delay=torch.where(a[:,5]<.62,time,torch.where(a[:,6]<.5,-5.756,2.878)+(a[:,3]-.5)*.68)
    return torch.stack([k*angle.cos(),k*angle.sin(),-speed*2.15984,delay,
                        (.006+(.089*a[:,4].pow(2.)))],1)


def rolls(n):
    a=torch.quasirandom.SobolEngine(6,scramble=True,seed=411717).draw(n)
    angle=a[:,0]*math.tau
    k=.055+1.55*a[:,1].pow(2.)
    lag=-k*(2.4*a[:,2].pow(3.)+.016)
    return torch.stack([k*angle.cos(),k*angle.sin(),lag,(a[:,4]-.5)*math.tau,
                         .27*a[:,5]],1)


def dictionary(coords,b,shape,intervene=None):
    x,y,t=coords.T
    a,c,h,p,u=b.T
    sign=1.
    if intervene=="Back":sign=-1.
    radius=x.square()+y.square()
    incline=x[:,None]*a+sign*y[:,None]*c
    # Reverse the forecast time in a controlled diagnostic. Keep the
    # exterior posterior fixed when varying the hidden propagation.
    if intervene=="Flip":
        t=torch.cat([t[:72],-t[72:]])
    if intervene=="Lag":
        t=torch.cat([t[:72],t[72:]+1.])
    phase=incline+t[:,None]*h+p
    if shape=="front":
        phase=phase+u*(radius[:,None]-.21437*incline.square())
        a=phase*(1./math.pi)
        raw=torch.sinc(a)*(.5+.5*torch.cos((math.pi/2.75)*a.clamp(-2.75,2.75)))
        # The clipped coordinate keeps a compact support and exact zero derivative.
    else:
        raw=phase.cos()*(1.+(x[:,None]*u).square()).reciprocal()
    v,r,s=raw.split([72,160,160],0)
    z=v-v.mean(0,True)
    weight=(.068+z.square().sum(0,True)).rsqrt()
    w=(r-s)*weight
    if shape=="flow":
        # Normalize independently for an analysis of the per-site changes.
        face,side=v.split([64,8])
        face=face.unflatten(0,(4,16))
        side=side.unflatten(0,(2,4))
        z=torch.cat([(face-face.mean(0,True)).flatten(0,1),
                     (side-side.mean(0,True)).flatten(0,1)],0)
        weight=(.00006+z.square().sum(0,True)).rsqrt()
        w=(r-s)*weight
    return z*weight,w


class Reader(cone.Reader):
    def __init__(self,k,bank=None,width=None,rank=None):
        assert k in TYPES
        w=width or (512 if k=="SpanWide" else 256 if k in ("SpanThin","SpanFast","SpanSmall") else 384)
        n=rank or (1024 if k in ("SpanWide","SpanFull","SpanHeavy") else
                   256 if k in ("SpanFast","SpanSmall") else 512)
        super().__init__("Cone",bank,w,128)
        del self.learned,self.free,self.phi,self.code,self.factors
        self.kind=k
        self.n=n
        ids,xyz=positions()
        self.register_buffer("pick",ids)
        self.register_buffer("xyz",xyz)
        size=n//2
        self.wave=nn.Parameter(optics(size),requires_grad=k!="SpanFixed")
        self.roll=nn.Parameter(rolls(size),requires_grad=k!="SpanFixed")
        self.factor=nn.Linear(w,2*n)
        self.shape=nn.Linear(336,n,bias=False)
        self.out=nn.Linear(n,160,bias=False)
        self.energies=nn.Linear(n,w)
        self.learn=nn.Linear(336,n,bias=False) if k in ("SpanLearn","SpanDirect") else None
        self.support=nn.Sequential(nn.LayerNorm(w),nn.SiLU(),nn.Linear(w,w))
        if k in ("SpanFast","SpanSimple","SpanPlain"):
            self.body=nn.Sequential(*(C.Unit(w)for i in range(3)),nn.LayerNorm(w))
        if k=="SpanDual":
            self.extra=nn.Linear(w,n)
        if k in ("SpanGain","SpanHeavy"):
            self.level=nn.Linear(w,2)

    def basis(self):
        a,b=dictionary(self.xyz,self.wave,"front",self.intervene)
        c,d=dictionary(self.xyz,self.roll,"flow",self.intervene)
        if self.kind=="SpanNoWave" or self.intervene=="NoWave":a,b=a*0.,b*0.
        if self.kind=="SpanNoHeat" or self.intervene=="NoHeat":c,d=c*0.,d*0.
        return a,b,c,d

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        k=self.kind
        h=self.context(f)
        a,b,c,d=self.basis()
        obs=f[...,:336]
        level,delta=(v.index_select(-1,self.pick) for v in obs[...,:168].chunk(2,-1))
        scores=torch.cat([level@a,delta@c],-1)
        if self.learn is not None:
            scores=self.learn(obs)+0.*scores
        e=scores.square()
        if k=="SpanPlain":e=e*0.
        ev=self.energies(e.log1p())
        u=self.support(ev)
        h=h+u*.63
        x1,x2=self.factor(h).chunk(2,-1)
        val=self.shape(obs)
        if k=="SpanNoFit" or self.intervene=="NoFit":scores=scores*0.
        # Mode posterior includes a concentrated evidence term on
        # strongly explained signals. It is never normalized over cases.
        standardized=e/(e.mean(-1,True)+.1)
        if k in ("SpanSimple","SpanThin","SpanPlain") or self.intervene=="Flat":
            extra=1.
        else:
            extra=.68+.25*standardized.clamp_max(16.)
        weight=torch.cat([b,d],-1)
        amp=(.50*val+.14*scores)*(.18+x1)*extra
        if k=="SpanDual":
            amp=amp+.05*self.extra(h)*scores
        if k=="SpanShift":amp=amp*1.35
        physical=(amp@weight.T)*(.46*math.sqrt(512./self.n))
        residual=self.out((val+.076*scores)*x2)
        if k=="SpanLoose":residual=self.out(amp)
        if k=="SpanOnly" or self.intervene=="Only":residual=residual*0.
        if k in ("SpanDirect","SpanNoRoute") or self.intervene=="NoRoute":physical=physical*0.
        if k in ("SpanGain","SpanHeavy"):
            one,two=self.level(h).chunk(2,-1)
            physical=physical*(1.+.51*one.tanh())
            residual=residual*(1.+.51*two.tanh())
        combined=physical+residual
        def align(v):
            return v.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        field=align(combined)
        d=40.*t
        return field.mean(1)*d,(d,field,align(physical).mean(1))


def loss(p,y,q,net):
    u,views,route=q
    cost=u+.025
    if net.kind=="SpanUnit":cost=u+.001
    if net.kind=="SpanScale":cost=u+.10
    if net.kind in ("SpanHeavy","SpanPressure"):cost=(u+.04).sqrt()
    core=lambda v:v.index_select(-1,net.core)
    z=cone.rms(core((p-y)/cost))+.24*cone.rms((p-y)/cost)
    z=z+.08*cone.rms(core((views*u[:,None]-y[:,None])/cost[:,None])).mean(1)
    if net.kind not in ("SpanDirect","SpanNoRoute"):
        z=z+.07*cone.rms(core((route*u-y)/cost))
    return z.mean()


def create(k,bank):
    return Reader(k,bank),loss
