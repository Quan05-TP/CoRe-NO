"""Predict continuation at the center of a missing region in clock units.

Construct candidate continuations directly from propagation through
phases at the visible faces. A learned invariant readout also sees
disagreement of the extrapolations. Reflect both the traces and the
predictions. No propagation speed, family or target is supplied.
"""
import math
import torch
from torch import nn
from . import junction as J, channel as H, designs as D, aperture as A


def filters():
    # Four ordered rows deep-left, wall-left, wall-right, deep-right.
    # Form complex histories of three increments on their last 4 clocks.
    from inverse29.generators import grid
    pos=grid("Thermal1Now")
    ix={tuple(p):j for j,p in enumerate(pos[:75])}
    d=torch.eye(84)
    t=[-2,-1,0]
    b=[-1.5,-.5,.5,1.5]
    r=torch.stack([d[ix[x,y,k]]-d[ix[x,y,k-1]]
                   for y in (-6.5,-5.5,5.5,6.5)for x in b for k in t])
    w=torch.tensor([.025,.19,.49,.91,1.32,1.8,2.38,2.94])
    v=torch.tensor([-1.47,-.64,0.,.64,1.47])
    z=torch.cartesian_prod(v,w)
    k,s=z.T
    phase=torch.cartesian_prod(torch.tensor(b),torch.tensor(t).float())
    p=phase[:,:1]*k-phase[:,1:]*s
    mat=torch.cat([p.cos(),-p.sin()],1)/math.sqrt(12.)
    proj=torch.block_diag(mat,mat,mat,mat)
    return r.T@proj,k,s


def multiply(x,y):
    a,b=x.chunk(2,-1)
    c,d=y.chunk(2,-1)
    return torch.cat((a*c-b*d,a*d+b*c),-1)


def forward_phase(x,y):
    a,b=x.chunk(2,-1)
    c,d=y.chunk(2,-1)
    # y / x with a noise floor. Track flux magnitude separately.
    f=a*c+b*d
    g=a*d-b*c
    e=a.square()+b.square()
    h=c.square()+d.square()
    s=(e*h+.00008).rsqrt()
    return torch.cat((s*f,s*g),-1),(.01+h).log()-(.01+e).log()


def lift(v,kind,rot):
    inner,wall,far,outer=v.chunk(4,-1)
    unit,grow=forward_phase(inner,wall)
    across,diff=forward_phase(wall,far)
    back,other=forward_phase(outer,far)
    # Spatially compose the inferred unit shift. Opposite faces are
    # 11 cells apart. Their mismatch gives a closure residual.
    if kind=="NoDirection":
        unit,back,across=tuple(torch.cat([u,w.abs()],-1)
                               for u,w in (z.chunk(2,-1)for z in (unit,back,across)))
    def powers(x):
        x2=multiply(x,x)
        x4=multiply(x2,x2)
        x5=multiply(x4,x)
        return x5,multiply(x5,x5)
    x5,x10=powers(unit)
    y5,y10=powers(back)
    check=across-multiply(x10,unit)
    u,g=forward_phase(far,wall)
    rev=u-multiply(y10,back)
    norm=lambda v: v/torch.cat([(.03+sum(q.square()for q in v.chunk(2,-1))).sqrt()]*2,-1)
    emit=multiply(multiply(norm(wall),x5),rot)
    receive=multiply(multiply(norm(far),y5),rot)
    a=torch.cat([unit,back,across,check,rev,.35*grow,.35*diff,.35*other],-1)
    signals=torch.cat([emit,receive],-1)
    if kind=="NoClosure":a=a*0.
    if kind=="NoContinuation":signals=signals*0.
    return a,signals


class Paths(H.Channel):
    def __init__(self,train,width,rank,mode):
        super().__init__(train,width,rank,mode)
        f,k,w=filters()
        self.register_buffer("transforms",f)
        self.register_buffer("advance",torch.cat([(2*w).cos(),-(2*w).sin()]))
        self.witness=nn.Linear(520,width,bias=False)
        self.incoming=nn.Linear(160,2*rank,bias=False)
        self.tune=nn.Linear(width,2*rank)
        self.pulse=nn.Linear(2*rank,16,bias=False)

    def forward(self,x,extra,actions):
        f,_,sign,unit=self.enc(x)
        ev,z=H.O.lift(f,self.moments,self.kind)
        v=D.ratios(extra,unit,A.rms(x-x.mean(1,keepdim=True)))
        edge,side=H.evidence(v[:,:,8:16])
        hid,src=self.spatial(torch.cat([v,edge],-1)).split([2*self.width,2*self.rank],-1)
        r,l=(self.obs(z)+.83*hid).chunk(2,-1)
        wave=f[...,84:168]
        path,ex=lift(wave@self.transforms,self.mode,self.advance)
        spectrum=(wave@self.patch).reshape(len(wave),4,4,12)@self.planes
        phase=H.C.contrasts(spectrum,self.pairs)
        motion=H.jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        which=actions[:,None].expand(-1,4,-1).to(f)
        delta=self.phase(torch.cat([phase,.49*motion,.70*side,which],-1))
        h=self.trunk(self.scale(ev)+1.56*r.tanh()*l.tanh()+.80*delta+.73*self.witness(path))
        c,b=(self.source(z)+.94*src).chunk(2,-1)
        a,d,j=self.poles(h).chunk(3,-1)
        mid=c*(a+.24)
        thru=mid+.54*d*self.route(mid)
        end=thru+.38*self.cross(thru)*a
        out=self.response(end)@self.basis.T+.58*self.loose((j+.17)*b)
        act=out.gather(2,self.inverse[None].expand(len(h),-1,-1))*sign
        phase=multiply(c,d)
        flux=self.flow(torch.cat([phase,mid],-1))
        guided=self.pulse(self.incoming(ex)*(.25+self.tune(h)))
        flux=flux+.76*guided
        flux=flux.gather(2,self.restore[None].expand(len(h),-1,-1))*sign
        parts=(act+.34*flux)*unit[:,None]
        return parts.mean(1),parts,h.mean(1)


class Decoder(J.Model):
    def __init__(self,train,key="Paths",width=288,rank=320,**opts):
        # Avoid constructing two whitening transforms in the training budget.
        nn.Module.__init__(self)
        self.sensor=D.Sensor()
        self.kind=key
        self.fixed=opts.get("fixed")
        self.paired=opts.get("paired",16)
        self.learn=opts.get("learn",.72)
        self.channel=Paths(train,width,rank,key)
        self.policy=J.Signals(self.sensor.enc)
        self.risk=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))
        self.balanced=True
