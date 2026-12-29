"""Transport the observed quadrature to interior candidate responses.

Residual field learning and a shared mechanism for two time aliases.
The analytic map has no learned parameters. Nothing is fitted on the
interior of a deployment field.
"""
import math
import torch
from torch import nn
from .quadrature import invert,turn,dot,ratio
from .wavelength import Wavelength,build as older
from .frames import bands,frames

ARMS=("Phasor","FoldedOnly","EqualAlias","OnlyResidual","Unmoved","BlindWave",
      "NoPhaseGate","UntiedPhase")
BASES=("HalfWeight","Wavelength","RelayPlain","NoProductFocus","EdgeOnly","FixedLoss")
TRIALS=ARMS+BASES


def summary(p,z,m,code,time,phase,model):
    """Orientation-dependent carrier and signed candidate changes."""
    k=phase["rate"]
    h=phase["center"]
    theta=phase["phase"]
    a=phase["aligned"]
    step=p.meta.index_select(0,code)[:,1]
    # Scale the normalized increment back into fitted response units.
    denom=(4.*time[:,3]).exp()/step
    inc=phase["target"]/denom[:,None,None,None]
    mask=m[:,-3:].prod(1)
    if model=="Unmoved":
        # Undo each spatial back-rotation but keep the same dimensions.
        xy=p.xy.index_select(0,code)
        a=turn(a,(xy*k[:,None]).sum(-1))
    u=a.index_select(1,p.perm.flatten()).reshape(len(z),8,25,2)
    if model=="BlindWave":u=u*0.
    direction=(k@p.chart_frames.permute(2,0,1).reshape(2,16)).reshape(len(z),8,2)
    # Additional even quantities concern consistency, not field identity.
    maskfrac=mask.mean(1)
    r=phase["residual"]
    q=phase["dev"]
    aa=phase["align"]
    deep=dot(k,k).sqrt()
    value=dot(h,h).log1p()
    delta=(inc[:,0]-inc[:,1]).square().mean((1,2)).log1p()
    v=torch.stack((theta/math.pi,deep,value,r,q.log1p(),aa,delta,maskfrac),1)
    v=torch.cat([v[:,None].expand(-1,8,-1),direction],-1)
    if model=="BlindWave":v=v*0.
    return u.flatten(2).asinh(),v,inc.clamp(-6.,6.)


def weights(g,mode):
    w=g[...,0].sigmoid()
    p=g[...,1].sigmoid()
    if mode in ("OnlyResidual","BlindWave","Unmoved"):w=w*0.
    if mode=="FoldedOnly":p=p*0.+1.
    if mode=="EqualAlias":p=p*0.+.5
    if mode=="NoPhaseGate":w=w*0.+.15
    return torch.stack([w*p,w*(1.-p)],1)


class PhaseReader(Wavelength):
    def __init__(self,arm,d=192):
        super().__init__("HalfWeight",d)
        assert arm in ARMS
        self.variant=arm
        self.public.register_buffer("chart_frames",torch.as_tensor(frames(),dtype=torch.float32),persistent=False)
        self.raw=nn.Linear(563,d,bias=False)
        self.state=nn.Sequential(nn.Linear(2*d+97,d),nn.LayerNorm(d),nn.SiLU())
        self.alias=nn.Linear(d,12)
        with torch.no_grad():
            self.alias.bias[::2].fill_(-3.)
            self.alias.bias[1::2].fill_(1.)
        self.focus=arm

    def estimate(self,packet,valid=None):
        p=self.public
        z,m,code,t,s=p(packet,valid)
        v,g,edges,line=p.orient(z,m,code,t)
        xy=p.xy.index_select(0,code)
        target,aux=invert(z[:,2:5],m[:,2:5].prod(1),xy,p.meta.index_select(0,code)[:,1],p.core)
        aux["target"]=target
        real,physics,delta=summary(p,z,m,code,t,aux,self.variant)
        x=self.raw(torch.cat((v,edges,real),-1))
        a=self.line(line)
        h=self.state(torch.cat([x.square().log1p(),(x*a).asinh(),g,physics],-1))
        u,c=self.first(x,h,self.kind)
        w,e=self.second(u,c,self.kind)
        charts=p.undo((self.free(w)+self.local(a*(1.+e.tanh()))).view(len(v),8,3,16))
        scores=p.undo(self.score(e).view_as(charts))
        base=self.combine(charts,scores)
        power=g[:,0,80:81].exp().clamp(.05,2.).sqrt()
        level=base.mean(-1,True)
        base=level+(base-level)*power[:,None]
        gate=self.alias(e.mean(1)).view(len(v),3,2,2)
        if self.variant!="UntiedPhase":gate=gate[:,:,:1].expand(-1,-1,2,-1)
        b=weights(gate,self.variant)
        if packet.shape[1]==84:
            # Irregular observed intervals invalidate the exact phase equation.
            ok=(packet[:,79:82]-1.).abs().amax(1)<.0001
            b=b*ok[:,None,None,None]
        # A spatially coherent candidate uses one time-branch weight for
        # the whole target. UntiedPhase may detach the mean from structure.
        dc=delta.mean(-1,True)
        mass=b[...,0:1]
        contrast=b[...,1:2]
        mod=(mass*dc+contrast*(delta-dc)).sum(1)
        offset=mass.sum(1)*level+contrast.sum(1)*(base-level)
        output=base+mod-offset
        with torch.no_grad():
            err=bands(charts-output[:,None],p.unit).mean(1)
            size=bands(output,p.unit)
            diag=torch.cat([err.flatten(1),size.flatten(1)],1).log1p()
            conf=torch.cat([e.mean(1),e.square().mean(1).log1p(),diag],1)
        return output,s,self.error(conf).view(len(v),3,3,3)


def build(arm):
    if arm in ARMS:return PhaseReader(arm)
    return older(arm)
