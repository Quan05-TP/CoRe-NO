"""Resolve the scale of a measured change separately from the amplitude.

For each trace set, estimate two inverse correlation lengths from observed
transverse increments of levels and temporal secants. Long, smooth traces
would otherwise expose gradients far smaller than a unit standardized
field. No archive name, true grid spacing or interior values are inputs.
"""
import torch
from torch import nn
from .frames import Public
from .operator import Reach
from .compass import build as prior

ARMS=("Wavelength","ScaleOnly","EdgeOnly","UnitLength","NoContrast","FixedLoss",
      "HalfWeight","OutputOnly")
CONTROLS=("NoProductFocus","RelayPlain","NoProduct","PartitionFocus","GatedOdd")


def features(v,meta):
    """Eight edge features per time per side and eight scale descriptors.

    A physical pitch is unknown. Relative sample separations are supplied
    in units of the target mesh. Mask both endpoints of each difference.
    """
    b,h=v.shape[:2]
    a=v.view(b,h,9,25)[...,:24].reshape(b,h,9,4,6)
    r=meta[:,:,:48].reshape(b,h,4,6,2)*16.
    ok=meta[:,:,50:74].reshape(b,h,4,6)
    dx=r[:,:,:,:4].diff(dim=3)
    step=dx.square().sum(-1).clamp_min(.25).sqrt()
    # Spacing one has gain one. Project changes onto the cut arclength.
    weight=ok[...,:3]*ok[...,1:4]
    g=a[...,:4].diff(dim=-1)*(weight/step)[:,:,None]
    far=a[...,4:].diff(dim=-1)
    far_dx=(r[:,:,:,5]-r[:,:,:,4]).square().sum(-1,True).clamp_min(.25).sqrt()
    far=far*((ok[...,4:5]*ok[...,5:])/far_dx)[:,:,None]
    gap=(r[:,:,:,4:]-r[:,:,:,1:3]).square().sum(-1).clamp_min(.25).sqrt()
    radial=(a[...,4:]-a[...,1:3])*((ok[...,4:]*ok[...,1:3])/gap)[:,:,None]
    # Same signed statistic for every chart, including reversed normals.
    def scale(y):
        power=y.square().mean((-1,-2))
        low=power[:,:,:5].sum(-1)/a[:,:,:5].square().mean((-1,-2)).sum(-1).clamp_min(1.e-4)
        high=power[:,:,5:].sum(-1)/a[:,:,5:].square().mean((-1,-2)).sum(-1).clamp_min(1.e-4)
        return (torch.stack((low,high),-1)+.0009).sqrt()
    k=scale(g)
    j=scale(radial)
    accel=(a[:,:,8]-a[:,:,7]).square().mean((-1,-2))
    speed=a[:,:,7:].square().mean((-1,-2,-3))
    distance=r[:,:,:,0,:].square().sum(-1).mean(-1).sqrt()
    logits=torch.cat([k.log(),j.log(),(k*distance[...,None]).log1p(),
                  (accel/(speed+.001)+.005).log()[...,None],
                  (j[...,1:2]/k[...,1:2]).log()],-1)
    # Signed local Taylor information and range-dependent secants.
    mid=(g[...,1:]-g[...,:-1])*(weight[...,1:]*weight[...,:-1])[:,:,None]
    cuts=torch.cat((g,mid,radial,far),-1)
    norm=torch.cat((k[...,:1].expand(-1,-1,5),k[...,1:].expand(-1,-1,4)),-1)
    normalized=cuts/norm[:,:,:,None,None]
    return normalized.flatten(2),logits,k


class Relative(Public):
    def __init__(self,name):
        super().__init__()
        self.name=name

    def orient(self,z,m,code,timing):
        v,g,e,l=super().orient(z,m,code,timing)
        unit,shape,k=features(v,g)
        if self.name in ("UnitLength","EdgeOnly"):shape=shape*0.
        if self.name=="OutputOnly":shape=torch.cat((shape[...,:1]*0.,shape[...,1:2],shape[...,2:]*0.),-1)
        if self.name in ("ScaleOnly","UnitLength","OutputOnly"):unit=e
        return v,torch.cat((g,shape),-1),unit,l


class Wavelength(Reach):
    def __init__(self,name,d=192):
        super().__init__("NoProduct",d)
        self.public=Relative(name)
        self.state=nn.Sequential(nn.Linear(2*d+87,d),nn.LayerNorm(d),nn.SiLU())
        self.name=name
        if name!="FixedLoss":self.focus=name

    def estimate(self,packet,valid=None):
        p=self.public
        z,m,code,t,s=p(packet,valid)
        v,g,edges,line=p.orient(z,m,code,t)
        x=self.raw(torch.cat((v,edges),-1))
        a=self.line(line)
        h=self.state(torch.cat([x.square().log1p(),(x*a).asinh(),g],-1))
        u,c=self.first(x,h,self.kind)
        w,e=self.second(u,c,self.kind)
        charts=p.undo((self.free(w)+self.local(a*(1.+e.tanh()))).view(len(v),8,3,16))
        scores=p.undo(self.score(e).view_as(charts))
        base=self.combine(charts,scores)
        # A limiting scale law, not an estimate of the interior amplitude.
        k=g[:,0,80:81].exp().clamp(.05,2.)
        if self.name in ("EdgeOnly","UnitLength"):
            # Retain the scale calculation even when dropping explicit metadata.
            # The output of these arms is unscaled.
            power=k*0.+1.
        elif self.name in ("ScaleOnly","NoContrast"):
            power=k*0.+1.
        elif self.name=="HalfWeight":power=k.sqrt()
        else:power=k
        mean=base.mean(-1,True)
        output=mean+(base-mean)*power[:,None]
        from .frames import bands
        with torch.no_grad():
            err=bands(charts-output[:,None],p.unit).mean(1)
            size=bands(output,p.unit)
            aux=torch.cat([err.flatten(1),size.flatten(1)],1).log1p()
            q=torch.cat([e.mean(1),e.square().mean(1).log1p(),aux],1)
        return output,s,self.error(q).view(len(v),3,3,3)


def build(name):
    if name in ARMS:return Wavelength(name)
    return prior(name)
