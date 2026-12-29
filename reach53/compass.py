"""Predict the two lowest spatial contrasts from opposing measured cuts.

Development only. No interior anchor or known speed. For each orientation
there are signed estimates of the same slope using different normals,
radii, transverse cuts, observed differences and rates. Geometry is measured
in target pitches. A learned even function estimates their conditional
transfer, allowing both inversion and suppression.
"""
import torch
from torch import nn
from .operator import Reach,dense
from .frames import bands
from .pilot import build as previous

ARMS=("Compass","NoCuts","NoLatent","RawBasis","DirectSlope","CompassEqual","FlatCompass")
CONTROLS=("NoProduct","RelayPlain","NoProductFocus","PartitionFocus","GatedOdd")


def secants(v,metadata):
    """Twelve oriented signed cuts from two-sided pairs per time feature.

    The last two positions of each side can have moved in the paid
    layouts. Never interpret an empty or a replaced slot as a new value.
    Every denominator uses actual coordinate separations in the given chart.
    """
    b,h=v.shape[:2]
    a=v.view(b,h,9,25)[...,:24].reshape(b,h,9,4,6)
    loc=metadata[:,:,:48].reshape(b,h,4,6,2)*16.
    x,y=loc.unbind(-1)
    ok=metadata[:,:,50:74].reshape(b,h,4,6)
    def sec(u,v,dx,mask):
        inv=dx/(dx.square().clamp_min(.25))
        return (u-v)*(mask*inv)[:,:,None,:]
    # Preserve near and far rows and reverse only the transverse position.
    def reflect(r):
        return torch.cat((r[...,:4].flip(-1),r[...,4:].flip(-1)),-1)
    # Correct skew with a transverse difference through the first row.
    # Non-collinear, missing references do not create fictitious readings.
    ref=ok[:,:,0,0:1]*ok[:,:,0,3:4]
    dy=y[:,:,0,3:4]-y[:,:,0,0:1]
    span=sec(a[...,0,0:1],a[...,0,3:4],dy,ref)
    offset=reflect(y[:,:,2])-y[:,:,0]
    mask=reflect(ok[:,:,2])*ok[:,:,0]*torch.where(offset==0,1.,ref)
    norm=sec(a[...,0,:]-span*offset[:,:,None,:],reflect(a[...,2,:]),
             reflect(x[:,:,2])-x[:,:,0],mask)
    # Tangential estimates of the same slope on the perpendicular cuts.
    q=a[...,1::2,:]
    xx=x[:,:,1::2]
    m=ok[:,:,1::2]
    yy=y[:,:,1::2]
    parts=[]
    for i,j in ((0,3),(1,2),(4,5)):
        parts.append(sec(q[...,i],q[...,j],xx[...,j]-xx[...,i],m[...,i]*m[...,j]*(yy[...,i]==yy[...,j])))
    # All 12 summaries estimate minus the oriented derivative. On an affine
    # exterior, -dx times cos-basis norm is the exact central DCT coefficient.
    return torch.cat((norm,*parts),-1)


class Compass(Reach):
    def __init__(self,name,d=176):
        assert name in ARMS
        super().__init__("NoProduct",d)
        self.name=name
        self.read=dense(d+79,128,3*(12*9+2))
        self.side=nn.Linear(d,3,bias=False)
        self.register_buffer("axis",self.public.unit[:,2].clone(),persistent=False)
        self.register_buffer("to_slope",(-self.public.core[:,0]@self.axis).clone(),persistent=False)
        assert float(self.to_slope)>4.
        if name!="FlatCompass":self.focus=name

    def estimate(self,packet,valid=None):
        p=self.public
        z,m,c,t,s=p(packet,valid)
        x,g,edge,line=p.orient(z,m,c,t)
        v=self.raw(torch.cat((x,edge),-1))
        a=self.line(line)
        h=self.state(torch.cat([v.square().log1p(),(v*a).asinh(),g],-1))
        u,f=self.first(v,h,self.kind)
        w,e=self.second(u,f,self.kind)
        full=self.free(w)+self.local(a*(1.+e.tanh()))
        charts=p.undo(full.view(len(v),8,3,16))
        scores=p.undo(self.score(e).view_as(charts))
        base=(charts*scores.softmax(1)).sum(1)
        # Each chart predicts only its own normal component. Four charts
        # contribute to each physical axis, including both signs.
        cuts=secants(x,g)
        if self.name=="RawBasis":
            cuts=x.view(len(x),8,9,25)[...,:12]
        coef=self.read(torch.cat((e,g),-1)).reshape(len(e),8,3,110)
        history=cuts.flatten(2)
        signed=(history[:,:,None,:]*coef[...,:108]).sum(-1)
        low=self.side(w)
        if self.name in ("NoCuts","DirectSlope"):signed=signed*0.
        if self.name=="NoLatent":low=low*0.
        integrated=self.to_slope*signed*.25+low*(1.+coef[...,108].tanh())
        if self.name=="DirectSlope":integrated=integrated*0.
        # Exponentiate after coupling the mirrored orientations of each axis.
        logits=coef[...,109]
        if self.name=="CompassEqual":logits=logits*0.
        b=len(e)
        weights=logits.view(b,2,2,2,3).transpose(1,2).reshape(b,2,4,3).softmax(2)
        weights=weights.view(b,2,2,2,3).transpose(1,2).reshape(b,8,3)
        directed=p.undo(integrated[...,None]*self.axis)
        correction=(directed*weights[...,None]).sum(1)
        if self.name=="DirectSlope":
            correction=correction*0.+(base@p.unit[:,1:3])@p.unit[:,1:3].T
        out=base-(base@p.unit[:,1:3])@p.unit[:,1:3].T+correction
        with torch.no_grad():
            disagreement=bands(charts-out[:,None],p.unit).mean(1)
            size=bands(out,p.unit)
            aux=torch.cat([disagreement.flatten(1),size.flatten(1)],1).log1p()
            q=torch.cat([e.mean(1),e.square().mean(1).log1p(),aux],1)
        return out,s,self.error(q).view(b,3,3,3)


def build(name):
    if name in ARMS:return Compass(name)
    return previous(name)
