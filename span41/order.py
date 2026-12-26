"""Learn transport on multi-axis contrasts of the observed strip.

Each observable sub-block uses its own unit and contributes candidate
signed changes in hidden contrasts. The transfer diagram is observed
axes -> latent path -> signed conditional mixing -> response scale.
An odd map of levels with scale-invariant conditioning need not
encourage any particular spectrum in physical units.
"""
import math
import torch
from torch import nn
from . import axes as A
from continuum25 import channels as C
from relay35 import gauge


TYPES=("Order","OrderDeep","OrderCheap","OrderFlow","OrderPower","OrderMean",
       "OrderFree","OrderAxis","OrderNoDetail","OrderNoLift","OrderNoState",
       "OrderNoPhase","OrderNoCycle","OrderStatic","OrderHigh","OrderGain",
       "OrderDense","OrderHybrid","OrderEven","OrderTail","OrderOne","OrderPure",
       "OrderSlow","OrderEcho","OrderWide","OrderSimple","OrderPerp","OrderMeanCut",
       "OrderKernel","OrderBasis","OrderEarly","OrderLate","OrderFast")


def lifts():
    # The first (constant) moment of observed levels and higher
    # moments of same-station changes use separate denominators.
    m,e=A.maps()
    q=torch.cat([m[:,:16],m[:,16:],e],1)
    t=torch.nn.functional.pad(q[:,:16],(0,52,0,84))
    d=torch.nn.functional.pad(q[:,16:],(16,0,84,0))
    b=(t+d).contiguous()
    # 17 quartets, with 2 normals and 2 faces or 4 shorter time series.
    # Ordered by time, lateral order then normal order and sensor face.
    return b


def lift(f,g,key):
    # A term's phase is estimated relative to neighboring orders,
    # the opposite face, and the orthogonal depth component.
    z=(f[...,:168]@g).unflatten(2,(17,4))
    a=A.mag(z)
    e=.004 if key!="OrderNoDetail" else .17
    h=z/(e+a)
    z=h[...,:16,:].unflatten(2,(4,4))
    if key=="OrderNoState":
        z=torch.cat([z[:,:,:1]*0.,z[:,:,1:]],2)
        h=torch.cat([h[:,:,:4]*0.,h[:,:,4:]],2)
    # Different cases can preserve angular agreement and differ in
    # scale and in the sign of an adjacent-order contrast.
    tx=z[:,:,:3]*z[:,:,1:]
    dx=z[:,:,:,:3]*z[:,:,:,1:]
    u=z.unflatten(-1,(2,2))
    face=u[...,0]*u[...,1]
    depth=u[...,:1,:]*u[...,1:,:]
    r=torch.cat([v.flatten(2) for v in (tx,dx,face,depth)],-1)
    s=(a+.00004).log()
    slope=(s[:,:,4:16]-s[:,:,:12]).clamp(-5.,5.)
    if key=="OrderNoPhase":r=r.abs()
    if key in ("OrderNoLift","OrderSimple"):
        r=r*0.
        h=h*0.
        s=s*0.
        slope=slope*0.
    if key=="OrderNoDetail":slope=slope*0.
    # 160 products, 17 scales, 12 ratios, 96 invariants.
    summary=torch.cat([r,s.flatten(2)*.57,slope.flatten(2)*.58,f[...,336:]],-1)
    obs=f[...,:336]
    if key=="OrderPure":obs=obs*0.
    if key=="OrderEarly":obs=torch.cat([obs[...,:168],obs[...,168:]*0.],2)
    signed=torch.cat([obs,h.flatten(2)],-1)
    return summary,signed


def basis(key):
    s=torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(10)).float()
    q=torch.tensor([.44,.18,.062])
    if key=="OrderFree":q*=0.
    if key=="OrderHigh":q*=.38
    if key=="OrderSlow":q*=2.
    scale=(1.+(s.square()*q).sum(1)).rsqrt()
    op=A.basis()*scale
    # Fixed projection to spatial / temporal orders before synthesis.
    return op,s,scale


class Order(nn.Module):
    def __init__(self,key,bank=None,width=None,rank=None):
        super().__init__()
        assert key in TYPES
        self.kind=key
        self.intervene=None
        w=width or (384 if key in ("OrderWide","OrderDeep","OrderDense") else 256)
        r=rank or (256 if key in ("OrderCheap","OrderSimple","OrderFast") else 384)
        self.enc=gauge.Invariants("Clock",bank)
        self.register_buffer("core",self.enc.core.clone())
        self.register_buffer("moments",lifts())
        b,s,g=basis(key)
        self.register_buffer("basis",b)
        self.register_buffer("orders",s)
        self.register_buffer("smooth",g)
        self.obs=nn.Linear(404,2*w,bias=False)
        self.scale=nn.Linear(285,w)
        self.source=nn.Linear(404,r*2,bias=False)
        count=4 if key=="OrderDeep" else 2 if key in ("OrderFast","OrderCheap") else 3
        self.trunk=nn.Sequential(*(C.Unit(w)for _ in range(count)),nn.LayerNorm(w))
        self.poles=nn.Sequential(nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,r*3))
        self.route=nn.Linear(r,r,bias=False)
        self.response=nn.Linear(r,160,bias=False)
        self.loose=nn.Linear(r,160,bias=False)
        if key in ("OrderPower","OrderEcho","OrderDense","OrderHybrid","OrderBasis"):
            self.cross=nn.Linear(r,r,bias=False)
        if key=="OrderBasis":
            self.tilt=nn.Parameter(torch.zeros(160))
        if key=="OrderTail":
            self.tail=nn.Sequential(nn.Linear(404,256),nn.SiLU(),nn.Linear(256,160))

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        op=self.intervene or self.kind
        ev,z=lift(f,self.moments,op)
        u,v=self.obs(z).chunk(2,-1)
        if self.kind=="OrderEven":s=(u*v).tanh()
        elif self.kind=="OrderKernel":s=(u*v)/(1.+.25*(u.square()+v.square()))
        else:s=u.tanh()*v.tanh()
        h=self.trunk(self.scale(ev)+1.56*s)
        c,b=self.source(z).chunk(2,-1)
        a,d,j=self.poles(h).chunk(3,-1)
        if op=="OrderStatic":a,d,j=a*0.,d*0.,j*0.
        # The same incoming component can be emitted into another
        # order and the conditional cascade can be repeated.
        initial=c*(a+.24)
        cross=d*self.route(initial)
        if op=="OrderNoCycle":cross=cross*0.
        induced=initial+cross*.54
        if hasattr(self,"cross"):
            q=initial if self.kind=="OrderPower" else induced
            induced=induced+.38*self.cross(q)*a
        field=self.response(induced)
        skip=self.loose((j+.17)*b)
        if op=="OrderOne":skip=skip*0.
        if op=="OrderAxis":field=field*0.
        if op=="Rewind":field=field*torch.cos(math.pi*self.orders[:,0])
        if op=="ReverseDepth":field=field*torch.cos(math.pi*self.orders[:,2])
        if op=="Uniform":field=field*(self.orders[:,0]==0.)
        if op=="Smooth":field=field*(self.orders[:,2]<2.)
        if op=="NoCoarse":field=field*(self.orders[:,2]>=2.)
        if self.kind=="OrderBasis":field=field*(1.+.5*self.tilt.tanh())
        link=field@self.basis.T
        pred=link+.58*skip
        if self.kind=="OrderTail":pred=pred+.33*self.tail(z)
        def align(g):
            return g.gather(2,self.enc.undo[None].expand(len(g),-1,-1))*sign
        unit=t*40.
        pieces=align(pred)
        return pieces.mean(1)*unit,(unit,pieces,align(link).mean(1))


def loss(p,y,q,net):
    key=net.kind
    u,views,main=q
    core=lambda z:z.index_select(-1,net.core)
    floor=.002 if key not in ("OrderMean","OrderMeanCut") else .022
    scale=u+floor
    if key in ("OrderFlow","OrderMeanCut","OrderHybrid"):
        # Robust to rare cases with tiny observed change and large
        # hidden motion in training. Does not alter the test score.
        scale=scale+.11*A.mag(y)
    z=(p-y)/scale
    total=A.mag(core(z))+.25*A.mag(z)
    total=total+.08*A.mag(core((views*u[:,None]-y[:,None])/scale[:,None])).mean(1)
    if key not in ("OrderAxis","OrderOne"):
        total=total+.06*A.mag(core((main*u-y)/scale))
    if key in ("OrderPerp","OrderHigh","OrderGain","OrderLate","OrderDense"):
        transform=z@net.basis/net.smooth
        if key=="OrderPerp":transform=transform/net.smooth
        if key=="OrderLate":transform=transform*(net.orders[:,0]>0)
        coeff=.12 if key=="OrderGain" else .07
        total=total+coeff*transform.abs().mean(1,True)*2.
    return total.mean()


def create(name,bank):
    return Order(name,bank),loss
