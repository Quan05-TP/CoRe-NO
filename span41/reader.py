"""Posterior transport in a dictionary of exterior and interior paths.

The same latent phase path crosses two observed shells and ten hidden
rows. A symbol inferred from the exterior updates amplitude, selects
where to change basis, and corrects the direction using a second scale.
Only the change of basis is nonlinear in the two transported fields.
The partial resolution on each side may provide evidence against an
inward extrapolation. The construction is odd in the input levels.
"""
import math
import torch
from torch import nn
from pulse38 import cone
from inverse29.generators import grid


TYPES=("RelayX","RelayXDirect","RelayXOne","RelayXFixed","RelayXPhase",
       "RelayXNoLeg","RelayXNoCue","RelayXNoSwap","RelayXWide","RelayXSmall",
       "RelayXMotion","RelayXFree","RelayXLong","RelayXFast","RelayXBound",
       "RelayXStatic","RelayXNoPath","RelayXMean","RelayXGeo")


def shell():
    xyz=grid("Thermal1Now")
    # Index the 48 complete observed differences with endpoints -2,-1,0.
    raw={tuple(v):i for i,v in enumerate(xyz[:75])}
    loc=[]; idx=[]
    for s in (-1.,1.):
        for r in (5.5,6.5):
            for t in (-2,-1,0):
                for i in (-1.5,-.5,.5,1.5):
                    loc.append((i,s*r+6.,t+1.))
                    idx.append((raw[i,s*r,t],raw[i,s*r,t-1]))
    a,b=torch.tensor(idx,dtype=torch.long).T
    return torch.tensor(loc),torch.eye(84)[:,a]-torch.eye(84)[:,b]


def restore(z,p):
    real,imag=p.chunk(2,-1)
    return torch.cat([z*real,z*imag],-1)


def modes(coords,phi,shift=0.,time=0.):
    # Increment phases begin at one side of the aperture. Offsets
    # use the same midpoint convention in observation and forecast.
    x,y,t=coords.T
    a,b,c,w=phi.T
    d=(y[:,None]-shift)
    theta=(x[:,None]*a+d*b-(t[:,None]-time)*c)
    return theta


def pairs(theta):
    return torch.cat([theta.cos(),theta.sin()],-1)


def complex_mul(x,y):
    a,b=x.chunk(2,-1)
    c,d=y.chunk(2,-1)
    return torch.cat((a*c-b*d,a*d+b*c),-1)


class Reader(cone.Reader):
    def __init__(self,key,bank=None,width=None,rank=None):
        assert key in TYPES
        w=width or (512 if key=="RelayXWide" else 256 if key in ("RelayXSmall","RelayXFast") else 384)
        n=rank or (256 if key=="RelayXWide"else 128 if key=="RelayXFast"else 192)
        super().__init__("Cone",bank,w,n)
        self.kind=key
        self.n=n
        loc,d=shell()
        self.register_buffer("face",loc)
        self.register_buffer("diff",d)
        self.curve=nn.Parameter(self.phi.detach().clone())
        self.coherence=nn.Sequential(nn.Linear(4*n,w),nn.SiLU(),nn.Linear(w,w))
        self.source=nn.Linear(336,2*n,bias=False)
        self.scatter=nn.Linear(2*n,2*n,bias=False)
        self.contact=nn.Linear(w,3*n)
        self.gate=nn.Sequential(nn.Linear(w,n),nn.SiLU(),nn.Linear(n,4))
        self.norm=nn.LayerNorm(w)
        self.field=nn.Linear(2*n,160,bias=False)
        del self.learned
        if key=="RelayXFree":self.branch=nn.Parameter(torch.randn(160,2*n)/math.sqrt(2.*n))

    def paths(self,f):
        # Each face contributes the complex response to a candidate wave.
        # Local phase, delayed phase and opposite side interference are
        # all observable. One estimate per group action, never per source.
        theta=modes(self.face,self.phi)
        obs=f[...,84:168]@self.diff
        projection=pairs(theta)
        a=obs[...,:24]@projection[:24]/math.sqrt(24.)
        b=obs[...,24:]@projection[24:]/math.sqrt(24.)
        ar,ai=a.chunk(2,-1)
        br,bi=b.chunk(2,-1)
        aa=ar.square()+ai.square()
        bb=br.square()+bi.square()
        scale=(.08+aa+bb).reciprocal()
        re=(ar*br+ai*bi)*scale
        im=(ar*bi-ai*br)*scale
        diag=torch.cat([aa.log1p(),bb.log1p(),re,im],-1)
        if self.kind=="RelayXNoCue" or self.intervene=="NoCue":
            diag=diag*0.
        if self.kind=="RelayXMean":
            diag=torch.cat([aa.log1p(),bb.log1p(),re,im.abs()],-1)
        return a,b,self.coherence(diag)

    def phases(self):
        # Cut the path at depth 3. This factorization admits mixing of
        # incoming harmonics into new interior harmonics, without fitting
        # a separate dictionary for every forecast distance or horizon.
        changed=self.intervene
        a=self.phi
        secondary=self.curve
        if changed=="Tied" or self.kind=="RelayXFixed":
            secondary=a+secondary*0.
        r=3. if self.kind!="RelayXLong" else 5.
        if changed=="Delay":r=r+1.
        if changed=="Back":r=-r
        z=self.loc
        if changed=="Flip":
            z=z*z.new_tensor([1.,1.,-1.])
        direct=modes(z,a)
        onward=modes(z,secondary,r)
        prior=r*a[:,1]
        if self.kind=="RelayXStatic":prior=prior*0.
        if self.kind=="RelayXPhase" or changed=="NoLeg":
            onward=direct+0.*onward
        if changed=="Reset" or self.kind=="RelayXNoLeg":
            prior=prior*0.
        damp=(.14*(.5-z[:,1,None])*a[:,3].sigmoid()).exp()
        tail=(.14*(.5-z[:,1,None])*secondary[:,3].sigmoid()).exp()
        return (pairs(direct)*torch.cat([damp,damp],1)/math.sqrt(self.n),
                pairs(onward)*torch.cat([tail,tail],1)/math.sqrt(self.n),
                pairs(-prior))

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        k=self.kind
        a,b,cue=self.paths(f)
        h=self.norm(self.context(f)+.76*cue)
        v=f[...,:336]
        direct,free=self.code(v).chunk(2,-1)
        first,second=self.factors(h).chunk(2,-1)
        incoming=.28*a+.08*b+.76*direct
        first=first+torch.cat([first[...,:self.n]*0.+.25,first[...,self.n:]*0.],-1)
        amp=complex_mul(incoming,first)
        left,right,travel=self.phases()
        if k=="RelayXFree":
            right=right*0.+self.branch
        outgoing=complex_mul(amp,travel)
        # Re-mix at an unobserved section. The second interaction
        # uses only quantities inferred at the visible faces.
        w,s,u=self.contact(h).chunk(3,-1)
        swap=self.scatter(outgoing)
        if k=="RelayXNoSwap" or self.intervene=="NoSwap":swap=swap*0.
        driven=outgoing+.57*swap+.34*self.source(v)
        relayed=complex_mul(driven,torch.cat([.48+w,s],-1))
        field=relayed@right.T
        main=amp@left.T
        alt=(free*second)@self.free.T
        radial=restore(u,direct)
        local=self.field(radial)
        if k=="RelayXOne" or self.intervene=="One":
            field=field*0.
        if k=="RelayXDirect" or self.intervene=="Direct":
            main=main*0.
        if k=="RelayXNoPath" or self.intervene=="NoPath":
            main=main*0.
            field=field*0.
        if k=="RelayXMotion" or self.intervene=="Motion":
            alt=alt*0.
            local=local*0.
        def align(q):
            return q.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        gate=self.gate(h)
        if k=="RelayXBound":gate=gate.tanh()*1.3
        if k=="RelayXFixed" or self.intervene=="NoGate":gate=gate*0.
        m,l,r,v=gate.chunk(4,-1)
        transported=main*(.95+.30*m)+field*(.58+.36*l)
        total=transported+alt*(.91+.26*r)+local*(.41+.16*v)
        views=align(total)
        unit=t*40.
        return views.mean(1)*unit,(unit,views,align(transported).mean(1),align(main).mean(1))


def loss(p,y,q,net):
    unit,parts,link,main=q
    cost=unit+.025
    if net.kind=="RelayXGeo":cost=unit+.0015
    core=lambda z:z.index_select(-1,net.core)
    e=lambda v:cone.rms(core((v*unit-y)/cost))
    z=cone.rms(core((p-y)/cost))+.25*cone.rms((p-y)/cost)
    z=z+.073*cone.rms(core((parts*unit[:,None]-y[:,None])/cost[:,None])).mean(1)
    if net.kind!="RelayXNoPath":
        z=z+.079*e(link)
        if net.kind!="RelayXDirect":z=z+.031*e(main)
    return z.mean()


def create(name,bank):
    return Reader(name,bank),loss
