"""Exterior cross-spectral witnesses and signed response modes.

Use all 48 complete increments, with separate information from the
other sites. Each mode predicts its two quadratures on four half-cells.
The explicit contrast features are differences. Other channels retain
absolute phase in the instrument coordinates. Conditional on these invariants, read the
complex amplitudes by a linear map and synthesize every spatial and
temporal component using the same dispersion coordinates.
"""
import math
import torch
from torch import nn
from inverse29.generators import grid
from continuum25 import channels as C
from relay35 import chain,gauge,jets


TYPES=("Cone","ConeFree","ConeDirect","ConeNoCost","ConeReverse","ConeStatic",
       "ConeLinear","ConePrior","ConeNoPhase","ConeNoLag","ConeNoFlow",
       "ConeNoJet","ConeNoSign","ConeWide","ConeSmall","ConeLoose",
       "ConeNative","ConeSkip","ConeNoScale","ConePure","ConeBlind","ConeFlat")
PILOT=("Cone","ConeFree","ConeDirect","ConeNoPhase","ConePrior","ConeNative",
       "ConeNoScale","ConeSkip","ConeLoose","ConeNoCost","ConePure","ConeNoSign")


def locations():
    z=torch.tensor(grid(chain.MODE))
    f=z[75:235].clone()
    assert (f[:,:2]==z[235:,:2]).all() and (f[:,2]-z[235:,2]==1.).all()
    # Unit increments are on the same time convention as the readout.
    # Reference point is at the center of the two left-hand sensor rows.
    f[:,1]+=6.
    f[:,2]+=1.
    return f


def lattice(n):
    a=torch.quasirandom.SobolEngine(4,scramble=True,seed=3801213).draw(n)
    # Unconstrained signs of drift. The time sign is common to both
    # source and response phases. Positive frequency fixes the conjugacy.
    theta=a[:,0]*math.tau
    radius=(.08+2.92*a[:,1].square())
    lag=(.008+2.9*a[:,2].square())
    x,y=radius*theta.cos(),radius*theta.sin()
    return torch.stack((x,y,lag,a[:,3]*.43-.3),1)


def projections():
    # Local complex coherences for translations on the two sides,
    # across the midpoint and across lateral and temporal subcells.
    ids={tuple(r):i for i,r in enumerate(grid(chain.MODE)[:75])}
    v=torch.eye(84)
    groups=[]
    for s in (-1.,1.):
        for y in (5.5*s,6.5*s):
            a=torch.stack([v[ids[x,y,t]]-v[ids[x,y,t-1]]
                           for x in (-1.5,-.5,.5,1.5)for t in (-2,-1,0)])
            groups.append(a)
    return torch.stack(groups,1).reshape(12,4,84).permute(2,1,0).flatten(1).contiguous()


def filters():
    # Eight separable frequencies. Angular energy is not equivalent to
    # a sign test. Preserve real AND imaginary cross moments.
    x=torch.arange(4).sub(1.5)[:,None]
    t=torch.arange(3).sub(1.)[:,None]
    freq=torch.tensor([0.,.45,1.,1.85,2.64,1.26,.54,2.21])
    a=x*torch.tensor([0.,.78,-.78,0.,1.5,-1.5,0.,.78])
    phase=a[:,None]-t[None]*freq
    q=torch.cat([phase.cos(),phase.sin()],-1).flatten(0,1)
    return q/12.**.5


def contrasts(a,idx):
    u,v=a.index_select(2,idx).chunk(2,2)
    re,im=chain.cross(u,v,.035)
    size=(u.square()+v.square()).mean(-1,True)
    return torch.cat((re,im,size.log1p()),-1).flatten(2)


def rms(y,eps=1.e-10):
    return y.square().mean(-1,True).clamp_min(eps).sqrt()


def cross_basis(z,beta,style="Cone",intervene=None):
    # Identical atoms explain both the time and spatial difference.
    # These are bases of the increments, not arbitrary absolute states.
    a,b,t,d=beta.T
    x,y,r=z.T
    if style=="ConeStatic":t=t*0.
    if style=="ConeFlat":b=b*0.
    if style=="ConeReverse":t=-t
    if intervene=="Back":b=-b
    if intervene=="Flip":t=-t
    if intervene=="Delay":r=r-.5
    if intervene=="Advance":r=r+.5
    wave=x[:,None]*a+y[:,None]*b-r[:,None]*t
    env=torch.exp(-.24*y[:,None]*d.sigmoid())
    return torch.cat((wave.cos()*env,wave.sin()*env),1)/math.sqrt(len(a))


class Reader(nn.Module):
    def __init__(self,k,data=None,width=None,rank=None):
        super().__init__()
        assert k in TYPES
        w=width or (512 if k=="ConeWide" else 256 if k=="ConeSmall"else 384)
        n=rank or (320 if k=="ConeWide"else 192)
        self.kind=k
        self.n=n
        self.enc=gauge.Invariants("Clock",data)
        self.register_buffer("core",self.enc.core.clone())
        self.register_buffer("loc",locations())
        self.register_buffer("patch",projections())
        self.register_buffer("planes",filters())
        self.register_buffer("pairs",torch.tensor([0,2,0,1,0,1,1,3,2,3,3,2]))
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.phi=nn.Parameter(lattice(n))
        self.side=nn.Linear(336,2*w,bias=False)
        self.stat=nn.Linear(96+6*17+121,w)
        self.body=nn.Sequential(*(C.Unit(w)for i in range(4)),nn.LayerNorm(w))
        self.code=nn.Linear(336,4*n,bias=False)
        self.factors=nn.Sequential(nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,4*n))
        self.learned=nn.Parameter(torch.randn(160,2*n)/math.sqrt(2.*n))
        self.free=nn.Parameter(torch.randn(160,2*n)/math.sqrt(2.*n))
        self.native=k in ("ConeDirect","ConeNoSign","ConeNative","ConeSkip")
        if self.native:
            self.raw=nn.Linear(432,w)
            self.tail=nn.Sequential(nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,160))
        self.intervene=None

    def context(self,f):
        k=self.kind
        truth=f[...,:336]
        u,v=self.side(truth).chunk(2,-1)
        # Even invariants determine the conditional transfer map.
        p=u.tanh()*v.tanh()
        q=f[...,84:168]@self.patch
        a=q.reshape(len(q),4,4,12)@self.planes
        z=contrasts(a,self.pairs)
        if k in ("ConeNoPhase","WindowNoPhase") or self.intervene=="NoPhase":
            z=z.view(len(z),4,6,17)
            z=torch.cat([z[...,:8],z[...,8:16].abs(),z[...,16:]],-1).flatten(2)
        if k=="ConeNoLag"or self.intervene=="NoLag":z=z*0.
        b=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if k=="ConeNoJet"or self.intervene=="NoJet":b=b*0.
        if k=="ConeNoFlow":
            b=jets.constraints(f[...,:84]@self.jet,self.pool,"JetEven")
        s=f[...,336:]
        if k=="ConeNoScale":s=s*0.
        h=1.4*p+self.stat(torch.cat([s,z,.49*b],-1))
        if self.native:
            h=h+self.raw(f)*(.83 if k!="ConeNative" else 1.5)
        return self.body(h)

    def forward(self,x):
        k=self.kind
        f,o,sign,t=self.enc(x)
        h=self.context(f)
        g=self.factors(h)
        a,b,c,d=g.chunk(4,-1)
        if k=="ConeBlind" or self.intervene=="Blind":a,b,c,d=[v*0. for v in (a,b,c,d)]
        v=self.code(f[...,:336])
        u,w=v.chunk(2,-1)
        cr,ci=u.chunk(2,-1)
        # Analyzing and shifting phases are separate operations. The
        # second channel can independently correct tangential structure.
        scale=.32+.87*a
        rot=.81*b
        wave=torch.cat((scale*cr-rot*ci,scale*ci+rot*cr),2)
        if k=="ConePrior":wave=0.*wave
        if k=="ConeLinear":wave=.45*u+wave*0.
        phi=cross_basis(self.loc,self.phi,k,self.intervene)
        if k in ("ConeFree","ConeLoose"):phi=0.*phi+self.learned
        else:phi=phi+0.*self.learned
        delta=w*torch.cat((c,d),2)
        if k=="ConePure" or self.intervene=="NoSkip":delta=delta*0.
        if k=="ConeLoose":delta=delta*.5
        if self.intervene=="NoCone":wave=0.*wave
        base=delta@self.free.T
        link=wave@phi.T
        y=link+base
        if self.native:
            tail=self.tail(h)
            if k=="ConeDirect":y=tail+0.*y
            elif k=="ConeSkip":y=tail+.46*y
            else:y=y+.42*tail
        def align(p):
            return p.gather(2,self.enc.undo[None].expand(len(p),-1,-1))*sign
        parts=align(y)
        physical=align(link)
        unit=t*40.
        return parts.mean(1)*unit,(unit,parts*unit[:,None],physical.mean(1)*unit)


def loss(p,y,q,net):
    unit,parts,link=q
    pay=unit+.025
    if net.kind=="ConeNoCost":pay=(.22+unit).sqrt()
    e=lambda v:v.index_select(-1,net.core)
    z=rms(e((p-y)/pay))+.27*rms((p-y)/pay)
    z=z+.09*rms(e((parts-y[:,None])/pay[:,None])).mean(1)
    v=rms(e((link-y)/pay))
    if net.kind in ("ConeDirect","ConePrior"):v=v*0.
    return (z+.083*v).mean()


def create(name,bank):
    return Reader(name,bank),loss
