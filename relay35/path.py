"""Directional continuation with measured incident and return components.

At one normal depth a measurement cannot separate two incident and
return components with shared temporal and transverse frequencies.
The two sampled normal depths allow a partial separation. Keep sum
and difference components separate for every frequency. A common network estimates which components
actually transfer at a given exterior record. No spatial labels are
needed on a query.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C
from relay34.continuation import Lift
from relay34.material import MODE
from inverse29.generators import grid

TYPES=("Flux","Diagonal","Straight","NoTravel","OneFace","NoTime","NoTurn",
       "Swap","Untied","Mirror","Energy","Wider","Motion","FluxFree",
       "NoPhase","NoAux","Linear","Narrow","Learn","FluxWide",
       "Distance","Static","Spin","FluxSmall","Amplitude")


def basis(kind="Flux",ridge=.042):
    # 64 signal values at four times and four transverse coordinates,
    # two depths at each flank. Use the signed, centered history
    # in units of measured RMS change.
    q=grid(MODE).astype(float)
    x,y,t=q[:75].T
    keep=(np.abs(x)<2)&(y<0)&(t>=-3)&(y>=-6.5)
    if kind=="OneFace":keep&=y>-6.
    assert keep.sum()==(16 if kind=="OneFace"else 32)
    ox,oy,ot=q[75:235].T
    # Anchor all paths at the interior edge of the measured flank.
    nodes=np.arange(4)
    temporal=np.array([.13,.36,.64,.95,1.34,1.72,2.18,2.80])
    normal=np.array([.102,.27,.49,.77,1.12,1.52,2.04,2.65])
    u,v,w=np.meshgrid(nodes,temporal,normal,indexing="ij")
    v=v.ravel()
    u=u.ravel()
    w=w.ravel()
    def modes(a,b,c,side,cut=False):
        transverse=np.cos((a[:,None]+2.)*u*(np.pi/4.))
        depth=b[:,None]+5.5
        time=c[:,None]+1.5
        if cut and kind=="NoTravel":depth=0.*depth
        if cut and kind=="NoTime":time=0.*time
        phase=depth*w*side-time*v
        z=transverse*np.exp(1j*phase)
        if cut:z=z*(1.-np.exp(1j*v))
        return z
    def decomp(a,b,c,side):
        z=modes(a,b,c,side)
        n=1 if kind=="OneFace"else 2
        # The last dimension is the mode. Remove per-site levels
        # and identify both directions from the remaining contrasts.
        j=(a+2.).astype(int)
        k=np.rint(-b-5.5).astype(int)
        assert np.all((j>=0)&(j<4)&(k>=0)&(k<n))
        h=np.eye(4*n)[4*k+j]
        z=z-h@(h.T@z)/4.
        return z
    a,b,c=x[keep],y[keep],t[keep]
    h=np.stack([decomp(a,b,c,side)for side in (1,-1)],-1)
    h=np.concatenate([h.real,h.imag],-1).transpose(1,0,2)
    z=np.stack([modes(ox,oy,ot,side,True)for side in (1,-1)],-1)
    z=np.concatenate([z.real,z.imag],-1).transpose(1,0,2)
    # A direct sum of small inverse problems. These do not assume
    # mutually orthogonal paths or a global unique continuation.
    a=h.transpose(0,2,1)
    d,v=np.linalg.eigh(a@h)
    lam=32.*ridge
    inv=((v*(1./(d.clip(0.)+lam))[:,None,:])@v.transpose(0,2,1))@a
    p=inv[:,[0,2],:]
    # A column in y contains a predicted change. The conjugate
    # coefficient quadrature transports it to every time and depth.
    c=z[:,:,[0,2]]
    # Weak response attenuation for finer scale / longer travel.
    c=c*np.exp(-(.055+.025*w)[None,:,None].transpose(1,0,2)*
               np.maximum(0.,oy+4.5)[None,:,None])
    if kind=="Swap":c=c[np.random.default_rng(35797).permutation(len(c))]
    # Embed each oriented transform on the padded 84 channels.
    u=np.zeros((84,len(v),2))
    u[np.flatnonzero(keep)]=p.transpose(2,0,1)
    g=np.zeros_like(u)
    g[np.flatnonzero(keep)]=inv[:,[1,3]].transpose(2,0,1)
    if kind=="OneFace":assert abs(g-u).max()<1.e-8
    r=u-g
    b=u+g
    np.testing.assert_allclose(u.sum(0),0.,atol=1.e-12)
    n=np.max(np.abs(c))
    assert np.isfinite(c).all() and n<=2.01
    if kind=="NoTurn":r=0.*r
    if kind=="Energy":r=np.abs(r)
    w=c.transpose(0,2,1).reshape(512,160)
    return torch.tensor(np.concatenate([b.reshape(84,-1),r.reshape(84,-1)],1),
                     dtype=torch.float32),torch.tensor(w/np.sqrt(128.),dtype=torch.float32)


def rotate(x):
    q=x.unflatten(-1,(-1,2))
    return torch.stack((-q[...,1],q[...,0]),-1).flatten(-2)


class Reader(nn.Module):
    """Use the same shared body for the paired and direct arms."""
    def __init__(self,style,data=None,width=None):
        super().__init__()
        assert style in TYPES
        self.style=style
        self.angle=style!="NoPhase"
        self.probe=style!="NoAux"
        self.use=style not in ("Mirror","Wider")
        self.mod=style not in ("Straight","Static")
        self.spin=style in ("Spin","Distance","Untied","Amplitude","FluxFree")
        self.net=style!="Linear"
        d=width or (512 if style in ("Wider","FluxWide")else
                    256 if style=="Narrow"else 384)
        layers=2 if style=="FluxSmall"else 3
        self.obs=Lift(data,native=style!="Motion")
        self.register_buffer("core",self.obs.core.clone())
        self.register_buffer("ladder",torch.tensor([[.1,.25,.5,.75,1.,1.25]]))
        if self.use:
            a,b=basis(style)
            if style in ("Untied","Learn"):
                if style=="Learn":
                    a=torch.randn_like(a)*a.std()
                    b=torch.randn_like(b)*b.std()
                self.encode=nn.Parameter(a)
                self.decode=nn.Parameter(b)
            else:
                self.register_buffer("encode",a)
                self.register_buffer("decode",b)
        self.shared=nn.Sequential(nn.Linear(432,d),*(C.Unit(d)for _ in range(layers)),
                                  nn.LayerNorm(d))
        if self.net:
            self.mean=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,160))
        if self.use and self.mod:
            # No data-dependent projection is handed to the shared
            # trunk. It predicts scalar coefficients from x alone.
            count=1 if style=="Diagonal"else 3 if self.spin else 2
            self.mix=nn.Linear(d,count*256)
        if self.probe:
            self.score=nn.Sequential(nn.Linear(d+48,160),nn.SiLU(),nn.Linear(160,12))

    def branch(self,f,h):
        raw=f[...,84:168]
        common,odd=(raw@self.encode).chunk(2,-1)
        if self.style=="Distance":common=common*0.
        if not self.mod:
            z=common+odd
            if self.style=="Static":z=common
            return .14*(z@self.decode)
        values=self.mix(h)
        def share(a):return torch.stack((a,a),-1).flatten(-2)
        if self.style=="Diagonal":
            z=share(values)*(common+odd)
        elif self.spin:
            a,b,c=values.chunk(3,-1)
            if self.style=="Amplitude":common=common.abs();odd=odd.abs()
            z=share(a)*common+share(b)*odd+share(c)*rotate(common+odd)
        else:
            a,b=values.chunk(2,-1)
            z=share(a)*common+share(b)*odd
        if self.style not in ("FluxFree","Learn"):
            z=z+.14*(common+odd)
        return z@self.decode

    def forward(self,x):
        f,_,sign,t=self.obs(x)
        h=self.shared(f)
        base=self.mean(h)if self.net else 0.
        aux=self.branch(f,h)if self.use else 0.
        field=base+aux
        raw=field.gather(2,self.obs.undo[None].expand(len(x),-1,-1))*sign
        answer=raw.mean(1)
        unit=40.*t
        if not self.probe:return answer*unit,(unit,)
        def spread(a):return (a-a.mean(1,keepdim=True)).square().mean(1).sqrt()
        local=raw.detach().index_select(2,self.core)
        extra=local.mean(1).abs()
        if self.use:
            b=aux.detach().gather(2,self.obs.undo[None].expand(len(x),-1,-1))*sign
            extra=b.index_select(2,self.core).mean(1)
        features=torch.cat([h.detach().mean(1),local.mean(1),spread(local),extra],1)
        win,value=self.score(features.clamp(-16.,16.)).chunk(2,1)
        return answer*unit,(unit,win,value)
