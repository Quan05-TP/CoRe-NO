"""Response propagation in a dictionary of translated and attenuated traces.

Signed channels are selected on the reference panel. Neither geometry labels
nor an equation name select a basis. The deterministic contribution is the
regularized regression on the response of each trial mode. In this family
the displacement of a trace has a known relation to its attenuation.
"""
import math
import torch
from torch import nn

from . import lift
from .response import valid_inputs


def spectral(x,mask,q,sign):
    """Unordered samples integrated against inward continuations from each face.

    Evaluate decaying standing modes, delayed traces and a dispersive tail.
    The same signed coefficients drive all modes. Distances lie in [0,1].
    """
    v=x[...,2:]*sign
    p=x[...,:2]
    k=torch.arange(1,10,device=x.device,dtype=x.dtype)
    out=[]
    for normal in (0,1):
        tang=1-normal
        t=p[...,tang]
        basis=(t[...,None]*k*math.pi).sin()
        qs=(q[...,tang,None]*k*math.pi).sin()
        for side in (0.,1.):
            distance=(q[...,normal:normal+1]-side).abs()
            wt=torch.exp(-45.*(p[...,normal]-side).abs())*mask
            wt=wt/wt.sum(-1,keepdim=True).clamp_min(1.e-6)
            def project(a):
                return ((2*wt[...,None])*a).transpose(1,2)@v
            coeff=project(basis)
            phase=distance*k*math.pi
            # The harmonic continuation vanishes at the opposite face.
            den=(-2.*math.pi*k).expm1()
            trace=torch.exp(-phase)*(-2.*math.pi*k*(1.-distance)).expm1()/den
            decay=qs*trace
            # Second family transports a trace along increasing normal
            # distance, with possible compression of its time axis.
            translated=[]
            for speed in (.7,.85,1.,1.3):
                time=(1.-distance/speed).clamp_min(0.)
                translated.append(torch.sin(time*math.pi*k))
            memory=(1.-torch.cos(math.pi*k*(1.-distance/.85).clamp_min(0.)))/(math.pi*k)
            signatures=(decay,qs*torch.exp(-.5*phase),qs*torch.exp(-2.*phase),
                        *(a*qs[...,:1] for a in translated),memory*qs[...,:1])
            out.extend([a@coeff for a in signatures])
    return torch.cat(out,dim=-1)


def harmonic_bank(q,g):
    # A constant coefficient per mode plus slowly varying deviations in a
    # spatial trial basis. Physical outputs are re-centered after fitting.
    xi=2.*q-1.
    u,v=xi.unbind(-1)
    b=torch.stack((torch.ones_like(u),.3*u,.3*v,.15*u*v,.2*u*u,.2*v*v),-1)
    return (b[...,None]*g[:,:,None,:]).flatten(-2)


class WavePacket(lift.Coordinates):
    @torch.no_grad()
    def __init__(self,train,ablate=False):
        super().__init__(train)
        self.ablate=ablate
        self.enabled=bool(self.signed.any())
        if not self.enabled:
            return
        # Signed responses use a zero physical intercept. The deviation from
        # this additional prior must be tested against a free-intercept model.
        offset=train['ymean'][0]/train['ystd'][0]
        self.register_buffer('offset',offset)
        modes=self.modes(train)
        sample=modes.flatten(0,1)
        rms=sample.double().square().mean(0).sqrt().float()
        # Remove inactive columns. Keep at most 64 in the deterministic solve.
        ix=rms.argsort(descending=True)[:64]
        ix=ix[rms[ix]>.002]
        self.register_buffer('ix',ix)
        self.register_buffer('scales',rms[ix].clamp_min(.04))
        self.register_buffer('all_scales',rms.clamp_min(.04))
        ft=harmonic_bank(train['q'],modes[...,ix]/self.scales)
        matrix=ft.flatten(0,1).double()
        truth=(train['y']+offset).flatten(0,1).double()
        mass=train['w'].reshape(-1,1).double()/len(train['x'])
        h=matrix.T@(matrix*mass)
        h.diagonal().add_(.0005)
        rhs=matrix.T@(truth*mass)
        beta=torch.linalg.solve(h,rhs)
        self.register_buffer('coef',beta.float())

    def modes(self,d):
        x=d['x']
        z=torch.cat((x[...,:2],(x[...,2:]-self.mu)/self.sd),-1)
        return torch.cat([spectral(a,b,c,self.signed) for a,b,c in
                          zip(z.split(16),d['xm'].split(16),d['q'].split(16))])

    @torch.no_grad()
    def forward(self,d):
        valid_inputs(d)
        f=super().forward(d)
        if self.enabled:
            g=self.modes(d)
            mean=harmonic_bank(d['q'],g[...,self.ix]/self.scales)@self.coef
            f.update(modes=g/self.all_scales,trend=mean,intercept=self.offset.expand(len(g),4))
        return f


class Propagator(lift.Lift):
    """An affine response on fixed context, with an optional learned closure."""
    def __init__(self,variant='Propagate',width=128,enabled=True):
        super().__init__(variant,width)
        self.enabled=enabled
        if enabled:
            self.learned=variant!='ModeOnly'
            if not self.learned:
                # An analytic baseline carries no unused randomly initialized weights.
                self._modules.clear()
                return
            del self.offset
            self.detail=nn.Linear(192,width,bias=False)
            self.amplitudes=nn.Sequential(nn.Linear(88,width),nn.SiLU(),nn.Linear(width,width))
            self.readout=nn.Linear(width,4,bias=False)
            self.prefactor=nn.Parameter(torch.tensor(.1))

    def forward(self,d):
        if 'y' in d:
            raise ValueError('target labels are not model inputs')
        if not self.enabled:
            return super().forward(d)
        mean=d['trend']
        if not self.learned:
            return mean-d['intercept'][:,None]
        if self.variant=='NoTrend':
            mean=torch.zeros_like(mean)
        t,s=d['context'],d['shape']
        if self.variant=='JointModes':
            t=t+d['drive']
            s=torch.cat((s[...,:14],s[...,14:80]+d['local'],s[...,80:]),-1)
        scale,bias=self.enc(t).chunk(2,-1)
        z=self.loc(s)
        u=z*(1.+scale[:,None])+bias[:,None]
        y=u+self.map(u)
        h=self.global_drive(d['drive'])[:,None]+self.local_drive(d['local'])
        h=h*self.coupler(y)+self.reduce(self.param(d['drive']))[:,None]*torch.tanh(z)
        delta=self.impulse(h)+self.readout(self.detail(d['modes'])*self.amplitudes(s))
        return mean+self.prefactor*delta-d['intercept'][:,None]
